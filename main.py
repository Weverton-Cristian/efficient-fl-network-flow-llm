import argparse
import copy
import multiprocessing as mp
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import yaml

from src.config_validation import validate_config
from src.utils.hf import apply_hf_environment
from src.utils.provenance import prepare_run_directory


def _merge_overrides(base: dict, overrides: dict) -> dict:
    """
    Shallow-merge overrides into a copy of base config.
    Intended for evaluation-only overrides (thresholding, temporal settings, etc.).
    """
    merged = copy.deepcopy(base)
    for k, v in (overrides or {}).items():
        merged[k] = v
    return merged


def _set_global_seed(config: dict) -> None:
    """
    Sets the main-process random seed for better run-to-run reproducibility.

    This does not make every CUDA kernel fully deterministic, but it does fix the
    project-level stochastic sources we control directly: Python, NumPy and torch.
    """
    # Heavy dependencies are deliberately imported here so ``main.py --help``
    # and configuration errors work even before the ML environment is installed.
    import numpy as np
    import torch

    seed = int(config.get("random_seed", 42))
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    print(f"Global random seed set to {seed}.")

def main(config_path, config_overrides=None, stages=None):
    """
    Main function to orchestrate the federated learning pipeline.
    """
    run_start = perf_counter()
    started_at_utc = datetime.now(timezone.utc).isoformat()

    # 1. Load Configuration
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config = _merge_overrides(config, config_overrides)
    config = validate_config(config)
    requested_stages = list(stages or ("process", "train", "evaluate"))

    print("Configuration loaded successfully.")
    print(f"Starting simulation: {config.get('simulation_name', 'N/A')}")

    # Configure Hugging Face cache/offline behavior before any tokenizer/model loads.
    apply_hf_environment(config)
    _set_global_seed(config)

    if "train" not in requested_stages and "evaluate" not in requested_stages:
        _run_stages(config, requested_stages)
        return

    if "train" in requested_stages and config.get("client_qlora"):
        from src.federated_learning.client import validate_client_qlora

        validate_client_qlora(config)

    from src.monitoring.metrics_writer import write_json_atomic

    results_dir = prepare_run_directory(
        config,
        project_root=Path(__file__).resolve().parent,
        training_requested="train" in requested_stages,
    )
    timing_path = results_dir / (
        "run_timing.json" if "train" in requested_stages else "evaluation_only_timing.json"
    )
    timing = {
        "status": "running",
        "started_at_utc": started_at_utc,
        "finished_at_utc": None,
        "total_seconds": None,
    }
    write_json_atomic(timing_path, timing)
    status = "failed"
    try:
        evaluation_outputs = _run_stages(config, requested_stages)
        status = "completed"
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    finally:
        total_seconds = perf_counter() - run_start
        timing.update(
            status=status,
            finished_at_utc=datetime.now(timezone.utc).isoformat(),
            total_seconds=total_seconds,
        )
        try:
            write_json_atomic(timing_path, timing)
        except OSError as exc:
            if status == "completed":
                raise
            print(f"Could not save run timing to {timing_path}: {exc}", file=sys.stderr)
        else:
            print(f"Total run time ({status}): {total_seconds:.2f}s. Saved to {timing_path}")

    if "evaluate" in requested_stages:
        from src.evaluation.plots import generate_plots

        plots = generate_plots(results_dir, evaluation_outputs)
        if plots:
            print(f"Saved {len(plots)} plots to {plots[0].parent}")


def _run_stages(config, requested_stages):
    evaluation_outputs = []

    if "process" in requested_stages:
        from src.data_processing.wifi_processor import WiFiProcessor

        print("\n--- Initializing Data Processing ---")
        processor = WiFiProcessor(config)
        processor.run()

    # 3. Execute Federated Training
    if "train" in requested_stages:
        from src.federated_learning.server import FederatedServer

        print("\n--- Starting Federated Training ---")
        server = FederatedServer(config)
        server.run_federated_training()
        print("--- Federated Training Complete ---")

    # 4. Execute Evaluation
    if "evaluate" in requested_stages:
        from src.evaluation.evaluator import Evaluator

        print("\n--- Starting Evaluation ---")
        evaluator = Evaluator(config)
        evaluation_outputs.append(evaluator.evaluate())
        print("--- Evaluation Complete ---")

    # 5. Optional additional evaluation runs (e.g., operational fpr_target + temporal metrics)
    evaluation_runs = config.get("evaluation_runs", [])
    if "evaluate" in requested_stages and evaluation_runs:
        print("\n--- Starting Additional Evaluations (Overrides) ---")
        for i, run_cfg in enumerate(evaluation_runs, start=1):
            name = run_cfg.get("name", f"eval_{i}")
            overrides = run_cfg.get("overrides", {})
            eval_config = _merge_overrides(config, overrides)
            # Keep the base filenames backward compatible while ensuring each
            # named override receives its own result namespace.
            if not overrides.get("evaluation_run_name"):
                eval_config["evaluation_run_name"] = name
            print(f"\n--- Evaluation Override {i}/{len(evaluation_runs)}: {name} ---")
            evaluator = Evaluator(validate_config(eval_config))
            evaluation_outputs.append(evaluator.evaluate())
        print("--- Additional Evaluations Complete ---")
    return evaluation_outputs

def _parse_cli_overrides(raw_overrides: list[str] | None) -> dict:
    """
    Parses flat KEY=VALUE overrides using YAML semantics for values.

    Example:
      --set hf_offline=false --set calibration_num_samples=1000
    """
    parsed = {}
    for raw in raw_overrides or []:
        if "=" not in raw:
            raise ValueError(f"Invalid override '{raw}'. Expected KEY=VALUE.")
        key, value = raw.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Invalid override '{raw}'. Empty key.")
        parsed[key] = yaml.safe_load(value)
    return parsed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run efficient federated learning for WiFi network-flow analysis."
    )
    parser.add_argument('--config', type=str, default='configs/config_wifi.yaml',
                        help='Path to the YAML configuration file.')
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a top-level YAML value. Can be used multiple times.",
    )
    parser.add_argument(
        "--stage",
        dest="stages",
        action="append",
        choices=("process", "train", "evaluate"),
        help=(
            "Run only the selected stage. Repeat for multiple stages. "
            "Default: process, train and evaluate."
        ),
    )
    args = parser.parse_args()

    # Define o método de início de multiprocessamento como 'spawn'.
    # Isso é crucial para evitar erros de inicialização da CUDA em processos filhos.
    try:
        mp.set_start_method('spawn', force=True)
        print("Método de início de multiprocessamento configurado para 'spawn'.")
    except RuntimeError:
        # Pode já ter sido definido, o que não é um problema.
        pass

    # Ensure the script's working directory is the project root
    # This makes path handling in config.yaml consistent
    project_root = os.path.dirname(os.path.abspath(__file__))
    os.chdir(project_root)

    cli_overrides = _parse_cli_overrides(args.overrides)
    main(args.config, cli_overrides, args.stages)
