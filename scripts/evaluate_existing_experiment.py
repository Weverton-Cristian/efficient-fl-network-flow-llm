#!/usr/bin/env python3
import argparse
import copy
import os
import random
import sys
from pathlib import Path


def set_seed(seed: int) -> None:
    import numpy as np
    import torch

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_int_list(raw: str) -> list[int]:
    values = []
    for item in str(raw).split(","):
        item = item.strip()
        if not item:
            continue
        values.append(int(item))
    return values


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Runs only the evaluator for an existing Efficient FL experiment, "
            "optionally with operational FPR calibration and latency benchmarking."
        )
    )
    parser.add_argument(
        "--config",
        default="configs/config_wifi.yaml",
        help="Base configuration file.",
    )
    parser.add_argument(
        "--simulation_name",
        default=None,
        help="Override simulation_name if you want to evaluate another results directory.",
    )
    parser.add_argument(
        "--num_rounds",
        type=int,
        default=None,
        help="Optional positive override for num_rounds.",
    )
    parser.add_argument(
        "--evaluation_output_dir",
        default=None,
        help="Optional directory where evaluation CSVs should be written.",
    )
    parser.add_argument(
        "--evaluation_run_name",
        default=None,
        help="Optional safe suffix used to namespace this evaluation's CSV files.",
    )
    parser.add_argument(
        "--threshold_selection",
        default=None,
        choices=["fpr_target", "f1_max"],
        help="Threshold policy for evaluation.",
    )
    parser.add_argument("--fpr_target", type=float, default=None, help="Target benign FPR.")
    parser.add_argument(
        "--benchmark_inference",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Also export inference_benchmark*.csv for the selected rounds.",
    )
    parser.add_argument(
        "--benchmark_rounds",
        default=None,
        help="Comma-separated rounds to benchmark. Example: 1,6,12",
    )
    parser.add_argument(
        "--benchmark_num_samples",
        type=int,
        default=None,
        help="Number of samples used in inference benchmarking.",
    )
    parser.add_argument(
        "--benchmark_warmup",
        type=int,
        default=None,
        help="Warmup samples before timing inference.",
    )
    parser.add_argument(
        "--benchmark_batch_sizes",
        default=None,
        help="Comma-separated benchmark batch sizes. Example: 1,8",
    )
    parser.add_argument(
        "--calibration_num_samples",
        type=int,
        default=None,
        help="Optional override for benign calibration samples used by fpr_target.",
    )
    parser.add_argument(
        "--eval_samples_per_class",
        type=int,
        default=None,
        help=(
            "Optional balanced cap per class for faster comparable validation runs. "
            "Use 0 for full evaluation."
        ),
    )
    parser.add_argument(
        "--top_k_values",
        default=None,
        help="Optional comma-separated top-k values override. Example: 1 or 1,5",
    )
    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=None,
        help="Optional eval batch size override.",
    )
    parser.add_argument(
        "--eval_torch_dtype",
        default=None,
        choices=["auto", "float32", "float16", "bfloat16"],
        help="Optional inference dtype override.",
    )
    parser.add_argument(
        "--eval_use_autocast",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Explicitly enable or disable autocast during evaluation.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Evaluation seed override.")
    return parser


def apply_cli_overrides(config: dict, args: argparse.Namespace) -> dict:
    """Apply only options the caller explicitly supplied on the command line."""
    updated = copy.deepcopy(config)
    scalar_options = {
        "simulation_name": args.simulation_name,
        "num_rounds": args.num_rounds,
        "evaluation_output_dir": args.evaluation_output_dir,
        "evaluation_run_name": args.evaluation_run_name,
        "threshold_selection": args.threshold_selection,
        "fpr_target": args.fpr_target,
        "benchmark_inference": args.benchmark_inference,
        "benchmark_num_samples": args.benchmark_num_samples,
        "benchmark_warmup": args.benchmark_warmup,
        "calibration_num_samples": args.calibration_num_samples,
        "eval_batch_size": args.eval_batch_size,
        "eval_torch_dtype": args.eval_torch_dtype,
        "eval_use_autocast": args.eval_use_autocast,
    }
    for key, value in scalar_options.items():
        if value is not None:
            updated[key] = value

    list_options = {
        "benchmark_rounds": args.benchmark_rounds,
        "benchmark_batch_sizes": args.benchmark_batch_sizes,
        "top_k_values": args.top_k_values,
    }
    for key, value in list_options.items():
        if value is not None:
            updated[key] = parse_int_list(value)

    if args.seed is not None:
        updated["random_seed"] = int(args.seed)
    return updated


def main() -> None:
    args = build_parser().parse_args()
    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root))
    import yaml

    from src.config_validation import validate_config
    from src.utils.hf import apply_hf_environment

    config_path = (project_root / args.config).resolve()

    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config = validate_config(apply_cli_overrides(config, args))

    if args.eval_samples_per_class is not None and args.eval_samples_per_class < 0:
        raise ValueError("eval_samples_per_class must be non-negative.")

    os.chdir(project_root)
    apply_hf_environment(config)
    seed = int(config.get("random_seed", 42))
    set_seed(seed)

    from src.evaluation.evaluator import Evaluator

    print(f"Loaded config: {config_path}")
    print(f"Evaluating simulation: {config['simulation_name']}")
    if config.get("evaluation_output_dir"):
        print(f"Evaluation output dir: {config['evaluation_output_dir']}")

    evaluator = Evaluator(config)
    if args.eval_samples_per_class is not None and args.eval_samples_per_class > 0:
        import pandas as pd

        anomaly_df = evaluator.test_df[evaluator.test_df["Label"] == 1].copy()
        benign_df = evaluator.test_df[evaluator.test_df["Label"] == 0].copy()
        sample_size = min(
            len(anomaly_df),
            len(benign_df),
            args.eval_samples_per_class,
        )
        if sample_size > 0:
            anomaly_df = anomaly_df.sample(n=sample_size, random_state=seed)
            benign_df = benign_df.sample(n=sample_size, random_state=seed)
            evaluator.test_df = (
                pd.concat([anomaly_df, benign_df], ignore_index=True)
                .sample(frac=1.0, random_state=seed)
                .reset_index(drop=True)
            )
        print(f"Test distribution used: {evaluator.test_df['Label'].value_counts().to_dict()}")
    evaluator.evaluate()


if __name__ == "__main__":
    main()
