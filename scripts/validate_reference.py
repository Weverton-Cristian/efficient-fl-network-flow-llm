"""Verify the quality and telemetry artifacts of a completed reference run."""

import argparse
import csv
import json
from collections import Counter
from math import isfinite
from pathlib import Path

import yaml


RESOURCE_FIELDS = (
    "duration_seconds",
    "trainer_train_seconds",
    "train_samples_per_second",
    "process_tree_cpu_percent_mean",
    "process_tree_rss_peak_bytes",
    "cuda_memory_allocated_peak_bytes",
    "cuda_memory_reserved_peak_bytes",
    "gpu_memory_used_peak_bytes",
    "gpu_utilization_percent_mean",
    "gpu_power_watts_mean",
    "gpu_energy_joules",
    "update_bytes",
)


def read_csv(path, name):
    with (path / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def validate(path: Path):
    rounds = list(range(1, 13))
    for name in (
        "round_resource_metrics.csv",
        "communication_metrics.csv",
        "f1_scores_fpr_target.csv",
        "temporal_metrics_fpr_target.csv",
        "evaluation_round_timing_fpr_target.csv",
    ):
        recorded = [int(row["round"]) for row in read_csv(path, name)]
        if recorded != rounds:
            raise ValueError(f"Rodadas incompletas em {name}: {recorded}.")

    clients = read_csv(path, "client_resource_metrics.csv")
    if Counter(int(row["round"]) for row in clients) != dict.fromkeys(rounds, 10):
        raise ValueError("A execução de referência exige dez treinos locais em cada rodada.")
    for row in clients:
        if row["status"] != "success" or row["global_step"] != "200":
            raise ValueError(f"Treino local incompleto na rodada {row['round']}, cliente {row['client_id']}.")
        missing = [key for key in RESOURCE_FIELDS if not row[key] or not isfinite(float(row[key]))]
        if missing:
            raise ValueError(f"Telemetria incompleta na rodada {row['round']}, cliente {row['client_id']}: {missing}.")

    for round_num in [0, *rounds]:
        checkpoint = path / f"round_{round_num}/global_model/adapter_model.safetensors"
        if not checkpoint.is_file() or not checkpoint.stat().st_size:
            raise ValueError(f"Checkpoint incompleto na rodada {round_num}.")
    config = yaml.safe_load((path / "config.yaml").read_text())
    if config.get("client_qlora"):
        with (path / "run.log").open() as stream:
            quantized_clients = sum("QLoRA on cuda:" in line and "NF4 layers" in line for line in stream)
        if quantized_clients != len(clients):
            raise ValueError(f"Apenas {quantized_clients} carregamentos em NF4 constam no log.")

    timing = json.loads((path / "run_timing.json").read_text())
    if (
        timing["status"] != "completed"
        or (timing["total_seconds"] or 0) <= 0
        or len(list((path / "graficos").glob("*.png"))) != 6
    ):
        raise ValueError("O tempo total ou os seis gráficos esperados ainda estão incompletos.")
    print(f"Referência validada com 12 rodadas, {len(clients)} treinos locais e {timing['total_seconds']:.2f} s.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    validate(parser.parse_args().results_dir)
