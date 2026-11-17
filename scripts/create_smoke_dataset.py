#!/usr/bin/env python3
"""Create a small, deterministic two-class CSV for end-to-end smoke tests."""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

DEFAULT_SOURCE = Path(
    "data/wifi/raw/Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv"
)
DEFAULT_DESTINATION = Path(
    "data/smoke/wifi/raw/Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv"
)


def _reservoir_add(
    reservoir: list[list[str]],
    row: list[str],
    seen: int,
    target: int,
    rng: random.Random,
) -> None:
    if len(reservoir) < target:
        reservoir.append(row)
        return
    replacement = rng.randrange(seen)
    if replacement < target:
        reservoir[replacement] = row


def create_smoke_dataset(
    source: Path,
    destination: Path,
    *,
    benign_rows: int,
    anomaly_rows: int,
    seed: int,
) -> tuple[int, int]:
    if benign_rows <= 0 or anomaly_rows <= 0:
        raise ValueError("benign_rows and anomaly_rows must be positive")
    if not source.is_file():
        raise FileNotFoundError(f"Source dataset not found: {source}")

    benign: list[list[str]] = []
    anomalies: list[list[str]] = []
    benign_seen = 0
    anomaly_seen = 0
    benign_rng = random.Random(seed)
    anomaly_rng = random.Random(seed + 1)

    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        try:
            label_index = header.index("Label")
        except ValueError as exc:
            raise ValueError("Source CSV does not contain a Label column") from exc

        for row_number, row in enumerate(reader, start=2):
            if len(row) != len(header):
                raise ValueError(
                    f"Malformed CSV row {row_number}: expected {len(header)} fields, "
                    f"found {len(row)}"
                )
            label = row[label_index].strip().lower()
            if label == "benign":
                benign_seen += 1
                _reservoir_add(benign, row, benign_seen, benign_rows, benign_rng)
            else:
                anomaly_seen += 1
                _reservoir_add(
                    anomalies,
                    row,
                    anomaly_seen,
                    anomaly_rows,
                    anomaly_rng,
                )

    if len(benign) != benign_rows or len(anomalies) != anomaly_rows:
        raise ValueError(
            "Dataset does not contain enough rows for the requested smoke sample: "
            f"benign={len(benign)}/{benign_rows}, "
            f"anomaly={len(anomalies)}/{anomaly_rows}"
        )

    selected = benign + anomalies
    random.Random(seed + 2).shuffle(selected)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(selected)
    temporary.replace(destination)
    return len(benign), len(anomalies)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a small balanced CIC-IDS2018 CSV for smoke testing."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION)
    parser.add_argument("--benign-rows", type=int, default=1500)
    parser.add_argument("--anomaly-rows", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    benign, anomalies = create_smoke_dataset(
        args.source,
        args.destination,
        benign_rows=args.benign_rows,
        anomaly_rows=args.anomaly_rows,
        seed=args.seed,
    )
    print(f"Smoke dataset written to: {args.destination}")
    print(f"Rows: benign={benign}, anomaly={anomalies}, total={benign + anomalies}")


if __name__ == "__main__":
    main()
