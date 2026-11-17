from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.utils.hf import hf_from_pretrained_kwargs

from .base_processor import BaseProcessor


@dataclass(frozen=True)
class _AffinePermutation:
    """O(1)-memory deterministic permutation over ``range(size)``."""

    size: int
    multiplier: int
    offset: int

    def rank(self, ordinal: int) -> int:
        if self.size == 1:
            return 0
        return (self.multiplier * ordinal + self.offset) % self.size


@dataclass(frozen=True)
class _SplitPlan:
    permutations: dict[int, _AffinePermutation]
    intervals: dict[int, tuple[tuple[int, str | None], ...]]
    expected_counts: dict[str, dict[int, int]]

    def destination(self, label: int, ordinal: int) -> str | None:
        rank = self.permutations[label].rank(ordinal)
        for end, destination in self.intervals[label]:
            if rank < end:
                return destination
        return None


class WiFiProcessor(BaseProcessor):
    """Memory-bounded processor for Wi-Fi / network-flow CSV datasets.

    Session creation uses two streaming passes over the raw CSV: the first
    validates/counts rows and the second writes only selected rows. Exact split
    sizes come from deterministic O(1)-memory permutations, so the 4 GB
    CIC-IDS2018 file is never materialized as a pandas DataFrame.
    """

    PROCESSOR_SCHEMA_VERSION = 2
    MANIFEST_FILENAME = ".wifi_processing_manifest.json"
    TOKENIZED_SUCCESS_FILENAME = "_SUCCESS.json"
    _FINGERPRINT_SAMPLE_BYTES = 1024 * 1024
    _HASH_CHUNK_BYTES = 8 * 1024 * 1024
    _SUPPORTED_SPLITS = {"balanced_binary", "benign_only_anomaly_detection"}
    _SUPPORTED_TASKS = {"sequence_classification", "causal_lm"}
    _OUTPUT_METADATA_CANDIDATES = ("Flow ID", "Src IP", "Timestamp")
    _MISSING_TEXT = {"", "nan", "na", "none", "null"}
    _POSITIVE_INFINITY_TEXT = {"inf", "+inf", "infinity", "+infinity"}
    _NEGATIVE_INFINITY_TEXT = {"-inf", "-infinity"}

    DEFAULT_CONTENT_COLUMNS = [
        "Protocol", "Flow Duration", "Tot Fwd Pkts", "Tot Bwd Pkts",
        "TotLen Fwd Pkts", "TotLen Bwd Pkts", "Flow Byts/s",
        "Flow Bytes/s", "Flow Pkts/s", "Flow IAT Mean", "Fwd IAT Mean",
        "Bwd IAT Mean", "Pkt Len Mean", "Pkt Len Var", "SYN Flag Cnt",
        "ACK Flag Cnt", "PSH Flag Cnt",
    ]

    def __init__(self, config):
        super().__init__(config)
        self._last_processing_stats: dict[str, Any] | None = None
        self._cached_raw_fingerprint: dict[str, Any] | None = None

    def _get_training_task(self) -> str:
        return str(self.config.get("training_task", "causal_lm")).strip().lower()

    def _get_split_strategy(self) -> str:
        return str(
            self.config.get("wifi_split_strategy", "benign_only_anomaly_detection")
        ).strip().lower()

    @staticmethod
    def _normalize_key(value: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())

    @staticmethod
    def _slugify(value: str) -> str:
        slug = re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")
        return slug or "field"

    def _column_lookup(self, columns: Iterable[str]) -> dict[str, str]:
        lookup: dict[str, str] = {}
        for column in columns:
            key = self._normalize_key(column)
            if key in lookup and lookup[key] != column:
                raise ValueError(
                    "Raw CSV contains ambiguous columns after normalization: "
                    f"{lookup[key]!r} and {column!r}."
                )
            lookup[key] = column
        return lookup

    def _resolve_existing_columns(
        self, columns: Iterable[str], candidates: Iterable[str]
    ) -> list[str]:
        lookup = self._column_lookup(columns)
        resolved: list[str] = []
        seen: set[str] = set()
        for candidate in candidates:
            actual = lookup.get(self._normalize_key(candidate))
            if actual and actual not in seen:
                resolved.append(actual)
                seen.add(actual)
        return resolved

    def _resolve_raw_csv_path(self) -> str:
        configured_name = self.config.get("raw_csv_file")
        if configured_name:
            candidate = (
                str(configured_name)
                if os.path.isabs(str(configured_name))
                else os.path.join(self.raw_path, str(configured_name))
            )
            if not os.path.isfile(candidate):
                raise FileNotFoundError(
                    f"Configured raw CSV not found: {candidate}. "
                    f"Place the dataset in {self.raw_path} or update raw_csv_file."
                )
            return candidate
        candidates = sorted(
            name for name in os.listdir(self.raw_path)
            if name.lower().endswith(".csv")
            and os.path.isfile(os.path.join(self.raw_path, name))
        )
        if len(candidates) == 1:
            return os.path.join(self.raw_path, candidates[0])
        if len(candidates) > 1:
            raise ValueError(
                "Multiple raw CSV files found in wifi/raw and raw_csv_file is not set. "
                f"Candidates: {candidates}"
            )
        raise FileNotFoundError(f"No supported raw WiFi CSV found in {self.raw_path}.")

    def _raw_nrows(self) -> int | None:
        value = self.config.get("raw_nrows")
        if value is None:
            return None
        value = int(value)
        if value <= 0:
            raise ValueError("raw_nrows must be a positive integer or null.")
        return value

    def _validate_config(self) -> None:
        task = self._get_training_task()
        strategy = self._get_split_strategy()
        if task not in self._SUPPORTED_TASKS:
            raise ValueError(
                f"Unsupported training_task={task!r}. Use one of {sorted(self._SUPPORTED_TASKS)}."
            )
        if strategy not in self._SUPPORTED_SPLITS:
            raise ValueError(
                f"Unsupported wifi_split_strategy={strategy!r}. "
                f"Use one of {sorted(self._SUPPORTED_SPLITS)}."
            )
        if strategy == "balanced_binary" and task != "sequence_classification":
            raise ValueError(
                "wifi_split_strategy='balanced_binary' requires "
                "training_task='sequence_classification'."
            )
        if strategy == "benign_only_anomaly_detection" and task != "causal_lm":
            raise ValueError(
                "wifi_split_strategy='benign_only_anomaly_detection' requires "
                "training_task='causal_lm'."
            )
        if strategy == "balanced_binary":
            fraction = float(self.config.get("train_fraction_per_class", 0.8))
            if not 0.0 < fraction < 1.0:
                raise ValueError("train_fraction_per_class must be strictly between 0 and 1.")
            cap = self.config.get("balanced_class_cap")
            if cap is not None and int(cap) <= 1:
                raise ValueError("balanced_class_cap must be greater than 1 or null.")
            anchor = str(self.config.get("balanced_anchor", "minority")).strip().lower()
            if anchor != "minority" and cap is None:
                raise ValueError(
                    "balanced_anchor must be 'minority' unless balanced_class_cap is set."
                )
        else:
            train_fraction = float(self.config.get("train_benign_fraction", 0.8))
            calibration_fraction = float(
                self.config.get("benign_calibration_fraction", 0.0)
            )
            if not 0.0 < train_fraction <= 1.0:
                raise ValueError("train_benign_fraction must be in (0, 1].")
            if not 0.0 <= calibration_fraction <= 1.0:
                raise ValueError("benign_calibration_fraction must be in [0, 1].")
        for key in (
            "calibration_benign_cap", "benign_train_cap", "test_benign_cap",
            "test_anomaly_cap",
        ):
            value = self.config.get(key)
            if value is not None and int(value) < 0:
                raise ValueError(f"{key} must be non-negative or null.")
        self._expected_raw_sha256()
        self._raw_nrows()

    def _read_header(self, file_path: str) -> list[str]:
        with open(file_path, encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            try:
                header = [column.strip() for column in next(reader)]
            except StopIteration as exc:
                raise ValueError(f"Raw CSV is empty: {file_path}") from exc
        if not header or any(not column for column in header):
            raise ValueError("Raw CSV contains an empty column name.")
        self._column_lookup(header)
        return header

    def _iter_raw_rows(self, file_path: str, expected_columns: int):
        limit = self._raw_nrows()
        csv.field_size_limit(max(csv.field_size_limit(), 10 * 1024 * 1024))
        with open(file_path, encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            next(reader, None)
            yielded = 0
            for line_number, row in enumerate(reader, start=2):
                if limit is not None and yielded >= limit:
                    break
                if len(row) != expected_columns:
                    raise ValueError(
                        f"Malformed raw CSV row at line {line_number}: expected "
                        f"{expected_columns} fields, found {len(row)}."
                    )
                yielded += 1
                yield line_number, row

    def _resolve_label_column(self, header: list[str]) -> str:
        configured = str(self.config.get("label_column", "Label"))
        resolved = self._resolve_existing_columns(header, (configured, "label", "Label"))
        if not resolved:
            raise ValueError(f"No label column found in raw CSV. Expected {configured!r}.")
        return resolved[0]

    def _normalize_label(self, value: Any) -> tuple[int, str]:
        raw = "" if value is None else str(value).strip()
        if not raw:
            raise ValueError("Encountered a raw row with an empty label.")
        try:
            numeric = float(raw)
        except ValueError:
            numeric = None
        if numeric is not None and math.isfinite(numeric) and numeric in (0.0, 1.0):
            return int(numeric), raw
        configured_normal = self.config.get(
            "normal_label_values", ["Benign", "BENIGN", "benign", "Normal", "normal"]
        )
        normal_values = {self._normalize_key(item) for item in configured_normal}
        normal_values.update({"0", "benign", "normal"})
        return (0 if self._normalize_key(raw) in normal_values else 1), raw

    @classmethod
    def _classify_value(cls, value: Any) -> tuple[str, str]:
        if value is None:
            return "MISSING", "MISSING"
        if isinstance(value, float):
            if math.isnan(value):
                return "MISSING", "MISSING"
            if math.isinf(value):
                token = "POS_INF" if value > 0 else "NEG_INF"
                return token, token
        text = str(value).strip()
        lowered = text.lower()
        if lowered in cls._MISSING_TEXT:
            return "MISSING", "MISSING"
        if lowered in cls._POSITIVE_INFINITY_TEXT:
            return "POS_INF", "POS_INF"
        if lowered in cls._NEGATIVE_INFINITY_TEXT:
            return "NEG_INF", "NEG_INF"
        try:
            numeric = float(text)
        except ValueError:
            return text, "FINITE"
        if math.isnan(numeric):
            return "MISSING", "MISSING"
        if math.isinf(numeric):
            token = "POS_INF" if numeric > 0 else "NEG_INF"
            return token, token
        if numeric.is_integer():
            return str(int(numeric)), "FINITE"
        return f"{numeric:.6g}", "FINITE"

    def _format_value(self, value: Any) -> str:
        return self._classify_value(value)[0]

    def _make_permutation(self, size: int, salt: str) -> _AffinePermutation:
        if size <= 0:
            raise ValueError("Cannot build a split permutation for an empty class.")
        if size == 1:
            return _AffinePermutation(size=1, multiplier=0, offset=0)
        seed = int(self.config.get("random_seed", 42))
        digest = hashlib.sha256(f"{seed}:{salt}:{size}".encode()).digest()
        multiplier = int.from_bytes(digest[:8], "big") % size or 1
        while math.gcd(multiplier, size) != 1:
            multiplier = (multiplier + 1) % size or 1
        offset = int.from_bytes(digest[8:16], "big") % size
        return _AffinePermutation(size, multiplier, offset)

    @staticmethod
    def _empty_expected_counts() -> dict[str, dict[int, int]]:
        return {
            "train": {0: 0, 1: 0}, "test": {0: 0, 1: 0},
            "calibration": {0: 0, 1: 0},
        }

    def _build_split_plan(self, class_counts: dict[int, int]) -> _SplitPlan:
        benign_count, anomaly_count = class_counts[0], class_counts[1]
        if benign_count == 0 or anomaly_count == 0:
            raise ValueError(
                "Both benign and anomalous rows are required after label normalization."
            )
        permutations = {
            0: self._make_permutation(benign_count, "benign"),
            1: self._make_permutation(anomaly_count, "anomaly"),
        }
        expected = self._empty_expected_counts()
        if self._get_split_strategy() == "balanced_binary":
            configured_cap = self.config.get("balanced_class_cap")
            target = min(benign_count, anomaly_count)
            if configured_cap is not None:
                target = min(target, int(configured_cap))
            if target <= 1:
                raise ValueError("Balanced binary split produced too few rows per class.")
            fraction = float(self.config.get("train_fraction_per_class", 0.8))
            train_count = min(max(int(target * fraction), 1), target - 1)
            test_count = target - train_count
            calibration_count = min(
                int(self.config.get("calibration_benign_cap") or 0),
                max(0, benign_count - target),
            )
            expected["train"] = {0: train_count, 1: train_count}
            expected["test"] = {0: test_count, 1: test_count}
            expected["calibration"] = {0: calibration_count, 1: 0}
            intervals = {
                0: (
                    (train_count, "train"), (target, "test"),
                    (target + calibration_count, "calibration"),
                ),
                1: ((train_count, "train"), (target, "test")),
            }
            return _SplitPlan(permutations, intervals, expected)

        train_cap = self.config.get("benign_train_cap")
        benign_train = (
            int(benign_count * float(self.config.get("train_benign_fraction", 0.8)))
            if train_cap is None else min(int(train_cap), benign_count)
        )
        if benign_train <= 0:
            raise ValueError("The benign training split would be empty.")
        remaining = benign_count - benign_train
        calibration_pool = int(
            remaining * float(self.config.get("benign_calibration_fraction", 0.0))
        )
        calibration_cap = self.config.get("calibration_benign_cap")
        calibration = calibration_pool
        if calibration_cap is not None:
            calibration = min(calibration_pool, int(calibration_cap))
        # Capping calibration must not move the unselected part of the original
        # calibration pool into the test set. Preserve the legacy split boundary
        # and represent capped-out rows as an explicit discarded interval.
        benign_test = remaining - calibration_pool
        if self.config.get("test_benign_cap") is not None:
            benign_test = min(benign_test, int(self.config["test_benign_cap"]))
        anomaly_test = anomaly_count
        if self.config.get("test_anomaly_cap") is not None:
            anomaly_test = min(anomaly_test, int(self.config["test_anomaly_cap"]))
        if bool(self.config.get("test_balance", False)):
            benign_test = anomaly_test = min(benign_test, anomaly_test)
        expected["train"] = {0: benign_train, 1: 0}
        expected["test"] = {0: benign_test, 1: anomaly_test}
        expected["calibration"] = {0: calibration, 1: 0}
        intervals = {
            0: (
                (benign_train, "train"),
                (benign_train + calibration, "calibration"),
                (benign_train + calibration_pool, None),
                (benign_train + calibration_pool + benign_test, "test"),
            ),
            1: ((anomaly_test, "test"),),
        }
        return _SplitPlan(permutations, intervals, expected)

    def _create_temp_csvs(self, splits: Iterable[str], header: list[str]):
        files: dict[str, Any] = {}
        paths: dict[str, str] = {}
        writers: dict[str, Any] = {}
        for split in splits:
            fd, temp_path = tempfile.mkstemp(
                prefix=f".{split}-", suffix=".csv.tmp", dir=self.processed_path
            )
            handle = os.fdopen(fd, "w", encoding="utf-8", newline="")
            writer = csv.writer(handle)
            writer.writerow(header)
            files[split], paths[split], writers[split] = handle, temp_path, writer
        return files, paths, writers

    def create_sessions(self):
        self._validate_config()
        raw_path = self._resolve_raw_csv_path()
        # Validate the configured full checksum before spending time creating
        # derived artifacts. The result is cached and reused by the manifest.
        self._raw_file_fingerprint()
        header = self._read_header(raw_path)
        header_index = {column: index for index, column in enumerate(header)}
        label_column = self._resolve_label_column(header)
        label_index = header_index[label_column]
        content_columns = self._resolve_existing_columns(
            header, self.config.get("wifi_content_columns", self.DEFAULT_CONTENT_COLUMNS)
        )
        if not content_columns:
            raise ValueError(
                "No configured feature column exists in the raw CSV. "
                "Check wifi_content_columns and the raw schema."
            )
        metadata_columns = self._resolve_existing_columns(
            header, self._OUTPUT_METADATA_CANDIDATES
        )
        output_header = [*metadata_columns, "Label", "Content"]

        print(f"Pass 1/2: validating and counting rows in {raw_path} ...")
        class_counts = {0: 0, 1: 0}
        raw_label_counts: dict[str, int] = {}
        for _line_number, row in self._iter_raw_rows(raw_path, len(header)):
            label, raw_label = self._normalize_label(row[label_index])
            class_counts[label] += 1
            raw_label_counts[raw_label] = raw_label_counts.get(raw_label, 0) + 1

        plan = self._build_split_plan(class_counts)
        active_splits = ["train", "test"]
        if sum(plan.expected_counts["calibration"].values()) > 0:
            active_splits.append("calibration")
        files, temp_paths, writers = self._create_temp_csvs(active_splits, output_header)
        actual_counts = self._empty_expected_counts()
        class_ordinals = {0: 0, 1: 0}
        nonfinite_stats: dict[str, dict[str, dict[str, int]]] = {}
        metadata_indices = [(column, header_index[column]) for column in metadata_columns]
        content_indices = [(column, header_index[column]) for column in content_columns]

        print(
            "Pass 2/2: selecting exact deterministic splits and writing slim CSVs "
            f"with {len(output_header)} columns ..."
        )
        try:
            for _line_number, row in self._iter_raw_rows(raw_path, len(header)):
                label, _raw_label = self._normalize_label(row[label_index])
                ordinal = class_ordinals[label]
                class_ordinals[label] += 1
                destination = plan.destination(label, ordinal)
                if destination is None:
                    continue
                content_parts: list[str] = []
                for column, index in content_indices:
                    formatted, kind = self._classify_value(row[index])
                    content_parts.append(f"{self._slugify(column)} {formatted}")
                    if kind != "FINITE":
                        by_kind = nonfinite_stats.setdefault(column, {}).setdefault(
                            kind, {"0": 0, "1": 0}
                        )
                        by_kind[str(label)] += 1
                output_row = [row[index].strip() for _, index in metadata_indices]
                output_row.extend((label, " ".join(content_parts)))
                writers[destination].writerow(output_row)
                actual_counts[destination][label] += 1
        except Exception:
            for handle in files.values():
                handle.close()
            for temp_path in temp_paths.values():
                try:
                    os.unlink(temp_path)
                except FileNotFoundError:
                    pass
            raise
        else:
            for handle in files.values():
                handle.flush()
                os.fsync(handle.fileno())
                handle.close()

        if actual_counts != plan.expected_counts:
            for temp_path in temp_paths.values():
                os.unlink(temp_path)
            raise RuntimeError(
                "Internal split accounting mismatch: "
                f"expected={plan.expected_counts}, actual={actual_counts}"
            )
        for split, temp_path in temp_paths.items():
            os.replace(temp_path, os.path.join(self.processed_path, f"{split}.csv"))
        calibration_path = os.path.join(self.processed_path, "calibration.csv")
        if "calibration" not in active_splits and os.path.exists(calibration_path):
            os.unlink(calibration_path)

        self._last_processing_stats = {
            "raw_rows": sum(class_counts.values()),
            "class_counts": {str(key): value for key, value in class_counts.items()},
            "raw_label_counts": raw_label_counts,
            "split_counts": {
                split: {str(key): value for key, value in counts.items()}
                for split, counts in actual_counts.items()
            },
            "content_columns": content_columns,
            "output_columns": output_header,
            "nonfinite_tokens": nonfinite_stats,
            "split_permutations": {
                str(label): {
                    "size": permutation.size,
                    "multiplier": permutation.multiplier,
                    "offset": permutation.offset,
                }
                for label, permutation in plan.permutations.items()
            },
        }
        print(
            "Created deterministic splits: "
            f"train={sum(actual_counts['train'].values())}, "
            f"test={sum(actual_counts['test'].values())}, "
            f"calibration={sum(actual_counts['calibration'].values())}."
        )
        if nonfinite_stats:
            print(
                "Non-finite/missing values were encoded explicitly as MISSING, "
                "POS_INF or NEG_INF; counts will be stored in the manifest."
            )

    @staticmethod
    def _atomic_rewrite_csv(file_path: str, transform_content) -> None:
        directory = os.path.dirname(file_path)
        fd, temp_path = tempfile.mkstemp(
            prefix=f".{Path(file_path).stem}-sanitize-", suffix=".tmp", dir=directory
        )
        try:
            with open(file_path, encoding="utf-8", newline="") as source, os.fdopen(
                fd, "w", encoding="utf-8", newline=""
            ) as target:
                reader, writer = csv.reader(source), csv.writer(target)
                header = next(reader)
                try:
                    content_index = header.index("Content")
                except ValueError as exc:
                    raise ValueError(f"{file_path} has no Content column.") from exc
                writer.writerow(header)
                for row in reader:
                    row[content_index] = transform_content(row[content_index])
                    writer.writerow(row)
                target.flush()
                os.fsync(target.fileno())
            os.replace(temp_path, file_path)
        except Exception:
            try:
                os.close(fd)
            except OSError:
                pass
            try:
                os.unlink(temp_path)
            except FileNotFoundError:
                pass
            raise

    def preprocess_and_sanitize(self):
        ip_pattern = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
        mac_pattern = re.compile(r"\b(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}\b")

        def sanitize(text: str) -> str:
            return mac_pattern.sub("MAC_ADDR", ip_pattern.sub("IP_ADDR", str(text)))

        for split in ("train", "test", "calibration"):
            file_path = os.path.join(self.processed_path, f"{split}.csv")
            if os.path.isfile(file_path):
                self._atomic_rewrite_csv(file_path, sanitize)

    def _expected_raw_sha256(self) -> str | None:
        configured = self.config.get("raw_csv_sha256")
        if configured is None:
            return None
        expected = str(configured).strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError("raw_csv_sha256 must contain exactly 64 hexadecimal characters.")
        return expected

    @classmethod
    def _sha256_file(cls, file_path: str) -> str:
        digest = hashlib.sha256()
        with open(file_path, "rb") as handle:
            while chunk := handle.read(cls._HASH_CHUNK_BYTES):
                digest.update(chunk)
        return digest.hexdigest()

    def _raw_file_fingerprint(self) -> dict[str, Any]:
        raw_path = self._resolve_raw_csv_path()
        stat = os.stat(raw_path)
        expected_sha256 = self._expected_raw_sha256()
        cache = self._cached_raw_fingerprint
        if (
            cache
            and cache.get("size") == stat.st_size
            and cache.get("mtime_ns") == stat.st_mtime_ns
            and cache.get("expected_sha256") == expected_sha256
        ):
            return cache

        cache = {
            "name": os.path.basename(raw_path), "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns, "expected_sha256": expected_sha256,
        }
        if expected_sha256 is not None:
            actual_sha256 = self._sha256_file(raw_path)
            if actual_sha256 != expected_sha256:
                raise ValueError(
                    "Raw CSV SHA-256 mismatch: "
                    f"expected {expected_sha256}, found {actual_sha256} at {raw_path}."
                )
            cache["sha256"] = actual_sha256
        else:
            digest = hashlib.sha256()
            with open(raw_path, "rb") as handle:
                digest.update(handle.read(self._FINGERPRINT_SAMPLE_BYTES))
                if stat.st_size > self._FINGERPRINT_SAMPLE_BYTES:
                    handle.seek(max(0, stat.st_size - self._FINGERPRINT_SAMPLE_BYTES))
                    digest.update(handle.read(self._FINGERPRINT_SAMPLE_BYTES))
            cache["edge_sha256"] = digest.hexdigest()
        self._cached_raw_fingerprint = cache
        return cache

    def _processed_config_projection(self) -> dict[str, Any]:
        keys = (
            "dataset_name", "raw_csv_file", "raw_csv_sha256", "raw_nrows", "label_column",
            "normal_label_values", "wifi_content_columns", "training_task",
            "wifi_split_strategy", "balanced_anchor", "balanced_class_cap",
            "train_fraction_per_class", "train_benign_fraction",
            "benign_calibration_fraction", "benign_train_cap",
            "calibration_benign_cap", "test_benign_cap", "test_anomaly_cap",
            "test_balance", "random_seed",
        )
        return {key: self.config.get(key) for key in keys}

    @staticmethod
    def _json_fingerprint(payload: Any) -> str:
        serialized = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        return hashlib.sha256(serialized).hexdigest()

    def _processed_fingerprint(self) -> str:
        return self._json_fingerprint({
            "processor_schema_version": self.PROCESSOR_SCHEMA_VERSION,
            "raw": self._raw_file_fingerprint(),
            "config": self._processed_config_projection(),
        })

    @property
    def _manifest_path(self) -> str:
        return os.path.join(self.processed_path, self.MANIFEST_FILENAME)

    @staticmethod
    def _write_json_atomic(path: str, payload: Any) -> None:
        directory = os.path.dirname(path)
        fd, temp_path = tempfile.mkstemp(prefix=".manifest-", suffix=".tmp", dir=directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, path)
        except Exception:
            try:
                os.close(fd)
            except OSError:
                pass
            try:
                os.unlink(temp_path)
            except FileNotFoundError:
                pass
            raise

    def _mark_processed_cache_complete(self):
        if self._last_processing_stats is None:
            raise RuntimeError("Cannot write a manifest before processing completes.")
        outputs: dict[str, Any] = {}
        for split in ("train", "test", "calibration"):
            path = os.path.join(self.processed_path, f"{split}.csv")
            if not os.path.isfile(path):
                continue
            stat = os.stat(path)
            with open(path, encoding="utf-8", newline="") as handle:
                header = next(csv.reader(handle))
            split_counts = self._last_processing_stats["split_counts"][split]
            outputs[os.path.basename(path)] = {
                "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                "rows": sum(split_counts.values()), "columns": header,
            }
        manifest = {
            "processor_schema_version": self.PROCESSOR_SCHEMA_VERSION,
            "fingerprint": self._processed_fingerprint(),
            "raw": self._raw_file_fingerprint(),
            "config": self._processed_config_projection(),
            "outputs": outputs,
            "statistics": self._last_processing_stats,
        }
        self._write_json_atomic(self._manifest_path, manifest)

    def _is_processed_cache_valid(self, required_paths):
        if not os.path.isfile(self._manifest_path):
            return False
        try:
            with open(self._manifest_path, encoding="utf-8") as handle:
                manifest = json.load(handle)
            if manifest.get("fingerprint") != self._processed_fingerprint():
                return False
            outputs = manifest.get("outputs", {})
            if not all(os.path.isfile(path) for path in required_paths):
                return False
            if not {"train.csv", "test.csv"}.issubset(outputs):
                return False
            for filename, metadata in outputs.items():
                path = os.path.join(self.processed_path, filename)
                if not os.path.isfile(path):
                    return False
                stat = os.stat(path)
                if (
                    stat.st_size != metadata.get("size")
                    or stat.st_mtime_ns != metadata.get("mtime_ns")
                ):
                    return False
                with open(path, encoding="utf-8", newline="") as csv_file:
                    if next(csv.reader(csv_file)) != metadata.get("columns"):
                        return False
            calibration_path = os.path.join(self.processed_path, "calibration.csv")
            if os.path.exists(calibration_path) != ("calibration.csv" in outputs):
                return False
            return True
        except (OSError, ValueError, TypeError, json.JSONDecodeError, StopIteration):
            return False

    def _tokenized_fingerprint(self) -> str:
        return self._json_fingerprint({
            "processed_fingerprint": self._processed_fingerprint(),
            "model_name": self.config.get("model_name"),
            "hf_revision": self.config.get("hf_revision"),
            "training_task": self._get_training_task(),
            "max_length": int(
                self.config.get("max_length", self.config.get("eval_max_length", 1024))
            ),
            "use_legacy_tokenization": bool(self.config.get("use_legacy_tokenization", False)),
            "use_legacy_trainer": bool(self.config.get("use_legacy_trainer", False)),
        })

    def _is_tokenized_cache_valid(self):
        marker_path = os.path.join(self.tokenized_path, self.TOKENIZED_SUCCESS_FILENAME)
        if not os.path.isfile(marker_path):
            return False
        try:
            with open(marker_path, encoding="utf-8") as handle:
                marker = json.load(handle)
            if marker.get("fingerprint") != self._tokenized_fingerprint():
                return False
            files = marker.get("files", {})
            required = {
                "dataset_dict.json", os.path.join("train", "dataset_info.json"),
                os.path.join("train", "state.json"),
            }
            if not required.issubset(files) or not any(
                name.endswith(".arrow") for name in files
            ):
                return False
            for relative_path, size in files.items():
                path = os.path.join(self.tokenized_path, relative_path)
                if not os.path.isfile(path) or os.path.getsize(path) != size:
                    return False
            return True
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            return False

    @staticmethod
    def _directory_file_sizes(directory: str) -> dict[str, int]:
        files: dict[str, int] = {}
        for root, _directories, filenames in os.walk(directory):
            for filename in filenames:
                path = os.path.join(root, filename)
                files[os.path.relpath(path, directory)] = os.path.getsize(path)
        return files

    def _install_tokenized_directory(self, staged_dataset: str) -> None:
        backup = None
        try:
            if os.path.exists(self.tokenized_path):
                backup = os.path.join(
                    self.processed_path, f".tokenized-backup-{uuid.uuid4().hex}"
                )
                os.replace(self.tokenized_path, backup)
            os.replace(staged_dataset, self.tokenized_path)
        except Exception:
            if backup and os.path.exists(backup) and not os.path.exists(self.tokenized_path):
                os.replace(backup, self.tokenized_path)
            raise
        else:
            if backup:
                shutil.rmtree(backup) if os.path.isdir(backup) else os.unlink(backup)

    def tokenize_dataset(self):
        try:
            from datasets import Dataset, DatasetDict
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Tokenization requires the 'datasets' and 'transformers' packages."
            ) from exc
        train_path = os.path.join(self.processed_path, "train.csv")
        if not os.path.isfile(train_path):
            raise FileNotFoundError(f"Training split not found: {train_path}")
        training_task = self._get_training_task()
        dataset = Dataset.from_csv(train_path)
        if training_task == "sequence_classification":
            columns = ["Content", "Label"]
            rename_map = {"Content": "text", "Label": "labels"}
        else:
            columns = ["Content"]
            rename_map = {"Content": "text"}
        if "Src IP" in dataset.column_names:
            columns.append("Src IP")
            rename_map["Src IP"] = "src_ip"
        if "Timestamp" in dataset.column_names:
            columns.append("Timestamp")
            rename_map["Timestamp"] = "timestamp"
        dataset = dataset.remove_columns(
            [column for column in dataset.column_names if column not in columns]
        ).rename_columns(rename_map)
        tokenizer = AutoTokenizer.from_pretrained(
            self.config["model_name"], **hf_from_pretrained_kwargs(self.config)
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
        max_length = int(
            self.config.get("max_length", self.config.get("eval_max_length", 1024))
        )

        def preprocess(examples):
            texts = examples["text"]
            if training_task != "sequence_classification" and tokenizer.eos_token:
                texts = [text + tokenizer.eos_token for text in texts]
            use_legacy = bool(
                self.config.get("use_legacy_tokenization", False)
                or self.config.get("use_legacy_trainer", False)
            )
            kwargs: dict[str, Any] = {"truncation": True, "max_length": max_length}
            if training_task != "sequence_classification" and use_legacy:
                kwargs.update({"padding": "max_length", "padding_side": "right"})
            return tokenizer(texts, **kwargs)

        tokenized = dataset.map(preprocess, batched=True, remove_columns=["text"])
        if training_task != "sequence_classification" and self.config.get(
            "use_legacy_trainer", False
        ):
            tokenized = tokenized.map(
                lambda examples: {"labels": examples["input_ids"]}, batched=True
            )
        final_dataset = DatasetDict({"train": tokenized})
        stage_root = tempfile.mkdtemp(prefix=".tokenized-stage-", dir=self.processed_path)
        staged_dataset = os.path.join(stage_root, "dataset")
        try:
            final_dataset.save_to_disk(staged_dataset)
            marker = {
                "fingerprint": self._tokenized_fingerprint(),
                "files": self._directory_file_sizes(staged_dataset),
            }
            self._write_json_atomic(
                os.path.join(staged_dataset, self.TOKENIZED_SUCCESS_FILENAME), marker
            )
            self._install_tokenized_directory(staged_dataset)
        finally:
            shutil.rmtree(stage_root, ignore_errors=True)
        print(f"Tokenized WiFi dataset saved atomically to {self.tokenized_path}")
