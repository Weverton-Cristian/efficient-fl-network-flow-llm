import csv
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.data_processing.wifi_processor import WiFiProcessor


class WiFiProcessorTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.raw_dir = self.root / "wifi" / "raw"
        self.raw_dir.mkdir(parents=True)
        self.raw_path = self.raw_dir / "raw.csv"
        self.config = {
            "dataset_name": "wifi",
            "data_base_path": str(self.root),
            "raw_csv_file": "raw.csv",
            "label_column": "Label",
            "normal_label_values": ["Benign"],
            "wifi_content_columns": ["Protocol", "Flow Byts/s"],
            "training_task": "sequence_classification",
            "wifi_split_strategy": "balanced_binary",
            "balanced_anchor": "minority",
            "balanced_class_cap": None,
            "train_fraction_per_class": 0.75,
            "calibration_benign_cap": 3,
            "test_balance": False,
            "random_seed": 42,
            "model_name": "local/test-model",
        }
        self._write_dataset(benign=20, anomaly=8)

    def tearDown(self):
        self.temp_dir.cleanup()

    def _write_dataset(self, *, benign, anomaly):
        with self.raw_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "Flow ID",
                    "Src IP",
                    "Timestamp",
                    "Protocol",
                    "Flow Byts/s",
                    "Unused Feature",
                    "Label",
                ]
            )
            for index in range(benign):
                writer.writerow(
                    [
                        f"benign-{index}",
                        "10.0.0.1",
                        "20/02/2018 01:00:00",
                        6,
                        index,
                        "must-not-be-persisted",
                        "Benign",
                    ]
                )
            for index in range(anomaly):
                writer.writerow(
                    [
                        f"attack-{index}",
                        "10.0.0.2",
                        "20/02/2018 02:00:00",
                        6,
                        index,
                        "must-not-be-persisted",
                        "DDoS attacks-LOIC-HTTP",
                    ]
                )

    @staticmethod
    def _read_rows(path):
        with open(path, encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    def _process(self, config=None):
        processor = WiFiProcessor(config or self.config)
        processor.create_sessions()
        processor.preprocess_and_sanitize()
        return processor

    def test_streaming_balanced_split_is_exact_slim_disjoint_and_deterministic(self):
        processor = self._process()
        processed = Path(processor.processed_path)

        train = self._read_rows(processed / "train.csv")
        test = self._read_rows(processed / "test.csv")
        calibration = self._read_rows(processed / "calibration.csv")
        self.assertEqual(len(train), 12)
        self.assertEqual(len(test), 4)
        self.assertEqual(len(calibration), 3)
        self.assertEqual(
            {row["Label"] for row in train},
            {"0", "1"},
        )
        self.assertEqual(
            [sum(row["Label"] == label for row in train) for label in ("0", "1")],
            [6, 6],
        )
        self.assertEqual(
            [sum(row["Label"] == label for row in test) for label in ("0", "1")],
            [2, 2],
        )
        self.assertTrue(all(row["Label"] == "0" for row in calibration))
        expected_columns = {"Flow ID", "Src IP", "Timestamp", "Label", "Content"}
        self.assertEqual(set(train[0]), expected_columns)
        self.assertNotIn("Unused Feature", train[0])

        ids_by_split = [
            {row["Flow ID"] for row in rows}
            for rows in (train, test, calibration)
        ]
        self.assertTrue(ids_by_split[0].isdisjoint(ids_by_split[1]))
        self.assertTrue(ids_by_split[0].isdisjoint(ids_by_split[2]))
        self.assertTrue(ids_by_split[1].isdisjoint(ids_by_split[2]))

        first_bytes = {
            name: (processed / name).read_bytes()
            for name in ("train.csv", "test.csv", "calibration.csv")
        }
        second = self._process()
        self.assertEqual(
            first_bytes,
            {
                name: (Path(second.processed_path) / name).read_bytes()
                for name in first_bytes
            },
        )

    def test_real_dataset_counts_produce_required_constant_memory_plan(self):
        production_config = dict(self.config)
        production_config["train_fraction_per_class"] = 0.8
        production_config["calibration_benign_cap"] = 35000
        processor = WiFiProcessor(production_config)
        plan = processor._build_split_plan({0: 7_372_557, 1: 576_191})
        self.assertEqual(plan.expected_counts["train"], {0: 460_952, 1: 460_952})
        self.assertEqual(plan.expected_counts["test"], {0: 115_239, 1: 115_239})
        self.assertEqual(plan.expected_counts["calibration"], {0: 35_000, 1: 0})
        self.assertEqual(set(plan.permutations), {0, 1})
        self.assertFalse(any(isinstance(value, set) for value in vars(plan).values()))

    def test_benign_only_calibration_cap_does_not_expand_test_split(self):
        config = dict(self.config)
        config.update(
            {
                "training_task": "causal_lm",
                "wifi_split_strategy": "benign_only_anomaly_detection",
                "train_benign_fraction": 0.8,
                "benign_calibration_fraction": 0.5,
                "calibration_benign_cap": 3,
            }
        )
        plan = WiFiProcessor(config)._build_split_plan({0: 100, 1: 20})
        self.assertEqual(plan.expected_counts["train"], {0: 80, 1: 0})
        self.assertEqual(plan.expected_counts["calibration"], {0: 3, 1: 0})
        self.assertEqual(plan.expected_counts["test"], {0: 10, 1: 20})

        destinations = [plan.destination(0, ordinal) for ordinal in range(100)]
        self.assertEqual(destinations.count("train"), 80)
        self.assertEqual(destinations.count("calibration"), 3)
        self.assertEqual(destinations.count("test"), 10)
        self.assertEqual(destinations.count(None), 7)

    def test_missing_and_infinities_are_distinct_explicit_tokens(self):
        classify = WiFiProcessor._classify_value
        self.assertEqual(classify(""), ("MISSING", "MISSING"))
        self.assertEqual(classify("NaN"), ("MISSING", "MISSING"))
        self.assertEqual(classify("Infinity"), ("POS_INF", "POS_INF"))
        self.assertEqual(classify("+inf"), ("POS_INF", "POS_INF"))
        self.assertEqual(classify("-Infinity"), ("NEG_INF", "NEG_INF"))
        self.assertEqual(classify("1.25"), ("1.25", "FINITE"))

    def test_manifest_invalidates_on_config_or_output_change(self):
        processor = self._process()
        processor._mark_processed_cache_complete()
        required = [
            os.path.join(processor.processed_path, "train.csv"),
            os.path.join(processor.processed_path, "test.csv"),
        ]
        self.assertTrue(processor._is_processed_cache_valid(required))
        with open(processor._manifest_path, encoding="utf-8") as handle:
            manifest = json.load(handle)
        self.assertEqual(manifest["statistics"]["split_counts"]["train"], {"0": 6, "1": 6})

        changed = dict(self.config)
        changed["random_seed"] = 99
        self.assertFalse(WiFiProcessor(changed)._is_processed_cache_valid(required))

        with open(required[0], "a", encoding="utf-8") as handle:
            handle.write("corruption\n")
        self.assertFalse(processor._is_processed_cache_valid(required))

    def test_full_raw_checksum_is_validated_and_cached_per_processor(self):
        expected = hashlib.sha256(self.raw_path.read_bytes()).hexdigest()
        config = dict(self.config)
        config["raw_csv_sha256"] = expected
        processor = WiFiProcessor(config)
        with patch.object(
            processor, "_sha256_file", wraps=processor._sha256_file
        ) as calculate_sha256:
            first = processor._raw_file_fingerprint()
            second = processor._raw_file_fingerprint()
        self.assertIs(first, second)
        self.assertEqual(first["sha256"], expected)
        self.assertEqual(calculate_sha256.call_count, 1)

        invalid = dict(config)
        invalid["raw_csv_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            WiFiProcessor(invalid).create_sessions()
        self.assertFalse((self.root / "wifi" / "processed" / "train.csv").exists())

    def test_tokenized_fingerprint_tracks_huggingface_revision(self):
        first = dict(self.config, hf_revision="revision-a")
        second = dict(self.config, hf_revision="revision-b")
        self.assertNotEqual(
            WiFiProcessor(first)._tokenized_fingerprint(),
            WiFiProcessor(second)._tokenized_fingerprint(),
        )

    def test_obsolete_calibration_file_is_removed(self):
        first = self._process()
        calibration = Path(first.processed_path) / "calibration.csv"
        self.assertTrue(calibration.exists())
        changed = dict(self.config)
        changed["calibration_benign_cap"] = 0
        second = self._process(changed)
        self.assertFalse(Path(second.processed_path, "calibration.csv").exists())

    def test_invalid_strategy_task_and_fraction_fail_fast(self):
        cases = (
            ("wifi_split_strategy", "typo", "Unsupported wifi_split_strategy"),
            ("training_task", "causal_lm", "requires training_task"),
            ("train_fraction_per_class", 1.0, "strictly between"),
            ("train_fraction_per_class", 0.0, "strictly between"),
        )
        for key, value, message in cases:
            with self.subTest(key=key, value=value):
                config = dict(self.config)
                config[key] = value
                with self.assertRaisesRegex(ValueError, message):
                    WiFiProcessor(config).create_sessions()

    def test_malformed_row_is_rejected_with_line_number(self):
        with self.raw_path.open("a", encoding="utf-8", newline="") as handle:
            handle.write("too,few,fields\n")
        with self.assertRaisesRegex(ValueError, "line 30"):
            WiFiProcessor(self.config).create_sessions()

    def test_tokenized_cache_requires_marker_and_all_declared_files(self):
        processor = WiFiProcessor(self.config)
        root = Path(processor.tokenized_path)
        train = root / "train"
        train.mkdir(parents=True)
        for relative, content in {
            "dataset_dict.json": "{}",
            "train/dataset_info.json": "{}",
            "train/state.json": "{}",
            "train/data-00000-of-00001.arrow": "arrow",
        }.items():
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        marker = {
            "fingerprint": processor._tokenized_fingerprint(),
            "files": processor._directory_file_sizes(str(root)),
        }
        processor._write_json_atomic(
            str(root / processor.TOKENIZED_SUCCESS_FILENAME), marker
        )
        self.assertTrue(processor._is_tokenized_cache_valid())
        (train / "state.json").unlink()
        self.assertFalse(processor._is_tokenized_cache_valid())


if __name__ == "__main__":
    unittest.main()
