import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from src.utils.provenance import prepare_run_directory


class ProvenanceTests(unittest.TestCase):
    def test_manifest_is_written_and_existing_checkpoint_is_protected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            raw = root / "data" / "wifi" / "raw" / "sample.csv"
            raw.parent.mkdir(parents=True)
            raw.write_text("Label\nBenign\n", encoding="utf-8")
            raw_sha256 = hashlib.sha256(raw.read_bytes()).hexdigest()
            config = {
                "results_path": str(root / "results"),
                "simulation_name": "test-run",
                "data_base_path": str(root / "data"),
                "dataset_name": "wifi",
                "raw_csv_file": "sample.csv",
                "raw_csv_sha256": raw_sha256,
                "model_name": "local-model",
                "hf_revision": "abc123",
                "hf_offline": True,
            }

            results_dir = prepare_run_directory(
                config,
                project_root=Path.cwd(),
                training_requested=True,
            )
            manifest = json.loads(
                (results_dir / "run_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["dataset"]["size_bytes"], raw.stat().st_size)
            self.assertEqual(manifest["dataset"]["sha256"], raw_sha256)
            self.assertEqual(manifest["model"]["revision"], "abc123")
            self.assertTrue((results_dir / "resolved_config.yaml").exists())

            checkpoint = results_dir / "round_0" / "global_model"
            checkpoint.mkdir(parents=True)
            with self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
                prepare_run_directory(
                    config,
                    project_root=Path.cwd(),
                    training_requested=True,
                )

    def test_evaluation_does_not_replace_training_manifest(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config = {
                "results_path": temp_dir,
                "simulation_name": "test-run",
                "data_base_path": temp_dir,
                "dataset_name": "wifi",
                "model_name": "model",
                "hf_offline": True,
            }
            results_dir = prepare_run_directory(
                config, project_root=Path.cwd(), training_requested=True
            )
            before = (results_dir / "run_manifest.json").read_text(encoding="utf-8")
            evaluation_config = dict(config, fpr_target=0.001)
            prepare_run_directory(
                evaluation_config,
                project_root=Path.cwd(),
                training_requested=False,
            )
            after = (results_dir / "run_manifest.json").read_text(encoding="utf-8")
            self.assertEqual(after, before)

    def test_dataset_checksum_mismatch_stops_run_preparation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            raw = root / "data" / "wifi" / "raw" / "sample.csv"
            raw.parent.mkdir(parents=True)
            raw.write_text("Label\nBenign\n", encoding="utf-8")
            config = {
                "results_path": str(root / "results"),
                "simulation_name": "bad-dataset",
                "data_base_path": str(root / "data"),
                "dataset_name": "wifi",
                "raw_csv_file": "sample.csv",
                "raw_csv_sha256": "0" * 64,
                "model_name": "local-model",
                "hf_offline": True,
            }

            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                prepare_run_directory(
                    config,
                    project_root=Path.cwd(),
                    training_requested=True,
                )


if __name__ == "__main__":
    unittest.main()
