"""Prepare the dataset and model revision used by the 12-round reference runs."""

import argparse
from hashlib import file_digest
from pathlib import Path

import yaml
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError

from src.data_processing.wifi_processor import WiFiProcessor


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "configs/config_wifi_qlora_12r.yaml"
MANIFEST = ROOT / "configs/wifi_tuesday_reference.sha256"
MODEL_FILES = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "merges.txt",
    "vocab.json",
)


def check_file(data_dir, checksum, relative_path):
    path = data_dir / relative_path
    with path.open("rb") as stream:
        actual = file_digest(stream, "sha256").hexdigest()
    if actual != checksum:
        raise ValueError(f"SHA-256 diferente da baseline para {path} ({actual}).")
    print(f"SHA-256 validado para {path}")


def prepare(data_dir: Path) -> None:
    config = yaml.safe_load(PROFILE.read_text(encoding="utf-8"))
    config["data_base_path"] = str(data_dir)
    config["processed_required_files"] = ["train.csv", "test.csv", "calibration.csv"]
    checksums = [line.split(maxsplit=1) for line in MANIFEST.read_text().splitlines()]
    raw, *processed = checksums
    check_file(data_dir, *raw)

    for filename in MODEL_FILES:
        options = {"revision": config["hf_revision"], "filename": filename}
        try:
            hf_hub_download(config["model_name"], local_files_only=True, **options)
        except LocalEntryNotFoundError:
            hf_hub_download(config["model_name"], **options)

    existing_splits = all((data_dir / path).is_file() for _, path in processed)
    if existing_splits:
        for entry in processed:
            check_file(data_dir, *entry)
    else:
        config["force_reprocess_data"] = True
    WiFiProcessor(config).run()
    if not existing_splits:
        for entry in processed:
            check_file(data_dir, *entry)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    prepare(args.data_dir.resolve())
