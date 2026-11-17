"""Experiment provenance and safe result-directory preparation."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

TRACKED_PACKAGES = (
    "accelerate",
    "bitsandbytes",
    "datasets",
    "nvidia-ml-py",
    "numpy",
    "pandas",
    "peft",
    "psutil",
    "PyYAML",
    "scikit-learn",
    "torch",
    "transformers",
)

_HASH_CHUNK_BYTES = 8 * 1024 * 1024


def _config_hash(config: Mapping[str, Any]) -> str:
    serialized = json.dumps(
        dict(config),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def _git_metadata(project_root: Path) -> dict[str, Any]:
    def run(*args: str) -> str | None:
        try:
            completed = subprocess.run(
                ["git", *args],
                cwd=project_root,
                check=True,
                capture_output=True,
                text=True,
            )
        except (FileNotFoundError, subprocess.CalledProcessError):
            return None
        return completed.stdout.strip()

    status = run("status", "--porcelain")
    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("branch", "--show-current"),
        "dirty": bool(status) if status is not None else None,
        "status": status.splitlines() if status else [],
    }


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for package in TRACKED_PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _raw_dataset_metadata(config: Mapping[str, Any]) -> dict[str, Any]:
    raw_name = config.get("raw_csv_file")
    if not raw_name:
        return {"path": None, "exists": False}
    raw_path = Path(str(raw_name))
    if not raw_path.is_absolute():
        raw_path = (
            Path(str(config["data_base_path"]))
            / str(config["dataset_name"])
            / "raw"
            / raw_path
        )
    raw_path = raw_path.resolve()
    metadata: dict[str, Any] = {
        "path": str(raw_path),
        "exists": raw_path.is_file(),
        "expected_sha256": config.get("raw_csv_sha256"),
    }
    if raw_path.is_file():
        stat = raw_path.stat()
        metadata.update({"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns})
        expected = metadata["expected_sha256"]
        if expected:
            actual = _sha256_file(raw_path)
            metadata["sha256"] = actual
            if actual.lower() != str(expected).strip().lower():
                raise ValueError(
                    "Raw dataset SHA-256 mismatch while preparing the run: "
                    f"expected {expected}, found {actual} at {raw_path}."
                )
    return metadata


def build_run_manifest(
    config: Mapping[str, Any], project_root: Path
) -> dict[str, Any]:
    return {
        "manifest_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "configuration_sha256": _config_hash(config),
        "python": {
            "version": sys.version,
            "executable": sys.executable,
            "implementation": platform.python_implementation(),
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "git": _git_metadata(project_root),
        "packages": _package_versions(),
        "model": {
            "name": config.get("model_name"),
            "revision": config.get("hf_revision"),
            "offline": bool(config.get("hf_offline", False)),
        },
        "dataset": _raw_dataset_metadata(config),
    }


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def prepare_run_directory(
    config: Mapping[str, Any],
    *,
    project_root: Path,
    training_requested: bool,
) -> Path:
    """Guard a run directory and persist resolved configuration/provenance.

    Training never overwrites a directory that already contains checkpoints.
    Evaluation-only runs are allowed to reuse an existing directory.
    """

    results_dir = (
        Path(str(config["results_path"])) / str(config["simulation_name"])
    ).resolve()
    existing_checkpoints = sorted(results_dir.glob("round_*/global_model"))
    if training_requested and existing_checkpoints:
        raise FileExistsError(
            f"Refusing to overwrite existing run at {results_dir}. Change "
            "simulation_name or move the existing result directory first."
        )

    results_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = results_dir / "run_manifest.json"
    resolved_path = results_dir / "resolved_config.yaml"
    current_hash = _config_hash(config)

    if manifest_path.exists():
        try:
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Invalid existing run manifest: {manifest_path}") from exc
        previous_hash = previous.get("configuration_sha256")
        if training_requested and previous_hash != current_hash:
            raise RuntimeError(
                "The resolved configuration does not match the existing run "
                f"manifest in {results_dir}."
            )
        if not training_requested:
            # Evaluation overrides must not rewrite the provenance of the model
            # that produced these checkpoints.
            return results_dir

    manifest = build_run_manifest(config, project_root)
    _write_text_atomic(
        manifest_path,
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    _write_text_atomic(
        resolved_path,
        yaml.safe_dump(dict(config), sort_keys=True, allow_unicode=True),
    )
    return results_dir


__all__ = ["build_run_manifest", "prepare_run_directory"]
