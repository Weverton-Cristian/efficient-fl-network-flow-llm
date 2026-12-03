"""Central validation for experiment configuration.

The project intentionally uses a flat YAML configuration.  Validating it in one
place prevents misspelled values from silently changing the scientific method.
This module has no ML dependencies so it can be used before importing torch,
transformers, pandas, or datasets.
"""

from __future__ import annotations

import os
import re
import warnings
from collections.abc import Mapping
from typing import Any


class ConfigValidationError(ValueError):
    """Raised when an experiment configuration is internally inconsistent."""


def _require(config: Mapping[str, Any], key: str) -> Any:
    if key not in config:
        raise ConfigValidationError(f"Missing required configuration key: {key}")
    return config[key]


def _positive_int(config: Mapping[str, Any], key: str, *, allow_minus_one: bool = False) -> int:
    value = _require(config, key)
    if isinstance(value, bool):
        raise ConfigValidationError(f"{key} must be an integer, got {value!r}")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ConfigValidationError(f"{key} must be an integer, got {value!r}") from exc
    if allow_minus_one and parsed == -1:
        return parsed
    if parsed <= 0:
        expected = "-1 or a positive integer" if allow_minus_one else "a positive integer"
        raise ConfigValidationError(f"{key} must be {expected}, got {parsed}")
    return parsed


def _positive_float(config: Mapping[str, Any], key: str) -> float:
    value = _require(config, key)
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigValidationError(f"{key} must be a number, got {value!r}") from exc
    if parsed <= 0:
        raise ConfigValidationError(f"{key} must be positive, got {parsed}")
    return parsed


def _nonnegative_int(config: Mapping[str, Any], key: str, *, default: int = 0) -> int:
    value = config.get(key, default)
    if isinstance(value, bool):
        raise ConfigValidationError(f"{key} must be an integer, got {value!r}")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ConfigValidationError(f"{key} must be an integer, got {value!r}") from exc
    if parsed < 0:
        raise ConfigValidationError(f"{key} must be non-negative, got {parsed}")
    return parsed


def _validate_run_name(value: Any, *, key: str) -> str:
    name = str(value).strip()
    if not name or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ConfigValidationError(
            f"{key} must start with a letter or number and contain only "
            "letters, numbers, '.', '_' or '-'"
        )
    return name


def _enum(
    config: Mapping[str, Any],
    key: str,
    allowed: set[str],
    *,
    default: str | None = None,
) -> str:
    value = config.get(key, default)
    if value is None:
        raise ConfigValidationError(f"Missing required configuration key: {key}")
    normalized = str(value).strip().lower()
    if normalized not in allowed:
        choices = ", ".join(sorted(allowed))
        raise ConfigValidationError(f"{key} must be one of [{choices}], got {value!r}")
    return normalized


def _fraction(config: Mapping[str, Any], key: str, *, include_zero: bool = False) -> float:
    value = _require(config, key)
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigValidationError(f"{key} must be a number, got {value!r}") from exc
    lower_ok = parsed >= 0 if include_zero else parsed > 0
    if not lower_ok or parsed > 1:
        interval = "[0, 1]" if include_zero else "(0, 1]"
        raise ConfigValidationError(f"{key} must be in {interval}, got {parsed}")
    return parsed


def validate_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and return a shallow copy of ``config``.

    Warnings describe valid but potentially surprising experiment choices.  All
    values that would silently select another code path are rejected.
    """

    if not isinstance(config, Mapping):
        raise ConfigValidationError("The YAML root must be a mapping/object")
    validated = dict(config)

    if _enum(validated, "dataset_name", {"wifi"}) != "wifi":  # defensive
        raise ConfigValidationError("Only dataset_name='wifi' is supported")

    for key in ("simulation_name", "data_base_path", "results_path", "model_name"):
        value = _require(validated, key)
        if not isinstance(value, str) or not value.strip():
            raise ConfigValidationError(f"{key} must be a non-empty string")

    raw_csv_sha256 = validated.get("raw_csv_sha256")
    if raw_csv_sha256 is not None and not re.fullmatch(
        r"[0-9a-fA-F]{64}", str(raw_csv_sha256).strip()
    ):
        raise ConfigValidationError(
            "raw_csv_sha256 must contain exactly 64 hexadecimal characters"
        )

    simulation_name = str(validated["simulation_name"])
    if os.path.isabs(simulation_name) or simulation_name in {".", ".."}:
        raise ConfigValidationError("simulation_name must be a relative directory name")
    if any(separator in simulation_name for separator in (os.sep, os.altsep) if separator):
        raise ConfigValidationError("simulation_name cannot contain path separators")

    training_task = _enum(
        validated,
        "training_task",
        {"sequence_classification", "causal_lm"},
        default="causal_lm",
    )
    split_strategy = _enum(
        validated,
        "wifi_split_strategy",
        {"balanced_binary", "benign_only_anomaly_detection"},
        default="benign_only_anomaly_detection",
    )
    if split_strategy == "balanced_binary" and training_task != "sequence_classification":
        raise ConfigValidationError(
            "wifi_split_strategy='balanced_binary' requires "
            "training_task='sequence_classification'"
        )
    if split_strategy == "benign_only_anomaly_detection" and training_task != "causal_lm":
        raise ConfigValidationError(
            "wifi_split_strategy='benign_only_anomaly_detection' requires "
            "training_task='causal_lm'"
        )

    _fraction(validated, "train_fraction_per_class")
    _positive_int(validated, "num_rounds")
    num_clients = _positive_int(validated, "num_clients")
    client_fraction = _fraction(validated, "client_frac")
    selected_per_round = max(1, min(num_clients, int(num_clients * client_fraction)))

    selection_strategy = _enum(
        validated,
        "client_selection_strategy",
        {"uniform", "data_size_proportional", "round_robin"},
        default="uniform",
    )
    _enum(
        validated,
        "data_distribution_strategy",
        {"iid", "quantity_skew_dirichlet", "hetero_device", "by_src_ip"},
        default="iid",
    )

    rounds = int(validated["num_rounds"])
    if selection_strategy == "round_robin" and rounds * selected_per_round < num_clients:
        raise ConfigValidationError(
            "round_robin cannot cover every client: increase num_rounds or client_frac"
        )
    if selection_strategy != "round_robin" and rounds * selected_per_round < num_clients:
        warnings.warn(
            "The configured number of selections is smaller than num_clients; some "
            "clients cannot participate in this run.",
            UserWarning,
            stacklevel=2,
        )

    _positive_int(validated, "batch_size")
    max_steps = _positive_int(validated, "max_steps", allow_minus_one=True)
    epochs = _positive_float(validated, "num_train_epochs")
    if max_steps > 0:
        warnings.warn(
            f"max_steps={max_steps} overrides num_train_epochs={epochs}; dataset "
            "coverage depends on batch size and client participation.",
            UserWarning,
            stacklevel=2,
        )
        logging_steps = _positive_int(validated, "logging_steps")
        if logging_steps > max_steps:
            warnings.warn(
                "logging_steps is larger than max_steps; no regular intermediate "
                "training log will be emitted.",
                UserWarning,
                stacklevel=2,
            )

    _positive_float(validated, "initial_lr")
    scheduler = _enum(validated, "lr_scheduler_type", {"constant", "cosine"})
    if scheduler == "cosine":
        minimum = float(_require(validated, "min_lr"))
        if minimum < 0 or minimum > float(validated["initial_lr"]):
            raise ConfigValidationError("min_lr must be between 0 and initial_lr")

    if not isinstance(_require(validated, "lora"), bool):
        raise ConfigValidationError("lora must be a boolean")
    client_qlora = validated.get("client_qlora", False)
    if not isinstance(client_qlora, bool):
        raise ConfigValidationError("client_qlora must be a boolean")
    if client_qlora and (not validated["lora"] or training_task != "sequence_classification"):
        raise ConfigValidationError(
            "client_qlora requires lora=true and training_task=sequence_classification."
        )
    gradient_checkpointing = validated.get("gradient_checkpointing", False)
    if not isinstance(gradient_checkpointing, bool):
        raise ConfigValidationError("gradient_checkpointing must be a boolean")
    if validated["lora"]:
        _positive_int(validated, "lora_rank")
        _positive_float(validated, "lora_alpha_multiplier")
        dropout = float(_require(validated, "lora_dropout"))
        if dropout < 0 or dropout >= 1:
            raise ConfigValidationError("lora_dropout must be in [0, 1)")
        target_modules = validated.get("lora_target_modules")
        if target_modules is not None:
            if isinstance(target_modules, str):
                parsed_targets = [m.strip() for m in target_modules.split(",") if m.strip()]
                if not parsed_targets:
                    raise ConfigValidationError(
                        "lora_target_modules must be a non-empty list of module names or comma-separated string"
                    )
            elif isinstance(target_modules, list):
                if not target_modules or any(
                    not isinstance(m, str) or not m.strip() for m in target_modules
                ):
                    raise ConfigValidationError(
                        "lora_target_modules must be a non-empty list of module names or comma-separated string"
                    )
            else:
                raise ConfigValidationError(
                    "lora_target_modules must be a non-empty list of module names or comma-separated string"
                )

    if bool(validated.get("use_parallel_training", False)):
        _positive_int(validated, "max_parallel_gpus")

    threshold_alias = validated.get("threshold_strategy")
    if "threshold_selection" not in validated and threshold_alias is not None:
        validated["threshold_selection"] = threshold_alias
    elif threshold_alias is not None and str(threshold_alias).strip().lower() != str(
        validated.get("threshold_selection")
    ).strip().lower():
        raise ConfigValidationError(
            "threshold_selection and deprecated threshold_strategy disagree"
        )

    threshold_mode = _enum(
        validated,
        "threshold_selection",
        {"fpr_target", "f1_max"},
        default="f1_max",
    )
    if "calibration_source" in validated or threshold_mode == "fpr_target":
        _enum(
            validated,
            "calibration_source",
            {"train_benign", "calibration_benign", "test_benign"},
            default="train_benign",
        )
    if threshold_mode == "fpr_target":
        target = _fraction(validated, "fpr_target", include_zero=True)
        _positive_int(validated, "calibration_num_samples")
        if target > 0.05:
            warnings.warn(
                f"fpr_target={target:.2%} is high for many operational IDS uses; "
                "report stricter thresholds as sensitivity analyses.",
                UserWarning,
                stacklevel=2,
            )

    _positive_int(validated, "eval_batch_size")
    threshold_steps = _positive_int(validated, "f1_threshold_steps")
    if threshold_steps < 2:
        raise ConfigValidationError("f1_threshold_steps must be at least 2")
    top_k = _require(validated, "top_k_values")
    if not isinstance(top_k, list) or not top_k or any(
        isinstance(value, bool) or int(value) <= 0 for value in top_k
    ):
        raise ConfigValidationError("top_k_values must be a non-empty list of positive integers")

    if training_task == "sequence_classification":
        num_labels = _positive_int(validated, "num_labels")
        anomaly_label = _nonnegative_int(validated, "anomaly_label_id", default=1)
        if anomaly_label >= num_labels:
            raise ConfigValidationError(
                "anomaly_label_id must be smaller than num_labels"
            )

    if "eval_use_autocast" in validated and not isinstance(
        validated["eval_use_autocast"], bool
    ):
        raise ConfigValidationError("eval_use_autocast must be a boolean")
    if "eval_torch_dtype" in validated:
        _enum(
            validated,
            "eval_torch_dtype",
            {
                "auto", "float16", "fp16", "half", "bfloat16", "bf16",
                "float32", "fp32", "float",
            },
        )

    temporal_mode = _enum(
        validated,
        "temporal_eval_mode",
        {"flow", "window"},
        default="flow",
    )
    _enum(
        validated,
        "temporal_window_agg",
        {"mean", "max", "min", "p90", "p10", "p25"},
        default="mean",
    )
    if temporal_mode == "window":
        window_seconds = validated.get("temporal_window_seconds", 30)
        if isinstance(window_seconds, bool):
            raise ConfigValidationError(
                "temporal_window_seconds must be a positive integer"
            )
        try:
            parsed_window_seconds = int(window_seconds)
        except (TypeError, ValueError) as exc:
            raise ConfigValidationError(
                "temporal_window_seconds must be a positive integer"
            ) from exc
        if parsed_window_seconds <= 0:
            raise ConfigValidationError(
                "temporal_window_seconds must be a positive integer"
            )

    benchmark_enabled = validated.get("benchmark_inference", False)
    if not isinstance(benchmark_enabled, bool):
        raise ConfigValidationError("benchmark_inference must be a boolean")
    if benchmark_enabled:
        benchmark_config = dict(validated)
        benchmark_config.setdefault("benchmark_num_samples", 200)
        sample_count = _positive_int(benchmark_config, "benchmark_num_samples")
        warmup = _nonnegative_int(validated, "benchmark_warmup", default=10)
        if warmup >= sample_count:
            raise ConfigValidationError(
                "benchmark_warmup must be smaller than benchmark_num_samples"
            )
        rounds_to_benchmark = validated.get("benchmark_rounds")
        if not isinstance(rounds_to_benchmark, list) or not rounds_to_benchmark:
            raise ConfigValidationError(
                "benchmark_inference=true requires a non-empty benchmark_rounds list"
            )
        try:
            invalid_round = any(
                isinstance(value, bool) or int(value) < 0
                for value in rounds_to_benchmark
            )
        except (TypeError, ValueError) as exc:
            raise ConfigValidationError(
                "benchmark_rounds must contain non-negative integers"
            ) from exc
        if invalid_round:
            raise ConfigValidationError(
                "benchmark_rounds must contain non-negative integers"
            )
        batch_sizes = validated.get("benchmark_batch_sizes")
        if batch_sizes is not None:
            if not isinstance(batch_sizes, list) or not batch_sizes:
                raise ConfigValidationError(
                    "benchmark_batch_sizes must be a non-empty list of positive integers"
                )
            try:
                invalid_batch_size = any(
                    isinstance(value, bool) or int(value) <= 0 for value in batch_sizes
                )
            except (TypeError, ValueError) as exc:
                raise ConfigValidationError(
                    "benchmark_batch_sizes must contain positive integers"
                ) from exc
            if invalid_batch_size:
                raise ConfigValidationError(
                    "benchmark_batch_sizes must contain positive integers"
                )

    if validated.get("evaluation_run_name") is not None:
        _validate_run_name(
            validated["evaluation_run_name"], key="evaluation_run_name"
        )

    evaluation_runs = validated.get("evaluation_runs", [])
    if not isinstance(evaluation_runs, list):
        raise ConfigValidationError("evaluation_runs must be a list")
    seen_run_names: set[str] = set()
    for index, run in enumerate(evaluation_runs, start=1):
        if not isinstance(run, Mapping):
            raise ConfigValidationError(
                f"evaluation_runs[{index}] must be a mapping"
            )
        name = _validate_run_name(
            run.get("name", f"eval_{index}"),
            key=f"evaluation_runs[{index}].name",
        )
        if name in seen_run_names:
            raise ConfigValidationError(f"Duplicate evaluation run name: {name!r}")
        seen_run_names.add(name)
        if not isinstance(run.get("overrides", {}), Mapping):
            raise ConfigValidationError(
                f"evaluation_runs[{index}].overrides must be a mapping"
            )

    if split_strategy == "balanced_binary" and validated.get("test_balance"):
        warnings.warn(
            "test_balance has no additional effect with balanced_binary.",
            UserWarning,
            stacklevel=2,
        )

    return validated


__all__ = ["ConfigValidationError", "validate_config"]
