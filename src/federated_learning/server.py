import concurrent.futures
import hashlib
import json
import math
import os
import random
import tempfile
import time
import traceback
from collections.abc import Mapping
from statistics import median

import numpy as np
import torch
from datasets import load_from_disk

from src.models.model_loader import initialize_global_model
from src.monitoring import (
    ClientTrainingResult,
    ResourceMonitor,
    TelemetryMetricsWriter,
    partition_client_results,
)
from src.monitoring.metrics_writer import write_csv_atomic

from .client import ClientTrainer, derive_client_seed


def format_time(seconds):
    """Formata segundos em formato legível (HH:MM:SS)."""
    if seconds < 0:
        return "--:--:--"
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    if hours > 0:
        return f"{hours:02d}h {minutes:02d}m {secs:02d}s"
    elif minutes > 0:
        return f"{minutes:02d}m {secs:02d}s"
    else:
        return f"{secs:02d}s"


def train_client_process(args):
    """
    Função wrapper para treinar um cliente em um processo separado.
    Isso é necessário para o paralelismo com ProcessPoolExecutor.
    """
    client_id, config, round_num, learning_rate, gpu_id = args

    print(f"Iniciando treinamento para o cliente {client_id} na GPU {gpu_id}")
    return execute_client_training(
        client_id,
        config,
        round_num,
        learning_rate,
        gpu_id=gpu_id,
    )


def execute_client_training(
    client_id,
    config,
    round_num,
    learning_rate,
    *,
    gpu_id=None,
):
    """Run one client attempt and always return a serializable result.

    Resource sampling lives inside the worker process so it observes the local
    model load and training allocations.  File persistence remains exclusively
    in the server process.
    """

    monitor = None
    monitor_started = False
    client_trainer = None
    weights = None
    status = "failed"
    error = None
    resource_metrics = {}

    try:
        derived_seed = derive_client_seed(config, round_num, client_id)
        if torch.cuda.is_available() and gpu_id is not None:
            torch.cuda.set_device(gpu_id)
        random.seed(derived_seed)
        np.random.seed(derived_seed)
        torch.manual_seed(derived_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(derived_seed)

        monitor = ResourceMonitor(config, gpu_id=gpu_id)
        monitor.start()
        monitor_started = True
        client_config = dict(config)
        client_config["telemetry_enabled"] = monitor.enabled
        client_config["telemetry_synchronize_cuda"] = monitor.synchronize_cuda
        client_trainer = ClientTrainer(client_id, client_config, gpu_id or 0)
        client_trainer.resource_monitor = monitor
        weights = client_trainer.train(round_num, learning_rate)
        if weights:
            status = "success"
        else:
            status = "skipped"
            weights = None
    except Exception as exc:
        error = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        weights = None
    finally:
        if monitor_started and monitor is not None:
            try:
                resource_metrics = monitor.stop()
            except Exception as exc:
                resource_metrics = monitor.metrics or {}
                if error is None:
                    error = {
                        "type": type(exc).__name__,
                        "message": str(exc),
                        "traceback": traceback.format_exc(),
                    }
                    status = "failed"
                    weights = None

    # Raw samples are intentionally not transferred through multiprocessing in
    # this first version; only their aggregate count is persisted.
    if not isinstance(resource_metrics, dict):
        resource_metrics = {}
    resource_metrics.pop("raw_samples", None)
    raw_training_metrics = (
        getattr(client_trainer, "last_training_metrics", {})
        if client_trainer is not None
        else {}
    )
    training_metrics = (
        dict(raw_training_metrics) if isinstance(raw_training_metrics, Mapping) else {}
    )
    training_metrics.update(resource_metrics)

    return ClientTrainingResult(
        round_num=int(round_num),
        client_id=int(client_id),
        gpu_id=gpu_id,
        status=status,
        weights=weights,
        metrics=training_metrics,
        error=error,
    )


class FederatedServer:
    """
    Orchestrates the federated learning process, including client selection,
    training, and model aggregation.
    """

    def __init__(self, config):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.global_model, self.tokenizer = initialize_global_model(config)
        self.global_model.to(self.device)

        # Mantém metadados sobre o tamanho de cada shard de cliente para
        # permitir seleção adaptativa e agregação ponderada.
        self.client_sample_counts = {}

        # Métricas de custo de comunicação por rodada (tamanho dos updates)
        self.communication_metrics = []
        self.selected_clients_seen = set()
        self.selection_eligible_clients = 0

        # Optional training telemetry. Disabled by default for backward compatibility.
        # Reuse the monitor's strict boolean parser so CLI/string values have
        # the same meaning in the parent process and in every client worker.
        self.telemetry_enabled = ResourceMonitor(config).enabled
        self.client_resource_metrics = []
        self.round_resource_metrics = []
        self.telemetry_writer = TelemetryMetricsWriter(
            os.path.join(config["results_path"], config["simulation_name"])
        )

    def _record_client_result(self, result, *, batch_index):
        if not self.telemetry_enabled:
            return
        row = result.metric_row()
        row["batch_index"] = int(batch_index)
        row["update_bytes"] = self._weights_size_bytes(result.weights)
        row["update_params"] = self._weights_num_params(result.weights)
        self.client_resource_metrics.append(row)
        self._persist_telemetry()

    def _record_round_resources(
        self,
        *,
        round_num,
        mode,
        learning_rate,
        selected_client_ids,
        client_results,
        client_phase_seconds,
        aggregation_seconds,
        checkpoint_seconds,
        round_duration_seconds,
        status="completed",
        failure_phase=None,
        error_type=None,
        error_message=None,
    ):
        if not self.telemetry_enabled:
            return
        if status not in {"completed", "aborted", "failed"}:
            raise ValueError(f"Invalid round telemetry status: {status!r}")
        successful_ids = [
            result.client_id for result in client_results if result.status == "success"
        ]
        failed_ids = [
            result.client_id for result in client_results if result.status == "failed"
        ]
        skipped_ids = [
            result.client_id for result in client_results if result.status == "skipped"
        ]
        self.round_resource_metrics.append(
            {
                "round": int(round_num),
                "mode": mode,
                "status": status,
                "failure_phase": failure_phase,
                "error_type": error_type,
                "error_message": error_message,
                "learning_rate": float(learning_rate),
                "selected_clients": len(selected_client_ids),
                "successful_clients": len(successful_ids),
                "failed_clients": len(failed_ids),
                "skipped_clients": len(skipped_ids),
                "selected_client_ids": selected_client_ids,
                "successful_client_ids": successful_ids,
                "failed_client_ids": failed_ids,
                "skipped_client_ids": skipped_ids,
                "client_phase_seconds": float(client_phase_seconds),
                "aggregation_seconds": float(aggregation_seconds),
                "checkpoint_seconds": float(checkpoint_seconds),
                "round_duration_seconds": float(round_duration_seconds),
            }
        )
        self._persist_telemetry()

    def _persist_telemetry(self):
        if not self.telemetry_enabled:
            return
        self.telemetry_writer.write_clients(self.client_resource_metrics)
        self.telemetry_writer.write_rounds(self.round_resource_metrics)

        energy_values = [
            row.get("gpu_energy_joules")
            for row in self.client_resource_metrics
            if isinstance(row.get("gpu_energy_joules"), (int, float))
        ]
        train_energy_values = [
            row.get("train_gpu_energy_joules")
            for row in self.client_resource_metrics
            if isinstance(row.get("train_gpu_energy_joules"), (int, float))
        ]
        peak_vram_values = [
            row.get("cuda_memory_reserved_peak_bytes")
            for row in self.client_resource_metrics
            if isinstance(row.get("cuda_memory_reserved_peak_bytes"), (int, float))
        ]
        delta_vram_values = [
            row.get("gpu_memory_used_delta_peak_bytes")
            for row in self.client_resource_metrics
            if isinstance(row.get("gpu_memory_used_delta_peak_bytes"), (int, float))
        ]
        self.telemetry_writer.write_summary(
            {
                "telemetry_enabled": True,
                "client_attempts": len(self.client_resource_metrics),
                "successful_clients": sum(
                    row.get("status") == "success"
                    for row in self.client_resource_metrics
                ),
                "failed_clients": sum(
                    row.get("status") == "failed"
                    for row in self.client_resource_metrics
                ),
                "skipped_clients": sum(
                    row.get("status") == "skipped"
                    for row in self.client_resource_metrics
                ),
                "recorded_rounds": len(self.round_resource_metrics),
                "completed_rounds": sum(
                    row.get("status") == "completed"
                    for row in self.round_resource_metrics
                ),
                "aborted_rounds": sum(
                    row.get("status") == "aborted"
                    for row in self.round_resource_metrics
                ),
                "failed_rounds": sum(
                    row.get("status") == "failed"
                    for row in self.round_resource_metrics
                ),
                "client_gpu_energy_joules_sum": sum(energy_values)
                if energy_values
                else None,
                "client_train_gpu_energy_joules_sum": sum(train_energy_values)
                if train_energy_values
                else None,
                "client_cuda_reserved_peak_bytes_max": max(peak_vram_values)
                if peak_vram_values
                else None,
                "client_gpu_memory_delta_peak_bytes_max": max(delta_vram_values)
                if delta_vram_values
                else None,
            }
        )

    def _weights_size_bytes(self, weights_dict):
        """Return raw tensor payload bytes for a state_dict-like object."""
        total = 0
        if not weights_dict:
            return 0
        for v in weights_dict.values():
            if isinstance(v, torch.Tensor):
                total += int(v.numel()) * int(v.element_size())
        return int(total)

    def _weights_num_params(self, weights_dict):
        total = 0
        if not weights_dict:
            return 0
        for v in weights_dict.values():
            if isinstance(v, torch.Tensor):
                total += int(v.numel())
        return int(total)

    def _record_round_communication(
        self,
        round_num,
        selected_client_ids,
        successful_client_ids,
        client_updates,
    ):
        if len(successful_client_ids) != len(client_updates):
            raise ValueError(
                "successful_client_ids and client_updates must have the same length"
            )
        sizes = [self._weights_size_bytes(u) for u in client_updates]
        params = [self._weights_num_params(u) for u in client_updates]
        total_bytes = int(sum(sizes))
        total_params = int(sum(params))

        if sizes:
            median_bytes = float(median(sizes))
            mean_bytes = float(total_bytes / len(sizes))
        else:
            median_bytes = float("nan")
            mean_bytes = float("nan")

        seen = getattr(self, "selected_clients_seen", set())
        eligible_count = int(getattr(self, "selection_eligible_clients", 0))
        selection_coverage = (
            float(len(seen) / eligible_count) if eligible_count > 0 else None
        )

        self.communication_metrics.append(
            {
                "round": int(round_num),
                "num_selected_clients": int(len(selected_client_ids)),
                "num_successful_clients": int(len(successful_client_ids)),
                "num_updates": int(len(client_updates)),
                "selected_client_ids": list(selected_client_ids),
                "successful_client_ids": list(successful_client_ids),
                "selection_unique_clients_cumulative": int(len(seen)),
                "selection_eligible_clients": eligible_count,
                "selection_coverage_fraction": selection_coverage,
                "lora": bool(self.config.get("lora", False)),
                "lora_rank": int(self.config.get("lora_rank", 0))
                if self.config.get("lora", False)
                else 0,
                "use_weighted_aggregation": bool(
                    self.config.get("use_weighted_aggregation", False)
                ),
                "client_selection_strategy": str(
                    self.config.get("client_selection_strategy", "uniform")
                ),
                "data_distribution_strategy": str(
                    self.config.get("data_distribution_strategy", "iid")
                ),
                "fedprox_mu": float(self.config.get("fedprox_mu", 0.0)),
                "aggregation_method": "FedAvg",
                "aggregation_weighting": "sample_count"
                if self.config.get("use_weighted_aggregation", False)
                else "uniform",
                "local_objective": "FedProx"
                if self.config.get("fedprox_mu", 0.0) > 0
                else "standard",
                "bytes_total": total_bytes,
                "bytes_mean_per_client": mean_bytes,
                "bytes_median_per_client": median_bytes,
                "params_total": total_params,
            }
        )

    def _save_communication_metrics(self):
        if not self.communication_metrics:
            return
        out_dir = os.path.join(
            self.config["results_path"], self.config["simulation_name"]
        )
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "communication_metrics.csv")
        fieldnames = list(self.communication_metrics[0].keys())
        write_csv_atomic(out_path, self.communication_metrics, fieldnames)
        print(f"Communication metrics saved to: {out_path}")

    def _client_split_fingerprint(self):
        """Fingerprint the inputs that determine persistent client shards."""

        fingerprint_keys = (
            "dataset_name",
            "data_base_path",
            "model_name",
            "hf_revision",
            "training_task",
            "max_length",
            "eval_max_length",
            "use_legacy_tokenization",
            "use_legacy_trainer",
            "num_clients",
            "random_seed",
            "data_distribution_strategy",
            "non_iid_alpha",
            "legacy_client_split",
            "legacy_seed",
            "legacy_client_eval_split",
        )
        tokenized_dataset_path = os.path.join(
            self.config["data_base_path"],
            self.config["dataset_name"],
            "processed",
            "tokenized",
        )
        dataset_metadata = hashlib.sha256()
        metadata_names = {"dataset_dict.json", "dataset_info.json", "state.json"}
        if os.path.isdir(tokenized_dataset_path):
            for root, directories, files in os.walk(tokenized_dataset_path):
                directories.sort()
                for filename in sorted(files):
                    if filename not in metadata_names:
                        continue
                    path = os.path.join(root, filename)
                    relative = os.path.relpath(path, tokenized_dataset_path)
                    dataset_metadata.update(relative.encode("utf-8"))
                    with open(path, "rb") as handle:
                        dataset_metadata.update(handle.read())

        payload = {
            "schema_version": 1,
            "config": {key: self.config.get(key) for key in fingerprint_keys},
            "tokenized_dataset_metadata_sha256": dataset_metadata.hexdigest(),
        }
        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def _write_client_split_metadata(metadata_path, payload):
        """Atomically persist shard metadata after every shard is complete."""

        os.makedirs(os.path.dirname(metadata_path), exist_ok=True)
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=os.path.dirname(metadata_path),
                prefix=".client_data_metadata.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temp_path = handle.name
                json.dump(payload, handle, sort_keys=True)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, metadata_path)
        finally:
            if temp_path and os.path.exists(temp_path):
                os.unlink(temp_path)

    def _reuse_valid_client_shards(
        self,
        client_data_base_path,
        metadata_path,
        expected_fingerprint,
    ):
        """Validate an existing shard set; return False when none exists."""

        if not os.path.isdir(client_data_base_path):
            return False

        existing = os.listdir(client_data_base_path)
        actual_shards = {
            name
            for name in existing
            if name.startswith("client_")
            and name[len("client_") :].isdigit()
            and os.path.isdir(os.path.join(client_data_base_path, name))
        }
        metadata_exists = os.path.isfile(metadata_path)
        if not actual_shards and not metadata_exists:
            return False

        expected_shards = {
            f"client_{client_id}" for client_id in range(self.config["num_clients"])
        }
        if actual_shards != expected_shards:
            missing = sorted(expected_shards - actual_shards)
            unexpected = sorted(actual_shards - expected_shards)
            raise RuntimeError(
                "Existing client shards are incomplete or incompatible. "
                f"Missing={missing}, unexpected={unexpected}. Use a new "
                "simulation_name or remove the stale shard directory explicitly."
            )
        if not metadata_exists:
            raise RuntimeError(
                "Existing client shards have no fingerprint metadata. Use a new "
                "simulation_name or remove the stale shard directory explicitly."
            )

        try:
            with open(metadata_path, encoding="utf-8") as handle:
                metadata = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"Client shard metadata is unreadable: {metadata_path}"
            ) from exc

        if not isinstance(metadata, dict) or metadata.get("schema_version") != 1:
            raise RuntimeError(
                "Client shard metadata uses an unsupported legacy schema. Use a new "
                "simulation_name or regenerate the shards explicitly."
            )
        if metadata.get("fingerprint") != expected_fingerprint:
            raise RuntimeError(
                "Existing client shards were created with a different dataset or "
                "split configuration. Refusing to mix experiment data."
            )
        if int(metadata.get("num_clients", -1)) != int(self.config["num_clients"]):
            raise RuntimeError("Client shard metadata has an incompatible num_clients")

        raw_counts = metadata.get("sample_counts")
        if not isinstance(raw_counts, dict):
            raise RuntimeError("Client shard metadata has no valid sample_counts map")
        try:
            counts = {int(key): int(value) for key, value in raw_counts.items()}
        except (TypeError, ValueError) as exc:
            raise RuntimeError("Client shard sample counts are invalid") from exc
        expected_ids = set(range(self.config["num_clients"]))
        if set(counts) != expected_ids or any(count < 0 for count in counts.values()):
            raise RuntimeError("Client shard sample counts are incomplete or invalid")

        for client_id, expected_count in counts.items():
            shard_path = os.path.join(
                client_data_base_path, f"client_{client_id}"
            )
            try:
                actual_count = len(load_from_disk(shard_path))
            except Exception as exc:
                raise RuntimeError(
                    f"Could not validate client shard {client_id}: {shard_path}"
                ) from exc
            if actual_count != expected_count:
                raise RuntimeError(
                    f"Client shard {client_id} has {actual_count} samples, but "
                    f"metadata declares {expected_count}."
                )

        self.client_sample_counts = counts
        print("Validated existing client data shards and configuration fingerprint.")
        return True

    def _split_data_for_clients(self):
        """
        Splits the main tokenized dataset into shards for each client.
        Supports IID and Non-IID strategies and records per-client sample counts.
        This is a one-time setup operation per simulation.
        """
        legacy_layout = bool(self.config.get("legacy_flresults_layout", False))
        if legacy_layout:
            # Legacy scripts store per-client shards directly under round_0/.
            client_data_base_path = os.path.join(
                self.config["results_path"], self.config["simulation_name"], "round_0"
            )
            metadata_path = os.path.join(
                client_data_base_path, "client_data_metadata.json"
            )
        else:
            client_data_base_path = os.path.join(
                self.config["results_path"],
                self.config["simulation_name"],
                "client_data",
            )
            metadata_path = os.path.join(
                client_data_base_path, "client_data_metadata.json"
            )

        expected_fingerprint = self._client_split_fingerprint()
        if self._reuse_valid_client_shards(
            client_data_base_path,
            metadata_path,
            expected_fingerprint,
        ):
            return

        os.makedirs(client_data_base_path, exist_ok=True)

        tokenized_dataset_path = os.path.join(
            self.config["data_base_path"],
            self.config["dataset_name"],
            "processed",
            "tokenized",
        )
        dataset = load_from_disk(tokenized_dataset_path)["train"]

        num_clients = self.config["num_clients"]
        indices = list(range(len(dataset)))
        base_seed = int(self.config.get("random_seed", 42))

        legacy_split = bool(self.config.get("legacy_client_split", False))
        legacy_seed = self.config.get("legacy_seed")
        if legacy_split:
            # Legacy split: round-robin in original order (no shuffle).
            pass
        else:
            # Default behavior: shuffle indices before round-robin.
            if legacy_seed is None:
                rng = random.Random(base_seed)
                rng.shuffle(indices)
            else:
                rng = random.Random(int(legacy_seed))
                rng.shuffle(indices)

        # Cria splits conforme a estratégia configurada
        strategy = self.config.get("data_distribution_strategy", "iid")
        client_splits = {i: [] for i in range(num_clients)}

        if legacy_split:
            eval_split = float(self.config.get("legacy_client_eval_split", 0.0))
            for i in range(num_clients):
                client_indices = indices[i::num_clients]
                eval_size = int(len(client_indices) * eval_split)
                client_splits[i] = client_indices[eval_size:]
        elif strategy == "iid":
            # Distribuição IID simples (round-robin após embaralhar)
            for i in range(num_clients):
                client_splits[i] = indices[i::num_clients]
        elif strategy == "quantity_skew_dirichlet":
            try:
                import numpy as np
            except ImportError:
                print("Warning: numpy not available, falling back to IID split.")
                for i in range(num_clients):
                    client_splits[i] = indices[i::num_clients]
            else:
                alpha = float(self.config.get("non_iid_alpha", 0.5))
                dirichlet = np.random.dirichlet([alpha] * num_clients)
                counts = (dirichlet * len(indices)).astype(int)
                # Ajusta para garantir que a soma dos counts seja exatamente o total
                diff = len(indices) - int(counts.sum())
                step = 1 if diff > 0 else -1
                for i in range(abs(diff)):
                    counts[i % num_clients] += step

                cursor = 0
                for client_id, count in enumerate(counts):
                    client_splits[client_id] = indices[cursor : cursor + int(count)]
                    cursor += int(count)
        elif strategy == "hetero_device":
            # Simula grupos de dispositivos com diferentes capacidades.
            # Pequeno (~20%), médio (~40%), grande (~40%) com pesos distintos.
            client_ids = list(range(num_clients))
            small_end = max(1, int(0.2 * num_clients))
            medium_end = max(small_end + 1, int(0.6 * num_clients))

            size_weights = {}
            for cid in client_ids[:small_end]:
                size_weights[cid] = 1.0  # dispositivos leves
            for cid in client_ids[small_end:medium_end]:
                size_weights[cid] = 3.0  # dispositivos intermediários
            for cid in client_ids[medium_end:]:
                size_weights[cid] = 6.0  # gateways/edge poderosos

            total_weight = sum(size_weights.values())
            clients = list(size_weights.keys())
            weights = [size_weights[cid] / total_weight for cid in clients]

            for idx in indices:
                chosen = random.choices(clients, weights=weights, k=1)[0]
                client_splits[chosen].append(idx)
        elif strategy == "by_src_ip":
            # Distribui por dispositivo (src_ip), criando um cenário Non-IID mais forte:
            # cada "dispositivo" (src_ip) fica inteiro em um único cliente.
            if "src_ip" not in dataset.column_names:
                print(
                    "Warning: 'src_ip' column not found in tokenized dataset. "
                    "Falling back to IID split."
                )
                for i in range(num_clients):
                    client_splits[i] = indices[i::num_clients]
            else:
                src_ips = dataset["src_ip"]
                ip_to_indices = {}
                for idx in indices:
                    ip = src_ips[idx]
                    ip_to_indices.setdefault(ip, []).append(idx)

                unique_ips = list(ip_to_indices.keys())
                rng = random.Random(base_seed)
                rng.shuffle(unique_ips)

                for i, ip in enumerate(unique_ips):
                    client_id = i % num_clients
                    client_splits[client_id].extend(ip_to_indices[ip])
        else:
            print(
                f"Warning: Unknown data_distribution_strategy='{strategy}', falling back to IID."
            )
            for i in range(num_clients):
                client_splits[i] = indices[i::num_clients]

        # Salva shards e registra contagem de amostras por cliente
        self.client_sample_counts = {}
        for client_id, client_indices in client_splits.items():
            client_dataset = dataset.select(client_indices)
            self.client_sample_counts[client_id] = len(client_dataset)
            client_dataset.save_to_disk(
                os.path.join(client_data_base_path, f"client_{client_id}")
            )

        self._write_client_split_metadata(
            metadata_path,
            {
                "schema_version": 1,
                "fingerprint": expected_fingerprint,
                "num_clients": int(num_clients),
                "sample_counts": self.client_sample_counts,
            },
        )

        print(
            f"Data successfully split for {num_clients} clients using strategy '{strategy}'."
        )

    def _get_learning_rate(self, current_round):
        """Calculates the learning rate for the current round based on the schedule."""
        if self.config["lr_scheduler_type"] == "cosine":
            initial_lr = self.config["initial_lr"]
            min_lr = self.config["min_lr"]
            total_rounds = self.config["num_rounds"]

            return min_lr + 0.5 * (initial_lr - min_lr) * (
                1 + math.cos(math.pi * current_round / total_rounds)
            )
        else:  # constant
            return self.config["initial_lr"]

    def _get_adapters(self, model):
        """Extracts all trainable weights from a parameter-efficient model."""
        return {
            name: param.data.clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    def _set_adapters(self, model, aggregated_adapters):
        """Updates the model with aggregated LoRA adapter weights."""
        trainable = {
            name: param
            for name, param in model.named_parameters()
            if param.requires_grad
        }
        if set(aggregated_adapters) != set(trainable):
            raise ValueError(
                "Aggregated adapter keys do not match global trainable parameters"
            )
        with torch.no_grad():
            for name, param in trainable.items():
                value = aggregated_adapters[name].to(
                    device=param.device,
                    dtype=param.dtype,
                )
                param.copy_(value)

    def _expected_update_state(self):
        if self.config["lora"]:
            return {
                name: param
                for name, param in self.global_model.named_parameters()
                if param.requires_grad
            }
        return dict(self.global_model.state_dict())

    def _validate_client_updates(self, client_weights_list, client_ids):
        if not client_weights_list:
            raise ValueError("At least one client update is required for aggregation")
        if client_ids is None:
            raise ValueError("client_ids are required for aggregation")
        if len(client_ids) != len(client_weights_list):
            raise ValueError(
                "client_ids and client_weights_list must have the same length"
            )
        if len(set(client_ids)) != len(client_ids):
            raise ValueError("client_ids must be unique within one aggregation")

        expected_state = self._expected_update_state()
        expected_keys = set(expected_state)
        if not expected_keys:
            raise ValueError("The global model exposes no parameters to aggregate")

        for client_id, update in zip(
            client_ids, client_weights_list, strict=True
        ):
            if not isinstance(update, Mapping) or not update:
                raise ValueError(f"Client {client_id} returned an invalid empty update")
            update_keys = set(update)
            if update_keys != expected_keys:
                missing = sorted(expected_keys - update_keys)
                unexpected = sorted(update_keys - expected_keys)
                raise ValueError(
                    f"Client {client_id} update keys do not match the global model. "
                    f"Missing={missing}, unexpected={unexpected}"
                )

            for key, expected_tensor in expected_state.items():
                tensor = update[key]
                if not isinstance(tensor, torch.Tensor):
                    raise ValueError(
                        f"Client {client_id} update {key!r} is not a tensor"
                    )
                if tuple(tensor.shape) != tuple(expected_tensor.shape):
                    raise ValueError(
                        f"Client {client_id} update {key!r} has shape "
                        f"{tuple(tensor.shape)}, expected {tuple(expected_tensor.shape)}"
                    )
                if tensor.dtype != expected_tensor.dtype:
                    raise ValueError(
                        f"Client {client_id} update {key!r} has dtype "
                        f"{tensor.dtype}, expected {expected_tensor.dtype}"
                    )
                if torch.is_floating_point(tensor) and not bool(
                    torch.isfinite(tensor).all().item()
                ):
                    raise ValueError(
                        f"Client {client_id} update {key!r} contains NaN or Infinity"
                    )

        return expected_state

    def _aggregate_models(self, client_weights_list, client_ids=None):
        """
        Aggregates client model weights (adapters or full) using FedAvg.
        The aggregation is done on the CPU.
        """
        expected_state = self._validate_client_updates(
            client_weights_list,
            client_ids,
        )
        aggregated_weights = {}

        # Configuração opcional: agregação ponderada pelo número de amostras por cliente
        use_weighted_agg = self.config.get("use_weighted_aggregation", False)
        sample_weights = None
        if use_weighted_agg:
            missing_counts = [
                client_id
                for client_id in client_ids
                if self.client_sample_counts.get(client_id, 0) <= 0
            ]
            if missing_counts:
                raise ValueError(
                    "Weighted aggregation requires a positive sample count for every "
                    f"successful client; invalid clients={missing_counts}"
                )
            counts = [self.client_sample_counts[client_id] for client_id in client_ids]
            total = float(sum(counts))
            sample_weights = [count / total for count in counts]
        else:
            sample_weights = [1.0 / len(client_weights_list)] * len(
                client_weights_list
            )

        for key, expected_tensor in expected_state.items():
            tensors = [update[key] for update in client_weights_list]
            if torch.is_floating_point(expected_tensor):
                float64 = getattr(torch, "float64", None)
                accumulation_dtype = (
                    float64
                    if float64 is not None and expected_tensor.dtype == float64
                    else torch.float32
                )
                accumulator = torch.zeros_like(
                    tensors[0], dtype=accumulation_dtype
                )
                for weight, tensor in zip(sample_weights, tensors, strict=True):
                    accumulator.add_(
                        tensor.to(dtype=accumulation_dtype), alpha=weight
                    )
                aggregated = accumulator.to(dtype=expected_tensor.dtype)
                if not bool(torch.isfinite(aggregated).all().item()):
                    raise ValueError(
                        f"Aggregated update {key!r} contains NaN or Infinity"
                    )
                aggregated_weights[key] = aggregated
                continue

            reference = tensors[0]
            if any(not torch.equal(reference, tensor) for tensor in tensors[1:]):
                raise ValueError(
                    f"Non-floating buffer {key!r} differs between client updates; "
                    "there is no safe averaging policy"
                )
            aggregated_weights[key] = reference.detach().to("cpu").clone()

        if self.config["lora"]:
            self._set_adapters(self.global_model, aggregated_weights)
        else:
            # load_state_dict copies CPU tensors into the model's existing device,
            # avoiding an additional full-model allocation on the GPU.
            self.global_model.load_state_dict(aggregated_weights, strict=True)

    @staticmethod
    def _round_failure_message(
        round_num,
        selected_client_ids,
        failure_messages=None,
    ):
        details = ""
        if failure_messages:
            preview = " | ".join(str(msg) for msg in failure_messages[:3])
            details = f" Sample failures: {preview}"

        return (
            f"Round {round_num} aborted: no selected client produced a usable "
            f"update ({selected_client_ids}). No aggregation was performed and "
            f"continuing would produce invalid checkpoints.{details}"
        )

    def _abort_if_round_failed(
        self,
        round_num,
        selected_client_ids,
        successful_client_ids,
        failure_messages=None,
    ):
        if successful_client_ids:
            return

        raise RuntimeError(
            self._round_failure_message(
                round_num,
                selected_client_ids,
                failure_messages,
            )
        )

    def _select_clients_for_round(self, round_num):
        """
        Selects clients for the current round according to the configured strategy.
        Supports uniform random selection and selection proportional to local data size.
        """
        num_clients = int(self.config["num_clients"])
        if num_clients <= 0:
            raise ValueError("num_clients must be a positive integer")
        client_frac = float(self.config["client_frac"])
        if not 0.0 < client_frac <= 1.0:
            raise ValueError("client_frac must be in the interval (0, 1]")

        requested = int(num_clients * client_frac)
        num_selected_clients = max(1, min(num_clients, requested))
        all_clients = list(range(num_clients))
        base_seed = int(self.config.get("random_seed", 42))
        if self.client_sample_counts:
            eligible_clients = [
                client_id
                for client_id in all_clients
                if self.client_sample_counts.get(client_id, 0) > 0
            ]
        else:
            eligible_clients = all_clients
        if not eligible_clients:
            raise RuntimeError("No client with a non-empty shard is eligible for training")
        num_selected_clients = min(num_selected_clients, len(eligible_clients))
        self.selection_eligible_clients = len(eligible_clients)

        strategy = self.config.get("client_selection_strategy", "uniform")

        def finalize_selection(selected_clients_ids):
            selected_clients_ids = [int(client_id) for client_id in selected_clients_ids]
            seen = getattr(self, "selected_clients_seen", set())
            seen.update(selected_clients_ids)
            self.selected_clients_seen = seen
            coverage = len(seen) / len(eligible_clients)
            print(
                "Client selection coverage: "
                f"{len(seen)}/{len(eligible_clients)} ({coverage:.1%})"
            )
            return selected_clients_ids

        if strategy == "data_size_proportional" and self.client_sample_counts:
            eligible = [
                (cid, self.client_sample_counts[cid]) for cid in eligible_clients
            ]
            eligible_clients, eligible_counts = zip(*eligible, strict=True)
            total = float(sum(eligible_counts))
            probabilities = [float(c) / total for c in eligible_counts]

            if num_selected_clients > len(eligible_clients):
                print(
                    "Warning: Requested more clients than those with data "
                    f"({num_selected_clients} > {len(eligible_clients)}). Capping selection."
                )
                num_selected_clients = len(eligible_clients)

            # Weighted sampling without replacement.
            rng = np.random.default_rng(seed=base_seed + int(round_num))
            selected_clients_ids = rng.choice(
                np.array(eligible_clients, dtype=int),
                size=int(num_selected_clients),
                replace=False,
                p=np.array(probabilities, dtype=float),
            ).tolist()
            print(
                "Client selection strategy 'data_size_proportional' selected: "
                f"{selected_clients_ids}"
            )
            return finalize_selection(selected_clients_ids)

        if strategy == "round_robin":
            ordered_clients = sorted(eligible_clients)
            start = (
                base_seed + (int(round_num) - 1) * num_selected_clients
            ) % len(ordered_clients)
            selected_clients_ids = [
                ordered_clients[(start + offset) % len(ordered_clients)]
                for offset in range(num_selected_clients)
            ]
            total_rounds = int(self.config.get("num_rounds", 1))
            if int(round_num) == 1 and total_rounds * num_selected_clients < len(
                ordered_clients
            ):
                print(
                    "Warning: round_robin cannot cover every eligible client with "
                    f"num_rounds={total_rounds} and {num_selected_clients} clients/round."
                )
            print(
                "Client selection strategy 'round_robin' selected: "
                f"{selected_clients_ids}"
            )
            return finalize_selection(selected_clients_ids)

        if strategy != "uniform":
            raise ValueError(f"Unknown client_selection_strategy: {strategy!r}")

        # Estratégia padrão: seleção uniforme aleatória
        if bool(self.config.get("legacy_client_selection_systemrandom", False)):
            legacy_seed = self.config.get("legacy_seed")
            if legacy_seed is None:
                rs = random.Random(base_seed + int(round_num))
                selected_clients_ids = rs.sample(
                    eligible_clients, num_selected_clients
                )
            else:
                rng = random.Random(int(legacy_seed) + int(round_num))
                selected_clients_ids = rng.sample(
                    eligible_clients, num_selected_clients
                )
        else:
            rng = random.Random(base_seed + int(round_num))
            selected_clients_ids = rng.sample(
                eligible_clients, num_selected_clients
            )
        print(f"Client selection strategy 'uniform' selected: {selected_clients_ids}")
        return finalize_selection(selected_clients_ids)

    def run_federated_training(self):
        """The main federated training loop."""
        self._split_data_for_clients()

        # --- Lógica Condicional para Paralelismo ---
        if self.config.get("use_parallel_training", False):
            self._run_parallel_training()
        else:
            self._run_sequential_training()

        self._save_communication_metrics()
        self._persist_telemetry()

    def _run_sequential_training(self):
        """Executes training sequentially in the main process."""
        print("--- Running in Sequential Mode ---")
        total_rounds = self.config["num_rounds"]
        round_times = []
        training_start = time.perf_counter()

        for round_num in range(1, total_rounds + 1):
            round_start = time.perf_counter()

            # ETA calculation
            if round_times:
                avg_round_time = sum(round_times) / len(round_times)
                eta_seconds = avg_round_time * (total_rounds - round_num + 1)
                eta_str = format_time(eta_seconds)
            else:
                eta_str = "calculating..."

            print(f"\n{'=' * 60}")
            print(f"  Round {round_num}/{total_rounds} | ETA: {eta_str}")
            print(f"{'=' * 60}")

            selected_clients_ids = self._select_clients_for_round(round_num)

            current_lr = self._get_learning_rate(round_num)
            client_results = []
            client_phase_start = time.perf_counter()
            gpu_id = torch.cuda.current_device() if torch.cuda.is_available() else None

            # The client loads its own checkpoint. Keeping the global model on the
            # same GPU would duplicate the backbone throughout local training.
            self.global_model.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            for batch_index, client_id in enumerate(selected_clients_ids, start=1):
                result = execute_client_training(
                    client_id,
                    self.config,
                    round_num,
                    current_lr,
                    gpu_id=gpu_id,
                )
                client_results.append(result)
                self._record_client_result(result, batch_index=batch_index)
                if result.status == "failed":
                    message = (result.error or {}).get("message", "unknown error")
                    print(f"Erro ao treinar cliente: client_{client_id}: {message}")

            self.global_model.to(self.device)
            client_phase_seconds = time.perf_counter() - client_phase_start
            partitioned = partition_client_results(client_results)

            if not partitioned.successful_client_ids:
                round_elapsed = time.perf_counter() - round_start
                self._record_round_resources(
                    round_num=round_num,
                    mode="sequential",
                    learning_rate=current_lr,
                    selected_client_ids=selected_clients_ids,
                    client_results=client_results,
                    client_phase_seconds=client_phase_seconds,
                    aggregation_seconds=0.0,
                    checkpoint_seconds=0.0,
                    round_duration_seconds=round_elapsed,
                    status="aborted",
                    failure_phase="client_training",
                    error_type="RuntimeError",
                    error_message=self._round_failure_message(
                        round_num,
                        selected_clients_ids,
                        partitioned.failure_messages,
                    ),
                )

            self._abort_if_round_failed(
                round_num,
                selected_clients_ids,
                partitioned.successful_client_ids,
                partitioned.failure_messages,
            )

            print("Aggregating client models...")
            aggregation_start = time.perf_counter()
            try:
                self._aggregate_models(
                    partitioned.client_weights,
                    partitioned.successful_client_ids,
                )
            except Exception as exc:
                aggregation_seconds = time.perf_counter() - aggregation_start
                self._record_round_resources(
                    round_num=round_num,
                    mode="sequential",
                    learning_rate=current_lr,
                    selected_client_ids=selected_clients_ids,
                    client_results=client_results,
                    client_phase_seconds=client_phase_seconds,
                    aggregation_seconds=aggregation_seconds,
                    checkpoint_seconds=0.0,
                    round_duration_seconds=time.perf_counter() - round_start,
                    status="failed",
                    failure_phase="aggregation",
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                )
                raise
            aggregation_seconds = time.perf_counter() - aggregation_start

            checkpoint_start = None
            failure_phase = "communication_metrics"
            try:
                # Communication metrics (bytes communicated this round)
                self._record_round_communication(
                    round_num,
                    selected_clients_ids,
                    partitioned.successful_client_ids,
                    partitioned.client_weights,
                )

                failure_phase = "checkpoint"
                checkpoint_start = time.perf_counter()
                round_model_path = os.path.join(
                    self.config["results_path"],
                    self.config["simulation_name"],
                    f"round_{round_num}",
                    "global_model",
                )
                os.makedirs(round_model_path, exist_ok=True)
                self.global_model.save_pretrained(round_model_path)
            except Exception as exc:
                checkpoint_seconds = (
                    time.perf_counter() - checkpoint_start
                    if checkpoint_start is not None
                    else 0.0
                )
                self._record_round_resources(
                    round_num=round_num,
                    mode="sequential",
                    learning_rate=current_lr,
                    selected_client_ids=selected_clients_ids,
                    client_results=client_results,
                    client_phase_seconds=client_phase_seconds,
                    aggregation_seconds=aggregation_seconds,
                    checkpoint_seconds=checkpoint_seconds,
                    round_duration_seconds=time.perf_counter() - round_start,
                    status="failed",
                    failure_phase=failure_phase,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                )
                raise
            checkpoint_seconds = time.perf_counter() - checkpoint_start

            # Time tracking
            round_elapsed = time.perf_counter() - round_start
            round_times.append(round_elapsed)
            total_elapsed = time.perf_counter() - training_start
            self._record_round_resources(
                round_num=round_num,
                mode="sequential",
                learning_rate=current_lr,
                selected_client_ids=selected_clients_ids,
                client_results=client_results,
                client_phase_seconds=client_phase_seconds,
                aggregation_seconds=aggregation_seconds,
                checkpoint_seconds=checkpoint_seconds,
                round_duration_seconds=round_elapsed,
            )
            self._save_communication_metrics()

            print(
                f"Round {round_num} completed in {format_time(round_elapsed)} | "
                f"Total: {format_time(total_elapsed)}"
            )

        # Final summary
        total_time = time.perf_counter() - training_start
        print(f"\n{'=' * 60}")
        print("  TRAINING COMPLETE")
        print(f"  Total time: {format_time(total_time)}")
        print(f"  Avg per round: {format_time(total_time / total_rounds)}")
        print(f"{'=' * 60}")

    def _run_parallel_training(self):
        """Executes training in parallel across multiple GPUs."""
        print("--- Running in Parallel Mode ---")
        available_gpus = torch.cuda.device_count()
        configured_max_gpus = int(self.config.get("max_parallel_gpus", available_gpus))
        num_gpus = min(available_gpus, configured_max_gpus)
        if num_gpus == 0:
            print("AVISO: Nenhuma GPU encontrada. Voltando para o modo sequencial.")
            self._run_sequential_training()
            return

        print(f"Encontradas {num_gpus} GPUs. Distribuindo clientes entre elas.")

        def chunks(lst, n):
            for i in range(0, len(lst), n):
                yield lst[i : i + n]

        total_rounds = self.config["num_rounds"]
        round_times = []
        training_start = time.perf_counter()

        for round_num in range(1, total_rounds + 1):
            round_start = time.perf_counter()

            # ETA calculation
            if round_times:
                avg_round_time = sum(round_times) / len(round_times)
                eta_seconds = avg_round_time * (total_rounds - round_num + 1)
                eta_str = format_time(eta_seconds)
            else:
                eta_str = "calculating..."

            print(f"\n{'=' * 60}")
            print(f"  Round {round_num}/{total_rounds} | ETA: {eta_str}")
            print(f"{'=' * 60}")

            selected_clients_ids = self._select_clients_for_round(round_num)

            client_results = []
            current_lr = self._get_learning_rate(round_num)
            client_phase_start = time.perf_counter()

            # Mover o modelo global para a CPU para liberar VRAM para os clientes
            self.global_model.to("cpu")
            torch.cuda.empty_cache()

            client_chunks = list(chunks(selected_clients_ids, num_gpus))
            for i, client_chunk in enumerate(client_chunks):
                print(f"  --- Processing client batch {i + 1}/{len(client_chunks)} ---")
                with concurrent.futures.ProcessPoolExecutor(
                    max_workers=num_gpus
                ) as executor:
                    future_to_client = {}
                    for j, client_id in enumerate(client_chunk):
                        gpu_id = j % num_gpus
                        args = (client_id, self.config, round_num, current_lr, gpu_id)
                        future = executor.submit(train_client_process, args)
                        future_to_client[future] = (client_id, gpu_id, i + 1)

                    for future in concurrent.futures.as_completed(future_to_client):
                        client_id, gpu_id, batch_index = future_to_client[future]
                        try:
                            result = future.result()
                            if not isinstance(result, ClientTrainingResult):
                                raise TypeError(
                                    "client worker returned an invalid result type: "
                                    f"{type(result).__name__}"
                                )
                        except Exception as exc:
                            result = ClientTrainingResult(
                                round_num=int(round_num),
                                client_id=int(client_id),
                                gpu_id=int(gpu_id),
                                status="failed",
                                error={
                                    "type": type(exc).__name__,
                                    "message": str(exc),
                                    "traceback": traceback.format_exc(),
                                },
                            )

                        client_results.append(result)
                        self._record_client_result(
                            result,
                            batch_index=batch_index,
                        )
                        if result.status == "failed":
                            message = (result.error or {}).get(
                                "message", "unknown error"
                            )
                            print(
                                f"Erro ao treinar cliente: client_{client_id}: {message}"
                            )

            # Mover o modelo de volta para a GPU para agregação
            try:
                self.global_model.to(self.device)
            except Exception as exc:
                client_phase_seconds = time.perf_counter() - client_phase_start
                self._record_round_resources(
                    round_num=round_num,
                    mode="parallel",
                    learning_rate=current_lr,
                    selected_client_ids=selected_clients_ids,
                    client_results=client_results,
                    client_phase_seconds=client_phase_seconds,
                    aggregation_seconds=0.0,
                    checkpoint_seconds=0.0,
                    round_duration_seconds=time.perf_counter() - round_start,
                    status="failed",
                    failure_phase="model_restore",
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                )
                raise
            client_phase_seconds = time.perf_counter() - client_phase_start
            partitioned = partition_client_results(client_results)

            if not partitioned.successful_client_ids:
                round_elapsed = time.perf_counter() - round_start
                self._record_round_resources(
                    round_num=round_num,
                    mode="parallel",
                    learning_rate=current_lr,
                    selected_client_ids=selected_clients_ids,
                    client_results=client_results,
                    client_phase_seconds=client_phase_seconds,
                    aggregation_seconds=0.0,
                    checkpoint_seconds=0.0,
                    round_duration_seconds=round_elapsed,
                    status="aborted",
                    failure_phase="client_training",
                    error_type="RuntimeError",
                    error_message=self._round_failure_message(
                        round_num,
                        selected_clients_ids,
                        partitioned.failure_messages,
                    ),
                )

            self._abort_if_round_failed(
                round_num,
                selected_clients_ids,
                partitioned.successful_client_ids,
                partitioned.failure_messages,
            )

            print("Aggregating client models...")
            aggregation_start = time.perf_counter()
            try:
                self._aggregate_models(
                    partitioned.client_weights,
                    partitioned.successful_client_ids,
                )
            except Exception as exc:
                aggregation_seconds = time.perf_counter() - aggregation_start
                self._record_round_resources(
                    round_num=round_num,
                    mode="parallel",
                    learning_rate=current_lr,
                    selected_client_ids=selected_clients_ids,
                    client_results=client_results,
                    client_phase_seconds=client_phase_seconds,
                    aggregation_seconds=aggregation_seconds,
                    checkpoint_seconds=0.0,
                    round_duration_seconds=time.perf_counter() - round_start,
                    status="failed",
                    failure_phase="aggregation",
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                )
                raise
            aggregation_seconds = time.perf_counter() - aggregation_start

            checkpoint_start = None
            failure_phase = "communication_metrics"
            try:
                # Communication metrics (bytes communicated this round)
                self._record_round_communication(
                    round_num,
                    selected_clients_ids,
                    partitioned.successful_client_ids,
                    partitioned.client_weights,
                )

                failure_phase = "checkpoint"
                checkpoint_start = time.perf_counter()
                round_model_path = os.path.join(
                    self.config["results_path"],
                    self.config["simulation_name"],
                    f"round_{round_num}",
                    "global_model",
                )
                os.makedirs(round_model_path, exist_ok=True)
                self.global_model.save_pretrained(round_model_path)
            except Exception as exc:
                checkpoint_seconds = (
                    time.perf_counter() - checkpoint_start
                    if checkpoint_start is not None
                    else 0.0
                )
                self._record_round_resources(
                    round_num=round_num,
                    mode="parallel",
                    learning_rate=current_lr,
                    selected_client_ids=selected_clients_ids,
                    client_results=client_results,
                    client_phase_seconds=client_phase_seconds,
                    aggregation_seconds=aggregation_seconds,
                    checkpoint_seconds=checkpoint_seconds,
                    round_duration_seconds=time.perf_counter() - round_start,
                    status="failed",
                    failure_phase=failure_phase,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                )
                raise
            checkpoint_seconds = time.perf_counter() - checkpoint_start

            # Time tracking
            round_elapsed = time.perf_counter() - round_start
            round_times.append(round_elapsed)
            total_elapsed = time.perf_counter() - training_start
            self._record_round_resources(
                round_num=round_num,
                mode="parallel",
                learning_rate=current_lr,
                selected_client_ids=selected_clients_ids,
                client_results=client_results,
                client_phase_seconds=client_phase_seconds,
                aggregation_seconds=aggregation_seconds,
                checkpoint_seconds=checkpoint_seconds,
                round_duration_seconds=round_elapsed,
            )
            self._save_communication_metrics()

            print(
                f"Round {round_num} completed in {format_time(round_elapsed)} | "
                f"Total: {format_time(total_elapsed)}"
            )

        # Final summary
        total_time = time.perf_counter() - training_start
        print(f"\n{'=' * 60}")
        print("  TRAINING COMPLETE")
        print(f"  Total time: {format_time(total_time)}")
        print(f"  Avg per round: {format_time(total_time / total_rounds)}")
        print(f"{'=' * 60}")
