import csv
import importlib
import json
import sys
import tempfile
import types
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as real_numpy


def _load_server_without_ml_dependencies():
    """Import the orchestration module with tiny stand-ins for the ML stack."""

    fake_torch = types.ModuleType("torch")

    class FakeTensor:
        pass

    class FakeCuda:
        @staticmethod
        def is_available():
            return False

        @staticmethod
        def current_device():
            return 0

        @staticmethod
        def device_count():
            return 0

        @staticmethod
        def set_device(device):
            return None

        @staticmethod
        def manual_seed_all(seed):
            return None

        @staticmethod
        def empty_cache():
            return None

    fake_torch.Tensor = FakeTensor
    fake_torch.cuda = FakeCuda
    fake_torch.device = lambda value: value
    fake_torch.manual_seed = lambda seed: None

    fake_numpy = types.ModuleType("numpy")
    fake_numpy.random = types.SimpleNamespace(seed=lambda seed: None)

    fake_datasets = types.ModuleType("datasets")
    fake_datasets.load_from_disk = lambda path: None

    fake_model_loader = types.ModuleType("src.models.model_loader")
    fake_model_loader.initialize_global_model = lambda config: (None, None)

    fake_client = types.ModuleType("src.federated_learning.client")
    fake_client.ClientTrainer = object
    fake_client.derive_client_seed = (
        lambda config, round_num, client_id: int(config.get("random_seed", 42))
        + (int(round_num) * 1000)
        + int(client_id)
    )

    replacements = {
        "torch": fake_torch,
        "numpy": fake_numpy,
        "datasets": fake_datasets,
        "src.models.model_loader": fake_model_loader,
        "src.federated_learning.client": fake_client,
    }
    sys.modules.pop("src.federated_learning.server", None)
    with patch.dict(sys.modules, replacements):
        return importlib.import_module("src.federated_learning.server")


server_module = _load_server_without_ml_dependencies()


class _FakeMonitor:
    instances = []

    def __init__(self, config, gpu_id=None):
        self.enabled = True
        self.synchronize_cuda = False
        self.gpu_id = gpu_id
        self.started = False
        self.stopped = False
        self._metrics = None
        self.__class__.instances.append(self)

    @property
    def metrics(self):
        return self._metrics

    def start(self):
        self.started = True
        return self

    def stop(self):
        self.stopped = True
        self._metrics = {
            "duration_seconds": 2.5,
            "telemetry_enabled": True,
            "raw_samples": [{"elapsed_seconds": 0.0}],
        }
        return dict(self._metrics)


class _SuccessfulTrainer:
    received_config = None

    def __init__(self, client_id, config, gpu_id):
        self.__class__.received_config = config
        self.last_training_metrics = {"training_loss": 0.25}

    def train(self, round_num, learning_rate):
        return {"adapter": [1.0]}


class _FailingTrainer(_SuccessfulTrainer):
    def train(self, round_num, learning_rate):
        raise RuntimeError("simulated client failure")


class _TrainerWithoutMetrics:
    """Minimal third-party trainer used to verify result wrapping is defensive."""

    def __init__(self, client_id, config, gpu_id):
        pass

    def train(self, round_num, learning_rate):
        return {"adapter": [1.0]}


class _FakeGlobalModel:
    def __init__(self):
        self.saved_paths = []
        self.devices = []

    def to(self, device):
        self.devices.append(device)
        return self

    def save_pretrained(self, path):
        self.saved_paths.append(path)


def _read_single_csv_row(path):
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1:
        raise AssertionError(f"Expected one row in {path}, found {len(rows)}")
    return rows[0]


def _make_server(temp_dir):
    instance = object.__new__(server_module.FederatedServer)
    instance.config = {
        "num_rounds": 1,
        "results_path": temp_dir,
        "simulation_name": "telemetry-test",
    }
    instance.device = "cpu"
    instance.global_model = _FakeGlobalModel()
    instance.communication_metrics = []
    instance.telemetry_enabled = True
    instance.client_resource_metrics = []
    instance.round_resource_metrics = []
    instance.telemetry_writer = server_module.TelemetryMetricsWriter(
        Path(temp_dir) / "telemetry-test"
    )
    instance._select_clients_for_round = Mock(return_value=[2, 7])
    instance._get_learning_rate = Mock(return_value=0.01)
    instance._aggregate_models = Mock()
    instance._record_round_communication = Mock()
    return instance


class ExecuteClientTrainingTests(unittest.TestCase):
    def setUp(self):
        _FakeMonitor.instances = []

    def test_success_returns_metrics_and_strips_raw_samples(self):
        config = {
            "telemetry_enabled": "true",
            "telemetry_synchronize_cuda": "false",
        }
        with patch.object(server_module, "ResourceMonitor", _FakeMonitor), patch.object(
            server_module, "ClientTrainer", _SuccessfulTrainer
        ):
            result = server_module.execute_client_training(
                client_id=4,
                config=config,
                round_num=2,
                learning_rate=0.01,
                gpu_id=1,
            )

        self.assertEqual(result.status, "success")
        self.assertEqual(result.weights, {"adapter": [1.0]})
        self.assertEqual(result.metrics["training_loss"], 0.25)
        self.assertEqual(result.metrics["duration_seconds"], 2.5)
        self.assertNotIn("raw_samples", result.metrics)
        self.assertTrue(_FakeMonitor.instances[0].started)
        self.assertTrue(_FakeMonitor.instances[0].stopped)
        self.assertIs(_SuccessfulTrainer.received_config["telemetry_enabled"], True)
        self.assertIs(
            _SuccessfulTrainer.received_config["telemetry_synchronize_cuda"],
            False,
        )

    def test_training_failure_is_returned_and_monitor_still_stops(self):
        with patch.object(server_module, "ResourceMonitor", _FakeMonitor), patch.object(
            server_module, "ClientTrainer", _FailingTrainer
        ):
            result = server_module.execute_client_training(
                client_id=8,
                config={},
                round_num=1,
                learning_rate=0.1,
            )

        self.assertEqual(result.status, "failed")
        self.assertIsNone(result.weights)
        self.assertEqual(result.error["type"], "RuntimeError")
        self.assertIn("simulated client failure", result.error["message"])
        self.assertTrue(_FakeMonitor.instances[0].stopped)

    def test_monitor_configuration_failure_becomes_client_failure(self):
        with patch.object(
            server_module,
            "ResourceMonitor",
            side_effect=ValueError("invalid telemetry interval"),
        ):
            result = server_module.execute_client_training(
                client_id=3,
                config={},
                round_num=1,
                learning_rate=0.1,
            )

        self.assertEqual(result.status, "failed")
        self.assertEqual(result.error["type"], "ValueError")
        self.assertIn("invalid telemetry interval", result.error["message"])

    def test_missing_optional_training_metrics_never_escapes_result_wrapper(self):
        with patch.object(server_module, "ResourceMonitor", _FakeMonitor), patch.object(
            server_module, "ClientTrainer", _TrainerWithoutMetrics
        ):
            result = server_module.execute_client_training(
                client_id=5,
                config={"random_seed": 7},
                round_num=3,
                learning_rate=0.1,
            )

        self.assertEqual(result.status, "success")
        self.assertEqual(result.weights, {"adapter": [1.0]})
        self.assertEqual(result.metrics["duration_seconds"], 2.5)

    def test_direct_execution_applies_same_derived_seed_as_parallel_workers(self):
        with patch.object(server_module, "ResourceMonitor", _FakeMonitor), patch.object(
            server_module, "ClientTrainer", _SuccessfulTrainer
        ), patch.object(server_module.random, "seed") as python_seed, patch.object(
            server_module.np.random, "seed"
        ) as numpy_seed, patch.object(server_module.torch, "manual_seed") as torch_seed:
            server_module.execute_client_training(
                client_id=5,
                config={"random_seed": 7},
                round_num=3,
                learning_rate=0.1,
            )

        expected_seed = 7 + (3 * 1000) + 5
        python_seed.assert_called_with(expected_seed)
        numpy_seed.assert_called_with(expected_seed)
        torch_seed.assert_called_with(expected_seed)


class ClientSelectionTests(unittest.TestCase):
    @staticmethod
    def _server(strategy):
        instance = object.__new__(server_module.FederatedServer)
        instance.config = {
            "num_clients": 5,
            "client_frac": 0.4,
            "client_selection_strategy": strategy,
            "random_seed": 19,
        }
        instance.client_sample_counts = {0: 8, 1: 0, 2: 4, 3: 6, 4: 0}
        return instance

    def test_round_robin_is_deterministic_covers_eligible_clients_and_skips_empty(self):
        first = self._server("round_robin")
        second = self._server("round_robin")

        first_rounds = [first._select_clients_for_round(i) for i in range(1, 4)]
        second_rounds = [second._select_clients_for_round(i) for i in range(1, 4)]

        self.assertEqual(first_rounds, second_rounds)
        selected = {client_id for round_ids in first_rounds for client_id in round_ids}
        self.assertEqual(selected, {0, 2, 3})
        self.assertTrue(all(1 not in ids and 4 not in ids for ids in first_rounds))

    def test_uniform_selection_never_selects_known_empty_shards(self):
        instance = self._server("uniform")

        for round_num in range(1, 8):
            selected = instance._select_clients_for_round(round_num)
            self.assertTrue(selected)
            self.assertTrue(set(selected).issubset({0, 2, 3}))


class SplitFingerprintTests(unittest.TestCase):
    @staticmethod
    def _server(**overrides):
        instance = object.__new__(server_module.FederatedServer)
        instance.config = {
            "dataset_name": "wifi",
            "data_base_path": "./data",
            "model_name": "example/model",
            "training_task": "sequence_classification",
            "num_clients": 4,
            "random_seed": 42,
            "data_distribution_strategy": "iid",
            "non_iid_alpha": 0.5,
            "legacy_client_split": False,
            "legacy_client_eval_split": 0.0,
        }
        instance.config.update(overrides)
        return instance

    def test_client_split_fingerprint_is_stable_and_tracks_split_inputs(self):
        baseline = self._server()._client_split_fingerprint()

        self.assertEqual(baseline, self._server()._client_split_fingerprint())
        self.assertNotEqual(
            baseline,
            self._server(random_seed=43)._client_split_fingerprint(),
        )
        self.assertNotEqual(
            baseline,
            self._server(num_clients=5)._client_split_fingerprint(),
        )
        self.assertNotEqual(
            baseline,
            self._server(
                data_distribution_strategy="quantity_skew_dirichlet"
            )._client_split_fingerprint(),
        )
        self.assertNotEqual(
            baseline,
            self._server(hf_revision="different-revision")._client_split_fingerprint(),
        )
        self.assertNotEqual(
            baseline,
            self._server(use_legacy_tokenization=True)._client_split_fingerprint(),
        )
        self.assertNotEqual(
            baseline,
            self._server(use_legacy_trainer=True)._client_split_fingerprint(),
        )

    def test_incomplete_existing_shards_are_rejected(self):
        instance = self._server(num_clients=3)
        with tempfile.TemporaryDirectory() as temp_dir:
            shard_root = Path(temp_dir) / "client_data"
            (shard_root / "client_0").mkdir(parents=True)

            with self.assertRaisesRegex(RuntimeError, "incomplete|incompatible"):
                instance._reuse_valid_client_shards(
                    str(shard_root),
                    str(shard_root / "client_data_metadata.json"),
                    instance._client_split_fingerprint(),
                )

    def test_complete_shards_require_matching_fingerprint_and_counts(self):
        instance = self._server(num_clients=3)
        fingerprint = instance._client_split_fingerprint()
        counts = {0: 2, 1: 0, 2: 1}

        with tempfile.TemporaryDirectory() as temp_dir:
            shard_root = Path(temp_dir) / "client_data"
            for client_id in counts:
                (shard_root / f"client_{client_id}").mkdir(parents=True)
            metadata_path = shard_root / "client_data_metadata.json"
            metadata_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "fingerprint": fingerprint,
                        "num_clients": 3,
                        "sample_counts": counts,
                    }
                ),
                encoding="utf-8",
            )

            def load_shard(path):
                client_id = int(Path(path).name.removeprefix("client_"))
                return [None] * counts[client_id]

            with patch.object(server_module, "load_from_disk", side_effect=load_shard):
                reused = instance._reuse_valid_client_shards(
                    str(shard_root),
                    str(metadata_path),
                    fingerprint,
                )

            self.assertTrue(reused)
            self.assertEqual(instance.client_sample_counts, counts)

            mismatched = dict(json.loads(metadata_path.read_text(encoding="utf-8")))
            mismatched["fingerprint"] = "different"
            metadata_path.write_text(json.dumps(mismatched), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "different dataset"):
                instance._reuse_valid_client_shards(
                    str(shard_root),
                    str(metadata_path),
                    fingerprint,
                )


class CommunicationMetricsTests(unittest.TestCase):
    def test_selected_and_successful_client_counts_are_distinct(self):
        instance = object.__new__(server_module.FederatedServer)
        instance.config = {
            "lora": True,
            "lora_rank": 4,
            "use_weighted_aggregation": False,
            "client_selection_strategy": "uniform",
            "data_distribution_strategy": "iid",
            "fedprox_mu": 0.0,
        }
        instance.communication_metrics = []

        instance._record_round_communication(
            round_num=2,
            selected_client_ids=[1, 2, 3],
            successful_client_ids=[1, 3],
            client_updates=[{"adapter": [1.0]}, {"adapter": [3.0]}],
        )

        row = instance.communication_metrics[0]
        self.assertEqual(row["num_selected_clients"], 3)
        self.assertEqual(row["num_successful_clients"], 2)


class _ArrayTensor:
    """Small NumPy-backed tensor implementing the operations used by FedAvg tests."""

    def __init__(self, values, dtype=None):
        self.values = real_numpy.asarray(values, dtype=dtype)
        self.data = self
        self.requires_grad = True
        self.device = "cpu"

    @property
    def shape(self):
        return self.values.shape

    @property
    def dtype(self):
        return self.values.dtype

    def clone(self):
        return _ArrayTensor(self.values.copy())

    def detach(self):
        return self

    def to(self, target=None, *, dtype=None, device=None):
        resolved_dtype = dtype
        if resolved_dtype is None and isinstance(target, real_numpy.dtype):
            resolved_dtype = target
        if resolved_dtype is None and target in {
            real_numpy.float16,
            real_numpy.float32,
            real_numpy.float64,
            real_numpy.int64,
        }:
            resolved_dtype = target
        return _ArrayTensor(
            self.values.astype(resolved_dtype, copy=True)
            if resolved_dtype is not None
            else self.values.copy()
        )

    def float(self):
        return self.to(dtype=real_numpy.dtype("float32"))

    def numel(self):
        return int(self.values.size)

    def element_size(self):
        return int(self.values.itemsize)

    def is_floating_point(self):
        return bool(real_numpy.issubdtype(self.dtype, real_numpy.floating))

    def all(self):
        return _ArrayTensor(real_numpy.asarray(self.values.all()))

    def item(self):
        return self.values.item()

    def copy_(self, other):
        self.values = real_numpy.asarray(other.values, dtype=self.dtype).copy()
        return self

    def add_(self, other, *, alpha=1.0):
        self.values = self.values + (other.values * alpha)
        return self

    def mul_(self, value):
        self.values = self.values * value
        return self

    def div_(self, value):
        self.values = self.values / value
        return self

    def __bool__(self):
        return bool(self.values.item())

    def __add__(self, other):
        return _ArrayTensor(self.values + other.values)

    def __mul__(self, other):
        values = other.values if isinstance(other, _ArrayTensor) else other
        return _ArrayTensor(self.values * values)

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        return _ArrayTensor(self.values / other)


class _StateModel:
    def __init__(self, state):
        self._state = {key: value.clone() for key, value in state.items()}
        self.loaded_state = None

    def state_dict(self):
        return {key: value.clone() for key, value in self._state.items()}

    def load_state_dict(self, state, **kwargs):
        self.loaded_state = {key: value.clone() for key, value in state.items()}
        self._state = self.loaded_state


class AggregationValidationTests(unittest.TestCase):
    def setUp(self):
        self.instance = object.__new__(server_module.FederatedServer)
        self.instance.config = {
            "lora": False,
            "use_weighted_aggregation": False,
        }
        self.instance.device = "cpu"
        self.instance.client_sample_counts = {1: 4, 2: 4}
        self.instance.global_model = _StateModel(
            {
                "weight": _ArrayTensor([0.0, 0.0], dtype="float16"),
                "counter": _ArrayTensor([7], dtype="int64"),
            }
        )

        self._torch_patches = [
            patch.object(server_module.torch, "Tensor", _ArrayTensor),
            patch.object(
                server_module.torch,
                "float32",
                real_numpy.dtype("float32"),
                create=True,
            ),
            patch.object(
                server_module.torch,
                "is_floating_point",
                lambda tensor: tensor.is_floating_point(),
                create=True,
            ),
            patch.object(
                server_module.torch,
                "isfinite",
                lambda tensor: _ArrayTensor(real_numpy.isfinite(tensor.values)),
                create=True,
            ),
            patch.object(
                server_module.torch,
                "equal",
                lambda left, right: bool(
                    real_numpy.array_equal(left.values, right.values)
                ),
                create=True,
            ),
            patch.object(
                server_module.torch,
                "stack",
                lambda tensors, dim=0: _ArrayTensor(
                    real_numpy.stack([tensor.values for tensor in tensors], axis=dim)
                ),
                create=True,
            ),
            patch.object(
                server_module.torch,
                "mean",
                lambda tensor, dim=0: _ArrayTensor(
                    real_numpy.mean(tensor.values, axis=dim)
                ),
                create=True,
            ),
            patch.object(
                server_module.torch,
                "sum",
                lambda tensor, dim=0: _ArrayTensor(
                    real_numpy.sum(tensor.values, axis=dim)
                ),
                create=True,
            ),
            patch.object(
                server_module.torch,
                "zeros_like",
                lambda tensor, dtype=None: _ArrayTensor(
                    real_numpy.zeros_like(
                        tensor.values,
                        dtype=dtype if dtype is not None else tensor.dtype,
                    )
                ),
                create=True,
            ),
            patch.object(
                server_module.torch,
                "no_grad",
                nullcontext,
                create=True,
            ),
        ]
        for torch_patch in self._torch_patches:
            torch_patch.start()

    def tearDown(self):
        for torch_patch in reversed(self._torch_patches):
            torch_patch.stop()

    @staticmethod
    def _update(weight, counter=7):
        return {
            "weight": _ArrayTensor(weight, dtype="float16"),
            "counter": _ArrayTensor([counter], dtype="int64"),
        }

    def test_fedavg_accumulates_floats_and_preserves_equal_non_float_buffers(self):
        self.instance._aggregate_models(
            [self._update([1.0, 3.0]), self._update([3.0, 5.0])],
            [1, 2],
        )

        loaded = self.instance.global_model.loaded_state
        real_numpy.testing.assert_allclose(loaded["weight"].values, [2.0, 4.0])
        real_numpy.testing.assert_array_equal(loaded["counter"].values, [7])

    def test_aggregation_rejects_client_id_count_mismatch(self):
        with self.assertRaises(ValueError):
            self.instance._aggregate_models(
                [self._update([1.0, 3.0]), self._update([3.0, 5.0])],
                [1],
            )

    def test_aggregation_rejects_mismatched_keys_shapes_and_non_finite_values(self):
        invalid_updates = [
            [self._update([1.0, 3.0]), {"weight": _ArrayTensor([3.0, 5.0])}],
            [self._update([1.0, 3.0]), self._update([3.0, 5.0, 7.0])],
            [self._update([1.0, 3.0]), self._update([real_numpy.nan, 5.0])],
        ]

        for updates in invalid_updates:
            with self.subTest(keys=sorted(updates[-1])):
                with self.assertRaises(ValueError):
                    self.instance._aggregate_models(updates, [1, 2])

    def test_aggregation_rejects_disagreeing_non_float_buffers(self):
        with self.assertRaises(ValueError):
            self.instance._aggregate_models(
                [self._update([1.0, 3.0], counter=7), self._update([3.0, 5.0], counter=8)],
                [1, 2],
            )

    def test_weighted_fedavg_uses_counts_aligned_with_client_ids(self):
        self.instance.config["use_weighted_aggregation"] = True
        self.instance.client_sample_counts = {1: 1, 2: 3}

        self.instance._aggregate_models(
            [self._update([0.0, 0.0]), self._update([4.0, 8.0])],
            [1, 2],
        )

        loaded = self.instance.global_model.loaded_state
        real_numpy.testing.assert_allclose(loaded["weight"].values, [3.0, 6.0])

    def test_weighted_fedavg_rejects_missing_or_zero_sample_count(self):
        self.instance.config["use_weighted_aggregation"] = True
        self.instance.client_sample_counts = {1: 4}

        with self.assertRaisesRegex(ValueError, "positive sample count"):
            self.instance._aggregate_models(
                [self._update([1.0, 3.0]), self._update([3.0, 5.0])],
                [1, 2],
            )


class SequentialTelemetryFlowTests(unittest.TestCase):
    def test_sequential_round_persists_success_failure_and_completed_status(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            instance = _make_server(temp_dir)
            results = [
                server_module.ClientTrainingResult(
                    round_num=1,
                    client_id=2,
                    gpu_id=None,
                    status="success",
                    weights={"adapter": [1.0]},
                    metrics={"duration_seconds": 1.0},
                ),
                server_module.ClientTrainingResult(
                    round_num=1,
                    client_id=7,
                    gpu_id=None,
                    status="failed",
                    error={"type": "RuntimeError", "message": "client failed"},
                ),
            ]

            with patch.object(
                server_module,
                "execute_client_training",
                side_effect=results,
            ):
                instance._run_sequential_training()

            instance._aggregate_models.assert_called_once_with(
                [{"adapter": [1.0]}],
                [2],
            )
            round_row = _read_single_csv_row(
                Path(temp_dir)
                / "telemetry-test"
                / "round_resource_metrics.csv"
            )
            self.assertEqual(round_row["status"], "completed")
            self.assertEqual(round_row["successful_clients"], "1")
            self.assertEqual(round_row["failed_clients"], "1")
            with (
                Path(temp_dir)
                / "telemetry-test"
                / "training_resource_summary.json"
            ).open("r", encoding="utf-8") as handle:
                summary = json.load(handle)
            self.assertEqual(summary["completed_rounds"], 1)
            self.assertEqual(summary["aborted_rounds"], 0)

    def test_all_clients_without_updates_persist_aborted_round_before_raise(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            instance = _make_server(temp_dir)
            results = [
                server_module.ClientTrainingResult(
                    round_num=1,
                    client_id=2,
                    gpu_id=None,
                    status="failed",
                    error={"type": "RuntimeError", "message": "client failed"},
                ),
                server_module.ClientTrainingResult(
                    round_num=1,
                    client_id=7,
                    gpu_id=None,
                    status="skipped",
                ),
            ]

            with patch.object(
                server_module,
                "execute_client_training",
                side_effect=results,
            ):
                with self.assertRaisesRegex(RuntimeError, "no selected client"):
                    instance._run_sequential_training()

            round_row = _read_single_csv_row(
                Path(temp_dir)
                / "telemetry-test"
                / "round_resource_metrics.csv"
            )
            self.assertEqual(round_row["status"], "aborted")
            self.assertEqual(round_row["failure_phase"], "client_training")
            instance._aggregate_models.assert_not_called()

    def test_aggregation_failure_persists_failed_round(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            instance = _make_server(temp_dir)
            instance._aggregate_models.side_effect = RuntimeError(
                "aggregation failed"
            )
            result = server_module.ClientTrainingResult(
                round_num=1,
                client_id=2,
                gpu_id=None,
                status="success",
                weights={"adapter": [1.0]},
            )
            instance._select_clients_for_round.return_value = [2]

            with patch.object(
                server_module,
                "execute_client_training",
                return_value=result,
            ):
                with self.assertRaisesRegex(RuntimeError, "aggregation failed"):
                    instance._run_sequential_training()

            round_row = _read_single_csv_row(
                Path(temp_dir)
                / "telemetry-test"
                / "round_resource_metrics.csv"
            )
            self.assertEqual(round_row["status"], "failed")
            self.assertEqual(round_row["failure_phase"], "aggregation")
            self.assertEqual(round_row["error_type"], "RuntimeError")

    def test_checkpoint_failure_persists_failed_round(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            instance = _make_server(temp_dir)
            instance.global_model.save_pretrained = Mock(
                side_effect=OSError("checkpoint disk failure")
            )
            result = server_module.ClientTrainingResult(
                round_num=1,
                client_id=2,
                gpu_id=None,
                status="success",
                weights={"adapter": [1.0]},
            )
            instance._select_clients_for_round.return_value = [2]

            with patch.object(
                server_module,
                "execute_client_training",
                return_value=result,
            ):
                with self.assertRaisesRegex(OSError, "checkpoint disk failure"):
                    instance._run_sequential_training()

            round_row = _read_single_csv_row(
                Path(temp_dir)
                / "telemetry-test"
                / "round_resource_metrics.csv"
            )
            self.assertEqual(round_row["status"], "failed")
            self.assertEqual(round_row["failure_phase"], "checkpoint")
            self.assertEqual(round_row["error_type"], "OSError")

    def test_disabled_telemetry_preserves_training_without_writing_artifacts(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            instance = _make_server(temp_dir)
            instance.telemetry_enabled = False
            instance._select_clients_for_round.return_value = [2]
            result = server_module.ClientTrainingResult(
                round_num=1,
                client_id=2,
                gpu_id=None,
                status="success",
                weights={"adapter": [1.0]},
            )

            with patch.object(
                server_module,
                "execute_client_training",
                return_value=result,
            ):
                instance._run_sequential_training()

            result_dir = Path(temp_dir) / "telemetry-test"
            self.assertFalse((result_dir / "client_resource_metrics.csv").exists())
            self.assertFalse((result_dir / "round_resource_metrics.csv").exists())
            self.assertFalse(
                (result_dir / "training_resource_summary.json").exists()
            )


class _ImmediateFuture:
    def __init__(self, result=None, error=None):
        self._result = result
        self._error = error

    def result(self):
        if self._error is not None:
            raise self._error
        return self._result


class _ImmediateExecutor:
    def __init__(self, max_workers):
        self.max_workers = max_workers

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def submit(self, function, args):
        try:
            return _ImmediateFuture(result=function(args))
        except Exception as exc:
            return _ImmediateFuture(error=exc)


class ParallelTelemetryFlowTests(unittest.TestCase):
    def test_parallel_round_transports_results_and_preserves_weight_id_alignment(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            instance = _make_server(temp_dir)
            instance.config["max_parallel_gpus"] = 2
            instance._select_clients_for_round.return_value = [2, 7, 9]

            def client_result(client_id, config, round_num, learning_rate, *, gpu_id):
                if client_id == 7:
                    return server_module.ClientTrainingResult(
                        round_num=round_num,
                        client_id=client_id,
                        gpu_id=gpu_id,
                        status="failed",
                        error={"type": "RuntimeError", "message": "worker failed"},
                    )
                return server_module.ClientTrainingResult(
                    round_num=round_num,
                    client_id=client_id,
                    gpu_id=gpu_id,
                    status="success",
                    weights={"adapter": [float(client_id)]},
                )

            with patch.object(
                server_module,
                "execute_client_training",
                side_effect=client_result,
            ), patch.object(
                server_module.torch.cuda,
                "device_count",
                return_value=2,
            ), patch.object(
                server_module.concurrent.futures,
                "ProcessPoolExecutor",
                _ImmediateExecutor,
            ), patch.object(
                server_module.concurrent.futures,
                "as_completed",
                side_effect=lambda futures: list(futures),
            ):
                instance._run_parallel_training()

            instance._aggregate_models.assert_called_once_with(
                [{"adapter": [2.0]}, {"adapter": [9.0]}],
                [2, 9],
            )
            round_row = _read_single_csv_row(
                Path(temp_dir)
                / "telemetry-test"
                / "round_resource_metrics.csv"
            )
            self.assertEqual(round_row["mode"], "parallel")
            self.assertEqual(round_row["status"], "completed")
            self.assertEqual(round_row["successful_client_ids"], "[2, 9]")
            self.assertEqual(round_row["failed_client_ids"], "[7]")


if __name__ == "__main__":
    unittest.main()
