import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch


class _FakeCuda:
    @staticmethod
    def is_available():
        return False

    @staticmethod
    def empty_cache():
        return None

    @staticmethod
    def synchronize(device=None):
        return None


class _FakeParam:
    def __init__(self, dtype, values=None):
        self.dtype = dtype
        self.requires_grad = True
        self.values = list(values or [1.0])
        self.data = self
        self.device = "cpu"

    def to(self, device):
        return self

    def clone(self):
        return _FakeParam(self.dtype, self.values)

    def detach(self):
        return self


class _FakeModel:
    def __init__(self, dtype):
        self.param = _FakeParam(dtype)
        self.config = types.SimpleNamespace(pad_token_id=None)

    def named_parameters(self):
        return [("weight", self.param)]

    def state_dict(self):
        return {"weight": self.param}


class _FakeAutoModel:
    calls = []

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        cls.calls.append((args, kwargs))
        return _FakeModel("float32")


class _FakeCausalAutoModel(_FakeAutoModel):
    calls = []


class _FakeMaskedAutoModel(_FakeAutoModel):
    calls = []


class _FakeSequenceAutoModel(_FakeAutoModel):
    calls = []


class _FakeDataset:
    def __len__(self):
        return 3

    def shuffle(self, seed):
        self.shuffle_seed = seed
        return self


class _FakeTrainingArguments:
    last_kwargs = None

    def __init__(
        self,
        seed=None,
        data_seed=None,
        dataloader_num_workers=0,
        dataloader_pin_memory=True,
        dataloader_persistent_workers=False,
        warmup_steps=0,
        warmup_ratio=0.0,
        **kwargs,
    ):
        self.__class__.last_kwargs = {
            **kwargs,
            "seed": seed,
            "data_seed": data_seed,
            "dataloader_num_workers": dataloader_num_workers,
            "dataloader_pin_memory": dataloader_pin_memory,
            "dataloader_persistent_workers": dataloader_persistent_workers,
            "warmup_steps": warmup_steps,
            "warmup_ratio": warmup_ratio,
        }
        self.eval_strategy = "no"


class _FakeTrainer:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.state = types.SimpleNamespace(total_flos=12, epoch=1.0)

    def train(self):
        return types.SimpleNamespace(
            metrics={"train_runtime": 1.0},
            global_step=2,
            training_loss=0.25,
        )


class _FakeTokenizer:
    pad_token = None
    eos_token = "<eos>"
    unk_token = "<unk>"
    pad_token_id = 0


def _load_client_without_ml_dependencies():
    fake_torch = types.ModuleType("torch")
    fake_torch.float16 = "float16"
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.float32 = "float32"
    fake_torch.cuda = _FakeCuda

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda *args, **kwargs: _FakeTokenizer()
    )
    fake_transformers.AutoModelForCausalLM = _FakeCausalAutoModel
    fake_transformers.AutoModelForMaskedLM = _FakeMaskedAutoModel
    fake_transformers.AutoModelForSequenceClassification = _FakeSequenceAutoModel
    fake_transformers.TrainingArguments = _FakeTrainingArguments
    fake_transformers.Trainer = _FakeTrainer
    fake_transformers.DataCollatorForLanguageModeling = (
        lambda **kwargs: types.SimpleNamespace(**kwargs)
    )
    fake_transformers.DataCollatorWithPadding = (
        lambda **kwargs: types.SimpleNamespace(**kwargs)
    )

    fake_collator = types.ModuleType("transformers.data.data_collator")
    fake_collator.pad_without_fast_tokenizer_warning = lambda *args, **kwargs: None

    fake_transformers_data = types.ModuleType("transformers.data")
    fake_transformers_data.data_collator = fake_collator

    fake_peft = types.ModuleType("peft")
    fake_peft.PeftModel = object

    fake_datasets = types.ModuleType("datasets")
    fake_datasets.load_from_disk = lambda path: _FakeDataset()

    fake_hf = types.ModuleType("src.utils.hf")
    fake_hf.hf_from_pretrained_kwargs = lambda config: {}
    fake_hf.hf_set_dtype_arg = lambda kwargs, dtype: dict(kwargs)

    fake_peft_utils = types.ModuleType("src.utils.peft_utils")
    fake_peft_utils.prepare_peft_model_for_mixed_precision = (
        lambda model, target_dtype: None
    )

    replacements = {
        "torch": fake_torch,
        "transformers": fake_transformers,
        "transformers.data": fake_transformers_data,
        "transformers.data.data_collator": fake_collator,
        "peft": fake_peft,
        "datasets": fake_datasets,
        "src.utils.hf": fake_hf,
        "src.utils.peft_utils": fake_peft_utils,
    }
    module_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "federated_learning"
        / "client.py"
    )
    module_name = "_client_training_config_under_test"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        with patch.dict(sys.modules, replacements):
            spec.loader.exec_module(module)
    finally:
        sys.modules.pop(module_name, None)
    return module


client_module = _load_client_without_ml_dependencies()


class ClientTrainingConfigurationTests(unittest.TestCase):
    def setUp(self):
        for model_class in (
            _FakeCausalAutoModel,
            _FakeMaskedAutoModel,
            _FakeSequenceAutoModel,
        ):
            model_class.calls = []

    @staticmethod
    def _config(temp_dir, *, lora=False):
        return {
            "model_name": "example/model",
            "lora": lora,
            "training_task": "sequence_classification",
            "results_path": temp_dir,
            "simulation_name": "test",
            "batch_size": 2,
            "lr_scheduler_type": "constant",
            "random_seed": 7,
            "telemetry_enabled": False,
        }

    def test_training_arguments_receive_client_round_seed_and_cpu_optimizer(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            trainer = client_module.ClientTrainer(
                client_id=5,
                config=self._config(temp_dir),
                gpu_id=0,
            )
            trainer._load_model_for_training = lambda round_num: _FakeModel(
                client_module.torch.float32
            )

            trainer.train(round_num=3, learning_rate=0.1)

        expected_seed = client_module.derive_client_seed(
            {"random_seed": 7}, round_num=3, client_id=5
        )
        args = _FakeTrainingArguments.last_kwargs
        self.assertEqual(args["seed"], expected_seed)
        self.assertEqual(args["data_seed"], expected_seed)
        self.assertEqual(args["optim"], "adamw_torch")
        expected_metrics = {
            "learning_rate",
            "local_num_samples",
            "model_load_seconds",
            "dataset_load_seconds",
            "trainer_setup_seconds",
            "trainer_train_seconds",
            "adapter_extraction_seconds",
            "global_step",
            "training_loss",
            "train_runtime_seconds",
            "trainer_fp16",
            "trainer_bf16",
        }
        self.assertTrue(expected_metrics.issubset(trainer.last_training_metrics))

    def test_full_finetuning_amp_loads_fp32_master_weights(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config = self._config(temp_dir, lora=False)
            config.update(
                {
                    "train_torch_dtype": "float16",
                    "train_mixed_precision": "fp16",
                }
            )
            trainer = client_module.ClientTrainer(
                client_id=1,
                config=config,
            )

            with patch.object(
                client_module.torch.cuda, "is_available", return_value=True
            ):
                self.assertEqual(
                    trainer._resolve_model_load_dtype(),
                    client_module.torch.float32,
                )

            with self.assertRaises(RuntimeError):
                trainer._validate_trainable_param_dtypes(
                    _FakeModel(client_module.torch.float16),
                    use_fp16=True,
                    use_bf16=False,
                )

    def test_peft_mixed_precision_still_rejects_non_fp32_trainable_parameters(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            trainer = client_module.ClientTrainer(
                client_id=1,
                config=self._config(temp_dir, lora=True),
            )

            with self.assertRaises(RuntimeError):
                trainer._validate_trainable_param_dtypes(
                    _FakeModel(client_module.torch.float16),
                    use_fp16=True,
                    use_bf16=False,
                )

    def test_training_task_not_model_name_selects_causal_or_masked_model(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            causal_config = self._config(temp_dir, lora=False)
            causal_config.update(
                {
                    "model_name": "repository-name-containing-bert",
                    "training_task": "causal_lm",
                }
            )
            client_module.ClientTrainer(1, causal_config)._load_model_for_training(1)

            self.assertEqual(len(_FakeCausalAutoModel.calls), 1)
            self.assertEqual(_FakeMaskedAutoModel.calls, [])

            masked_config = self._config(temp_dir, lora=False)
            masked_config.update(
                {
                    "model_name": "repository-name-containing-gpt",
                    "training_task": "masked_lm",
                }
            )
            client_module.ClientTrainer(2, masked_config)._load_model_for_training(1)

            self.assertEqual(len(_FakeMaskedAutoModel.calls), 1)

    def test_unknown_training_task_is_rejected_before_model_loading(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config = self._config(temp_dir)
            config["training_task"] = "typo"
            with self.assertRaisesRegex(ValueError, "Unsupported training_task"):
                client_module.ClientTrainer(1, config)

    def test_failed_model_load_still_records_phase_duration(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            trainer = client_module.ClientTrainer(
                client_id=2,
                config=self._config(temp_dir),
            )

            def fail_load(round_num):
                raise OSError("checkpoint unavailable")

            trainer._load_model_for_training = fail_load
            with self.assertRaisesRegex(OSError, "checkpoint unavailable"):
                trainer.train(round_num=1, learning_rate=0.1)

            self.assertIn("model_load_seconds", trainer.last_training_metrics)
            self.assertGreaterEqual(
                trainer.last_training_metrics["model_load_seconds"], 0.0
            )


if __name__ == "__main__":
    unittest.main()
