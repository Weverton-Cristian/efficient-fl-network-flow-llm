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


class _FakeTokenizer:
    pad_token = "<pad>"
    eos_token = "<eos>"
    unk_token = "<unk>"
    pad_token_id = 0


class _FakeModel:
    def __init__(self):
        self.config = types.SimpleNamespace(pad_token_id=None)
        self.saved_paths = []

    def named_modules(self):
        return []

    def save_pretrained(self, path):
        self.saved_paths.append(path)

    def print_trainable_parameters(self):
        return None


class _FakeAutoModel:
    calls = []

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        cls.calls.append((args, kwargs))
        return _FakeModel()


class _FakeCausalAutoModel(_FakeAutoModel):
    calls = []


class _FakeMaskedAutoModel(_FakeAutoModel):
    calls = []


class _FakeSequenceAutoModel(_FakeAutoModel):
    calls = []


def _load_model_loader_without_ml_dependencies():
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

    fake_peft = types.ModuleType("peft")
    fake_peft.LoraConfig = lambda **kwargs: types.SimpleNamespace(**kwargs)
    fake_peft.TaskType = types.SimpleNamespace(
        SEQ_CLS="SEQ_CLS",
        CAUSAL_LM="CAUSAL_LM",
        FEATURE_EXTRACTION="FEATURE_EXTRACTION",
    )
    fake_peft.get_peft_model = lambda model, config: model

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
        "peft": fake_peft,
        "src.utils.hf": fake_hf,
        "src.utils.peft_utils": fake_peft_utils,
    }
    module_path = (
        Path(__file__).resolve().parents[1] / "src" / "models" / "model_loader.py"
    )
    module_name = "_model_loader_config_under_test"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        with patch.dict(sys.modules, replacements):
            spec.loader.exec_module(module)
    finally:
        sys.modules.pop(module_name, None)
    return module


model_loader = _load_model_loader_without_ml_dependencies()


class ModelLoaderTaskTests(unittest.TestCase):
    def setUp(self):
        for model_class in (
            _FakeCausalAutoModel,
            _FakeMaskedAutoModel,
            _FakeSequenceAutoModel,
        ):
            model_class.calls = []

    @staticmethod
    def _config(temp_dir, training_task, model_name):
        return {
            "model_name": model_name,
            "training_task": training_task,
            "lora": False,
            "results_path": temp_dir,
            "simulation_name": "test",
        }

    def test_explicit_task_selects_model_independently_of_repository_name(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model_loader.initialize_global_model(
                self._config(
                    temp_dir,
                    training_task="causal_lm",
                    model_name="repository-name-containing-bert",
                )
            )
            self.assertEqual(len(_FakeCausalAutoModel.calls), 1)
            self.assertEqual(_FakeMaskedAutoModel.calls, [])

            model_loader.initialize_global_model(
                self._config(
                    temp_dir,
                    training_task="masked_lm",
                    model_name="repository-name-containing-gpt",
                )
            )
            self.assertEqual(len(_FakeMaskedAutoModel.calls), 1)

    def test_masked_lm_uses_generic_peft_task_type(self):
        self.assertEqual(
            model_loader._get_peft_task_type("masked_lm"),
            "FEATURE_EXTRACTION",
        )

    def test_unknown_training_task_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsupported training_task"):
            model_loader._get_training_task({"training_task": "typo"})


if __name__ == "__main__":
    unittest.main()
