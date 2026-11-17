import importlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np


def _load_evaluator_without_ml_dependencies():
    fake_pandas = types.ModuleType("pandas")
    fake_pandas.Series = object
    fake_pandas.DataFrame = object

    fake_torch = types.ModuleType("torch")

    class FakeCuda:
        available = False

        @classmethod
        def is_available(cls):
            return cls.available

        @staticmethod
        def empty_cache():
            return None

    fake_torch.cuda = FakeCuda
    fake_torch.float16 = "float16"
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.float32 = "float32"
    fake_torch.device = lambda value: value
    fake_torch.autocast_calls = []

    class _Context:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

    def autocast(**kwargs):
        fake_torch.autocast_calls.append(kwargs)
        return _Context()

    fake_torch.autocast = autocast
    fake_torch.no_grad = _Context

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = object
    fake_transformers.AutoModelForCausalLM = object
    fake_transformers.AutoModelForSequenceClassification = object

    fake_peft = types.ModuleType("peft")
    fake_peft.PeftModel = object

    fake_sklearn = types.ModuleType("sklearn")
    fake_metrics = types.ModuleType("sklearn.metrics")
    fake_metrics.f1_score = lambda labels, preds: 0.0
    fake_metrics.precision_score = lambda labels, preds, **kwargs: 0.0
    fake_metrics.recall_score = lambda labels, preds, **kwargs: 0.0
    fake_sklearn.metrics = fake_metrics

    fake_peft_utils = types.ModuleType("src.utils.peft_utils")
    fake_peft_utils.install_modules_to_save_dtype_bridges = lambda model: None

    replacements = {
        "pandas": fake_pandas,
        "torch": fake_torch,
        "transformers": fake_transformers,
        "peft": fake_peft,
        "sklearn": fake_sklearn,
        "sklearn.metrics": fake_metrics,
        "src.utils.peft_utils": fake_peft_utils,
    }
    sys.modules.pop("src.evaluation.evaluator", None)
    with patch.dict(sys.modules, replacements):
        module = importlib.import_module("src.evaluation.evaluator")
    module._fake_torch = fake_torch
    return module


evaluator_module = _load_evaluator_without_ml_dependencies()


def _bare_evaluator(**config):
    evaluator = object.__new__(evaluator_module.Evaluator)
    evaluator.config = {
        "training_task": "sequence_classification",
        "threshold_selection": "fpr_target",
        "calibration_source": "train_benign",
        "fpr_target": 0.1,
        "eval_torch_dtype": "float32",
        "eval_use_autocast": False,
        **config,
    }
    return evaluator


class EvaluatorGuardTests(unittest.TestCase):
    def test_unknown_scientific_modes_are_rejected(self):
        evaluator = _bare_evaluator(threshold_selection="fpr_targte")
        with self.assertRaisesRegex(ValueError, "threshold_selection"):
            evaluator._validate_evaluation_config()

        evaluator = _bare_evaluator(calibration_source="calibraton")
        with self.assertRaisesRegex(ValueError, "calibration_source"):
            evaluator._validate_evaluation_config()

        evaluator = _bare_evaluator(temporal_eval_mode="widnow")
        with self.assertRaisesRegex(ValueError, "temporal_eval_mode"):
            evaluator._validate_evaluation_config()

    def test_calibration_must_be_binary_benign_and_nonempty(self):
        with self.assertRaisesRegex(ValueError, "at least one row"):
            evaluator_module.Evaluator._benign_calibration_mask(
                [], source="train_benign"
            )
        with self.assertRaisesRegex(ValueError, "no benign rows"):
            evaluator_module.Evaluator._benign_calibration_mask(
                [1, 1], source="train_benign"
            )
        with self.assertRaisesRegex(ValueError, "benign rows only"):
            evaluator_module.Evaluator._benign_calibration_mask(
                [0, 1], source="calibration_benign"
            )

    def test_fpr_threshold_rejects_empty_and_honors_zero_target(self):
        evaluator = _bare_evaluator(fpr_target=0.0)
        with self.assertRaisesRegex(ValueError, "empty calibration"):
            evaluator._select_threshold_fpr_target([])

        scores = np.asarray([0.1, 0.5, 0.9])
        threshold = evaluator._select_threshold_fpr_target(scores)
        self.assertEqual(int(evaluator._predict_from_scores(scores, threshold).sum()), 0)

    def test_full_checkpoint_does_not_load_base_model_twice(self):
        calls = []

        class Factory:
            @classmethod
            def from_pretrained(cls, path, **kwargs):
                calls.append((path, kwargs))
                return types.SimpleNamespace(
                    config=types.SimpleNamespace(pad_token_id=None)
                )

        evaluator_module.AutoModelForSequenceClassification = Factory
        evaluator = _bare_evaluator(
            lora=False,
            model_name="base-model",
            num_labels=2,
        )
        evaluator._cached_tokenizer_pad_id = 7
        model = evaluator._load_model_from_path("checkpoint-path")

        self.assertEqual([call[0] for call in calls], ["checkpoint-path"])
        self.assertEqual(model.config.pad_token_id, 7)

    def test_autocast_is_off_for_float32_and_explicit_off(self):
        fake_torch = evaluator_module._fake_torch
        fake_torch.cuda.available = True
        fake_torch.autocast_calls.clear()
        try:
            evaluator = _bare_evaluator(
                eval_torch_dtype="float32", eval_use_autocast=True
            )
            with evaluator._autocast_context():
                pass
            self.assertEqual(fake_torch.autocast_calls, [])

            evaluator = _bare_evaluator(
                eval_torch_dtype="float16", eval_use_autocast=False
            )
            with evaluator._autocast_context():
                pass
            self.assertEqual(fake_torch.autocast_calls, [])

            evaluator = _bare_evaluator(
                eval_torch_dtype="float16", eval_use_autocast=True
            )
            with evaluator._autocast_context():
                pass
            self.assertEqual(fake_torch.autocast_calls[-1]["dtype"], "float16")
        finally:
            fake_torch.cuda.available = False

    def test_no_checkpoint_fails_before_loading_tokenizer_or_writing_csv(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            evaluator = _bare_evaluator(num_rounds=2)
            evaluator.results_dir = temp_dir
            evaluator.output_dir = temp_dir
            evaluator._build_tokenizer = Mock(
                side_effect=AssertionError("tokenizer should not load")
            )

            with self.assertRaisesRegex(FileNotFoundError, "No global-model checkpoint"):
                evaluator.evaluate()
            self.assertFalse(Path(temp_dir, "f1_scores_fpr_target.csv").exists())

    def test_named_run_gets_distinct_output_namespace(self):
        evaluator = _bare_evaluator(evaluation_run_name="strict-001")
        evaluator.output_dir = "/tmp/results"
        self.assertTrue(
            evaluator._output_csv_path("f1_scores").endswith(
                "f1_scores_fpr_target_strict-001.csv"
            )
        )


if __name__ == "__main__":
    unittest.main()
