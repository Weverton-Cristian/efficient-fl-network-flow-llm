import copy
import unittest
import warnings

import yaml

from src.config_validation import ConfigValidationError, validate_config


class EvaluationConfigValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open("configs/config_wifi.yaml", encoding="utf-8") as handle:
            cls.base = yaml.safe_load(handle)

    def validate(self, **overrides):
        config = copy.deepcopy(self.base)
        config.update(overrides)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return validate_config(config)

    def test_temporal_and_dtype_fallback_typos_are_rejected(self):
        for key, value in (
            ("temporal_eval_mode", "widnow"),
            ("temporal_window_agg", "average"),
            ("eval_torch_dtype", "fp32ish"),
        ):
            with self.subTest(key=key):
                with self.assertRaises(ConfigValidationError):
                    self.validate(**{key: value})

    def test_benchmark_requires_timed_samples(self):
        with self.assertRaisesRegex(ConfigValidationError, "warmup"):
            self.validate(
                benchmark_inference=True,
                benchmark_rounds=[1],
                benchmark_num_samples=10,
                benchmark_warmup=10,
            )

    def test_evaluation_run_names_are_safe_and_unique(self):
        with self.assertRaisesRegex(ConfigValidationError, "Duplicate"):
            self.validate(
                evaluation_runs=[
                    {"name": "strict", "overrides": {}},
                    {"name": "strict", "overrides": {"fpr_target": 0.01}},
                ]
            )
        with self.assertRaisesRegex(ConfigValidationError, "evaluation_run_name"):
            self.validate(evaluation_run_name="../escape")

    def test_deprecated_threshold_alias_remains_compatible(self):
        config = copy.deepcopy(self.base)
        config.pop("threshold_selection")
        config["threshold_strategy"] = "fpr_target"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            validated = validate_config(config)
        self.assertEqual(validated["threshold_selection"], "fpr_target")


if __name__ == "__main__":
    unittest.main()
