import copy
import unittest
import warnings

import yaml

from src.config_validation import ConfigValidationError, validate_config


class ConfigValidationTests(unittest.TestCase):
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

    def test_repository_configuration_is_valid(self):
        validated = self.validate()
        self.assertEqual(validated["dataset_name"], "wifi")

    def test_unknown_scientific_modes_are_rejected(self):
        invalid = (
            ("wifi_split_strategy", "balnced_binary"),
            ("client_selection_strategy", "randomish"),
            ("threshold_selection", "fpr_targte"),
            ("calibration_source", "calibraton_benign"),
            ("training_task", "classifier"),
            ("training_task", "masked_lm"),
        )
        for key, value in invalid:
            with self.subTest(key=key):
                with self.assertRaises(ConfigValidationError):
                    self.validate(**{key: value})

    def test_raw_csv_sha256_must_be_a_full_hex_digest(self):
        for value in ("too-short", "g" * 64, "0" * 63):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ConfigValidationError, "raw_csv_sha256"):
                    self.validate(raw_csv_sha256=value)

    def test_round_robin_must_be_able_to_cover_every_client(self):
        with self.assertRaisesRegex(ConfigValidationError, "cannot cover every client"):
            self.validate(
                client_selection_strategy="round_robin",
                num_rounds=1,
                num_clients=10,
                client_frac=0.2,
            )

    def test_simulation_name_cannot_escape_results_directory(self):
        with self.assertRaisesRegex(ConfigValidationError, "path separators"):
            self.validate(simulation_name="../other-run")


if __name__ == "__main__":
    unittest.main()
