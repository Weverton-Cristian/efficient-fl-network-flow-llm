import copy
import unittest

from scripts.evaluate_existing_experiment import apply_cli_overrides, build_parser


class EvaluationScriptTests(unittest.TestCase):
    def test_no_optional_flag_overwrites_base_configuration(self):
        base = {
            "threshold_selection": "f1_max",
            "fpr_target": 0.01,
            "benchmark_inference": True,
            "benchmark_rounds": [3],
            "benchmark_num_samples": 99,
            "benchmark_warmup": 4,
            "benchmark_batch_sizes": [7],
            "eval_use_autocast": True,
            "random_seed": 123,
        }
        original = copy.deepcopy(base)
        args = build_parser().parse_args([])

        updated = apply_cli_overrides(base, args)

        self.assertEqual(updated, original)
        self.assertEqual(base, original)

    def test_explicit_false_and_lists_are_applied(self):
        args = build_parser().parse_args(
            [
                "--no-benchmark_inference",
                "--benchmark_rounds",
                "1,3",
                "--no-eval_use_autocast",
                "--top_k_values",
                "1,5",
                "--seed",
                "9",
                "--evaluation_run_name",
                "latency-gpu0",
            ]
        )

        updated = apply_cli_overrides({}, args)

        self.assertIs(updated["benchmark_inference"], False)
        self.assertEqual(updated["benchmark_rounds"], [1, 3])
        self.assertIs(updated["eval_use_autocast"], False)
        self.assertEqual(updated["top_k_values"], [1, 5])
        self.assertEqual(updated["random_seed"], 9)
        self.assertEqual(updated["evaluation_run_name"], "latency-gpu0")


if __name__ == "__main__":
    unittest.main()
