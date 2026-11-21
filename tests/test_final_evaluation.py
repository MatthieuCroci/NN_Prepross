"""Numerical checks for the frozen test-comparison machinery."""
import json
import unittest
from pathlib import Path

import numpy as np

from warmstart.benchmark_test import paired_statistics, simple_evaluation
from warmstart.evaluate import CachedPhysicalEvaluator


class FinalComparisonTests(unittest.TestCase):
    def test_constant_paired_speedup_and_ties(self):
        groups = np.repeat(["a", "b", "c"], 4)
        times = np.arange(1, 13, dtype=float)
        result = paired_statistics(2 * times, times, groups, resamples=100)
        self.assertAlmostEqual(result["geometric_mean_speedup"], 2)
        np.testing.assert_allclose(result["exploratory_group_bootstrap_ci"], [2, 2])
        self.assertEqual(result["nn_faster"], 12)
        result = paired_statistics(times, times, groups, resamples=100)
        self.assertEqual(result["ties"], 12)
        self.assertEqual(result["nn_faster"], 0)

    def test_bootstrap_preserves_group_and_temperature_correlations(self):
        # Four temperatures in each of only two independent field groups.
        groups = np.repeat(["a", "b"], 4)
        result = paired_statistics(np.repeat([2.0, 8.0], 4), np.ones(8), groups)
        self.assertAlmostEqual(result["geometric_mean_speedup"], 4)
        np.testing.assert_allclose(result["exploratory_group_bootstrap_ci"], [2, 8])
        self.assertEqual(result["field_groups"], 2)

    def test_invalid_paired_data_rejected(self):
        for baseline, nn, groups in [([0, 1], [1, 1], ["a", "b"]),
                                     ([1, np.nan], [1, 1], ["a", "b"]),
                                     ([1, 1, 1], [1, 1, 1], ["a", "a", "b"])]:
            with self.assertRaises(ValueError):
                paired_statistics(baseline, nn, groups)

    def test_all_state_recipes_agree_with_direct_dynamics_and_serialize(self):
        root = Path(__file__).resolve().parents[1]
        config = json.loads((root / "configs/test_v1.json").read_text())
        physics = json.loads((root / "configs/pilot_v1.json").read_text())["physics"]
        features = np.array([[0.6, 0.2, 1.0]])
        evaluator = CachedPhysicalEvaluator(features, np.ones(1), physics)
        times, details, checks = simple_evaluation(features, evaluator, config, verify=True)
        self.assertEqual(set(times), set(config["simple_methods"]))
        self.assertEqual(len(checks), 8)
        self.assertTrue(all(check["valid"] for check in checks))
        self.assertAlmostEqual(times["zero"][0], evaluator.evaluate(np.array([0.0]))["times"][0])
        json.dumps(details, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
