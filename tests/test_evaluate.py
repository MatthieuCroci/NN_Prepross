"""Reference validation tests using synthetic parameters, never held-out data."""

import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from warmstart.evaluate import CachedPhysicalEvaluator
from warmstart.physics import build_problem


PHYSICS = json.loads((Path(__file__).parents[1] / "configs/pilot_v1.json").read_text())["physics"]
# Independently audited full-circle teacher example from the initial teacher
# implementation check. This synthetic instance is not read from any data split.
REFERENCE_FEATURES = np.array([[0.6, 0.2, 1.0]])
REFERENCE_THETA = 1.1169043474108307
REFERENCE_TIME = 10.052158531470027


class PhysicalEvaluatorTests(unittest.TestCase):
    def test_periodicity_teacher_ratio_and_problem_cache(self):
        features = np.repeat(REFERENCE_FEATURES, 2, axis=0)
        teachers = np.full(2, REFERENCE_TIME)
        with patch("warmstart.evaluate.build_problem", wraps=build_problem) as builder:
            evaluator = CachedPhysicalEvaluator(features, teachers, PHYSICS)
            self.assertEqual(builder.call_count, 1)
            metrics = evaluator.evaluate(np.array([REFERENCE_THETA, REFERENCE_THETA + 2 * np.pi]))
            again = evaluator.evaluate(np.array([REFERENCE_THETA - 2 * np.pi, REFERENCE_THETA]))
            self.assertEqual(builder.call_count, 1)
        np.testing.assert_allclose(metrics["times"], REFERENCE_TIME, atol=1e-7, rtol=1e-8)
        np.testing.assert_allclose(metrics["ratios"], 1.0, atol=1e-8, rtol=1e-8)
        np.testing.assert_allclose(metrics["times"], again["times"], atol=1e-8, rtol=1e-8)
        self.assertEqual(metrics["summary"]["count"], 2)
        for name in ["mean_ratio", "median_ratio", "p90_ratio", "max_ratio", "min_ratio"]:
            self.assertAlmostEqual(metrics["summary"][name], 1.0, places=7)
        json.dumps(metrics, allow_nan=False)

    def test_original_generator_verification_and_bad_time_detection(self):
        evaluator = CachedPhysicalEvaluator(REFERENCE_FEATURES, [REFERENCE_TIME], PHYSICS)
        audit = evaluator.verify_predictions([REFERENCE_THETA], indices=[0])
        self.assertTrue(audit["valid"], audit)
        self.assertLess(audit["max_trace_distance_residual"], 1e-8)
        self.assertLess(audit["max_direct_spectral_norm"], 1e-8)
        self.assertEqual(audit["rows"][0]["index"], 0)
        json.dumps(audit, allow_nan=False)
        # A verification that merely repeats the spectral calculation could miss
        # an incorrect reported hitting time. The independent distance catches it.
        with patch.object(evaluator.problems[0], "hitting_time", return_value=0.0):
            broken = evaluator.verify_predictions([REFERENCE_THETA])
        self.assertFalse(broken["valid"])
        self.assertGreater(broken["max_trace_distance_residual"], 0.01)

    def test_ratios_below_one_are_not_clipped(self):
        evaluator = CachedPhysicalEvaluator(REFERENCE_FEATURES, [2 * REFERENCE_TIME], PHYSICS)
        metrics = evaluator.evaluate([REFERENCE_THETA])
        self.assertAlmostEqual(metrics["ratios"][0], 0.5, places=7)

    def test_invalid_inputs_and_changed_sampler_are_rejected(self):
        invalid_pairs = [
            ([], []), ([0.6, 0.2, 1.0], [1.0]),
            ([[0.6, 0.2, np.nan]], [1.0]), ([[0.6, 0.2, 0.0]], [1.0]),
            (REFERENCE_FEATURES, [0.0]), (REFERENCE_FEATURES, [-1.0]),
            (REFERENCE_FEATURES, [np.inf]), (REFERENCE_FEATURES, [[1.0]]),
            (REFERENCE_FEATURES.astype(complex) + 1j, [1.0]),
        ]
        for features, times in invalid_pairs:
            with self.subTest(features=features, times=times), self.assertRaises(ValueError):
                CachedPhysicalEvaluator(features, times, PHYSICS)
        for key, value in [("sampler", "other"), ("filter_fhat", "other"),
                           ("proposal_normalization", "unnormalized"), ("training_n", 4),
                           ("trace_distance_epsilon", np.nan)]:
            config = dict(PHYSICS, **{key: value})
            with self.subTest(changed=key), self.assertRaises(ValueError):
                CachedPhysicalEvaluator(REFERENCE_FEATURES, [REFERENCE_TIME], config)
        evaluator = CachedPhysicalEvaluator(REFERENCE_FEATURES, [REFERENCE_TIME], PHYSICS)
        for angles in [[], [[0.0]], [np.nan], [1j]]:
            with self.subTest(angles=angles), self.assertRaises(ValueError):
                evaluator.evaluate(angles)
        for indices in [[], [-1], [1], [0.0], [True], [0, 0]]:
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                evaluator.verify_predictions([REFERENCE_THETA], indices=indices)


if __name__ == "__main__":
    unittest.main()
