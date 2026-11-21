"""Circular two-output baseline behavior without reading project data."""

from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from warmstart.edge_bulk.interpolation import TwoAngleInterpolator


BOUNDS = {"hx_over_J": [0.2, 1.0], "hz_over_J": [0.1, 0.3], "beta_J": [0.75, 1.5]}
LOWER = np.array([0.2, 0.1, 0.75])
WIDTH = np.array([1.0, 0.3, 1.5]) - LOWER


def physical(unit_features):
    return LOWER + np.asarray(unit_features, dtype=float) * WIDTH


class TwoAngleInterpolationTests(unittest.TestCase):
    def setUp(self):
        self.features = physical([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
        self.angles = np.array([[0.1, 0.8], [0.2, 0.6], [-0.3, -0.1], [0.4, -0.2]])

    def test_training_points_reproduce_both_angles(self):
        for method, kernel in (("rbf", "thin_plate_spline"), ("rbf", "cubic"),
                               ("linear", "thin_plate_spline"), ("nearest", "thin_plate_spline")):
            with self.subTest(method=method, kernel=kernel):
                model = TwoAngleInterpolator(self.features, self.angles, BOUNDS, method=method, kernel=kernel)
                result = model.predict(self.features)
                self.assertEqual(result.shape, (4, 2))
                self.assertEqual(result.dtype, np.float64)
                np.testing.assert_allclose(result, self.angles, rtol=0, atol=2e-15)
                self.assertEqual(model.component_fallback_counts, {"edge": 0, "bulk": 0})
                self.assertEqual(model.fallback_count, 0)

    def test_components_are_separate_and_branch_cut_is_respected(self):
        angles = np.array([[np.pi - 0.1, 0.2], [-np.pi + 0.1, 0.6], [0.4, -0.2], [0.8, -0.4]])
        for method in ("rbf", "linear"):
            with self.subTest(method=method):
                model = TwoAngleInterpolator(self.features, angles, BOUNDS, method=method)
                result = model.predict(physical([[0.5, 0, 0]]))[0]
                self.assertAlmostEqual(abs(result[0]), np.pi, places=14)
                self.assertAlmostEqual(result[1], 0.4, places=14)
                self.assertTrue(np.all(result >= -np.pi))
                self.assertTrue(np.all(result < np.pi))

    def test_independent_full_rotations_leave_predictions_unchanged(self):
        shifts = 2 * np.pi * np.array([[1, -2], [3, 0], [-1, 2], [0, 4]])
        query = physical([[0.2, 0.2, 0.2], [0.3, 0.1, 0.4]])
        for method in ("rbf", "linear", "nearest"):
            with self.subTest(method=method):
                base = TwoAngleInterpolator(self.features, self.angles, BOUNDS, method=method)
                shifted = TwoAngleInterpolator(self.features, self.angles + shifts, BOUNDS, method=method)
                np.testing.assert_allclose(base.predict(query), shifted.predict(query), rtol=0, atol=4e-15)

    def test_component_fallback_counts_distinguish_one_and_two_components(self):
        angles = np.array([[0, 0.2], [np.pi, 0.4], [0.2, 0.6], [-0.3, 0.8]])
        model = TwoAngleInterpolator(self.features, angles, BOUNDS, method="linear")
        result = model.predict(physical([[0.5, 0, 0]]))
        self.assertEqual(model.component_fallback_counts, {"edge": 1, "bulk": 0})
        self.assertEqual(model.fallback_count, 1)
        self.assertAlmostEqual(result[0, 1], 0.3, places=14)
        # One row outside the convex hull causes two component fallbacks.
        result = model.predict(physical([[0.9, 0.1, 0.1]]))
        self.assertEqual(model.component_fallback_counts, {"edge": 1, "bulk": 1})
        self.assertEqual(model.fallback_count, 2)
        np.testing.assert_allclose(result[0], [-np.pi, 0.4], rtol=0, atol=1e-15)
        model.predict(self.features[:1])
        self.assertEqual(model.component_fallback_counts, {"edge": 0, "bulk": 0})
        self.assertEqual(model.fallback_count, 0)

    def test_nearest_returns_a_training_pair_without_fallbacks(self):
        model = TwoAngleInterpolator(self.features, self.angles, BOUNDS, method="nearest")
        result = model.predict(physical([[0.9, 0.1, 0.1]]))
        np.testing.assert_allclose(result[0], self.angles[1], rtol=0, atol=1e-15)
        self.assertEqual(model.fallback_count, 0)

    def test_fit_and_predict_use_only_supplied_arrays(self):
        with patch("builtins.open", side_effect=AssertionError("No file access is allowed")), \
                patch.object(Path, "read_text", side_effect=AssertionError("No metadata reads are allowed")), \
                patch("numpy.load", side_effect=AssertionError("No dataset reads are allowed")):
            model = TwoAngleInterpolator(self.features, self.angles, BOUNDS, kernel="cubic", smoothing=1e-4)
            result = model.predict(physical([[0.2, 0.2, 0.2]]))
        self.assertEqual(result.shape, (1, 2))
        self.assertTrue(np.isfinite(result).all())

    def test_training_inputs_are_copied(self):
        features = self.features.copy()
        angles = self.angles.copy()
        model = TwoAngleInterpolator(features, angles, BOUNDS)
        expected = model.predict(self.features)
        features[:] = np.nan
        angles[:] = np.nan
        np.testing.assert_array_equal(model.predict(self.features), expected)

    def test_bad_shapes_nonfinite_values_and_domain_are_rejected(self):
        cases = [(self.features, self.angles[:, 0]), (self.features, self.angles[:3]),
                 (self.features, self.angles.astype(complex)),
                 (self.features, np.full((4, 2), np.nan)),
                 (np.empty((0, 3)), np.empty((0, 2))),
                 (np.zeros((4, 2)), self.angles), (self.features - 10, self.angles)]
        for features, angles in cases:
            with self.subTest(features=features.shape, angles=angles.shape), self.assertRaises(ValueError):
                TwoAngleInterpolator(features, angles, BOUNDS)
        model = TwoAngleInterpolator(self.features, self.angles, BOUNDS)
        for query in (np.empty((0, 3)), np.zeros((1, 2)), np.full((1, 3), np.nan),
                      physical([[1.1, 0.5, 0.5]])):
            with self.subTest(query=query), self.assertRaises(ValueError):
                model.predict(query)


if __name__ == "__main__":
    unittest.main()
