"""Behavioral checks for circular interpolation; no dataset or simulator reads."""

from __future__ import annotations

import unittest

import numpy as np

from warmstart.interpolation import CircularInterpolator


BOUNDS = {"hx_over_J": [0.2, 1.0], "hz_over_J": [0.1, 0.3], "beta_J": [0.75, 1.5]}
LOWER = np.array([0.2, 0.1, 0.75])
WIDTH = np.array([1.0, 0.3, 1.5]) - LOWER


def physical(unit_features):
    return LOWER + np.asarray(unit_features, dtype=np.float64) * WIDTH


class CircularInterpolatorTests(unittest.TestCase):
    def setUp(self):
        self.features = physical([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
        self.angles = np.array([0.1, 0.2, -0.3, 0.4])

    def test_training_points_are_interpolated(self):
        for method, kernel in (("rbf", "thin_plate_spline"), ("rbf", "cubic"),
                               ("linear", "thin_plate_spline"), ("nearest", "thin_plate_spline")):
            with self.subTest(method=method, kernel=kernel):
                model = CircularInterpolator(self.features, self.angles, BOUNDS, method=method, kernel=kernel)
                result = model.predict(self.features)
                self.assertEqual(result.shape, (4,))
                self.assertEqual(result.dtype, np.float64)
                np.testing.assert_allclose(result, self.angles, rtol=0, atol=2e-15)
                self.assertEqual(model.fallback_count, 0)

    def test_periodic_embedding_interpolates_across_branch_cut(self):
        angles = np.array([np.pi - 0.1, -np.pi + 0.1, 0.2, -0.2])
        for method in ("rbf", "linear"):
            with self.subTest(method=method):
                model = CircularInterpolator(self.features, angles, BOUNDS, method=method)
                result = model.predict(physical([[0.5, 0, 0]]))[0]
                self.assertAlmostEqual(abs(result), np.pi, places=14)
                self.assertGreaterEqual(result, -np.pi)
                self.assertLess(result, np.pi)
                self.assertEqual(model.fallback_count, 0)

    def test_adding_full_rotations_does_not_change_predictions(self):
        query = physical([[0.2, 0.2, 0.2], [0.5, 0.1, 0.1]])
        for method in ("rbf", "linear", "nearest"):
            with self.subTest(method=method):
                ordinary = CircularInterpolator(self.features, self.angles, BOUNDS, method=method)
                shifted = CircularInterpolator(self.features, self.angles + 2 * np.pi * np.array([1, -2, 3, 0]),
                                               BOUNDS, method=method)
                np.testing.assert_allclose(ordinary.predict(query), shifted.predict(query), rtol=0, atol=3e-15)

    def test_linear_outside_hull_uses_nearest_and_count_resets(self):
        model = CircularInterpolator(self.features, self.angles, BOUNDS, method="linear")
        result = model.predict(physical([[0.9, 0.1, 0.1], [0.2, 0.2, 0.2]]))
        self.assertAlmostEqual(result[0], self.angles[1])
        self.assertEqual(model.fallback_count, 1)
        self.assertTrue(np.isfinite(result).all())
        model.predict(physical([[0.2, 0.2, 0.2]]))
        self.assertEqual(model.fallback_count, 0)

    def test_rbf_remains_global_within_declared_domain(self):
        model = CircularInterpolator(self.features, self.angles, BOUNDS)
        result = model.predict(physical([[0.9, 0.1, 0.1]]))
        self.assertTrue(np.isfinite(result).all())
        self.assertEqual(model.fallback_count, 0)

    def test_undefined_circular_direction_uses_nearest(self):
        angles = np.array([0, np.pi, 0.2, -0.2])
        for method in ("rbf", "linear"):
            with self.subTest(method=method):
                model = CircularInterpolator(self.features, angles, BOUNDS, method=method)
                result = model.predict(physical([[0.5, 0, 0]]))[0]
                self.assertEqual(model.fallback_count, 1)
                # Either endpoint is a valid nearest neighbor at this exact tie.
                self.assertLess(min(abs(result), abs(abs(result) - np.pi)), 1e-14)

    def test_nearest_uses_fixed_domain_metric(self):
        features = physical([[0, 0, 0], [1, 1, 0]])
        model = CircularInterpolator(features, [0.2, 0.8], BOUNDS, method="nearest")
        # In physical coordinates the first point is closer; in the fixed
        # normalized metric the second is closer because 0.4 + 0.9 > 1.
        result = model.predict(physical([[0.4, 0.9, 0]]))
        self.assertAlmostEqual(result[0], 0.8)
        self.assertEqual(model.fallback_count, 0)

    def test_single_training_point_supported_for_nearest(self):
        model = CircularInterpolator(self.features[:1], [2 * np.pi + 0.2], BOUNDS, method="nearest")
        np.testing.assert_allclose(model.predict(physical([[1, 1, 1]])), [0.2], rtol=0, atol=1e-15)

    def test_inputs_are_copied_and_readonly_arrays_work(self):
        features = self.features.copy()
        angles = self.angles.copy()
        features.flags.writeable = False
        angles.flags.writeable = False
        model = CircularInterpolator(features, angles, BOUNDS)
        expected = model.predict(features)
        features.flags.writeable = True
        angles.flags.writeable = True
        features[:] = np.nan
        angles[:] = np.nan
        np.testing.assert_array_equal(model.predict(self.features), expected)

    def test_invalid_training_arrays_rejected(self):
        cases = [
            (np.empty((0, 3)), np.empty(0)),
            (np.zeros((4, 2)), self.angles),
            (self.features, self.angles[:, None]),
            (self.features, self.angles[:3]),
            (self.features, [0.1, 0.2, np.inf, 0.4]),
            (self.features.astype(complex), self.angles),
            (self.features, self.angles.astype(complex)),
            (np.full((4, 3), np.nan), self.angles),
            (self.features - 10, self.angles),
            (np.repeat(self.features[:1], 4, axis=0), self.angles),
        ]
        for features, angles in cases:
            with self.subTest(features=features, angles=angles), self.assertRaises(ValueError):
                CircularInterpolator(features, angles, BOUNDS)

    def test_invalid_bounds_and_hyperparameters_rejected(self):
        for bounds in ({}, {**BOUNDS, "beta_J": [1.5, 0.75]}, {**BOUNDS, "beta_J": [0.75, np.inf]}):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                CircularInterpolator(self.features, self.angles, bounds)
        for kwargs in ({"method": "unknown"}, {"kernel": "unknown"}, {"smoothing": -1},
                       {"smoothing": np.inf}, {"smoothing": np.nan}, {"smoothing": [0]},
                       {"smoothing": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                CircularInterpolator(self.features, self.angles, BOUNDS, **kwargs)

    def test_invalid_query_arrays_rejected(self):
        model = CircularInterpolator(self.features, self.angles, BOUNDS)
        for query in (np.empty((0, 3)), np.zeros((2, 2)), np.full((2, 3), np.nan),
                      physical([[1.1, 0.5, 0.5]]), np.array([["a", "b", "c"]])):
            with self.subTest(query=query), self.assertRaises(ValueError):
                model.predict(query)

    def test_degenerate_geometry_does_not_silently_change_method(self):
        features = physical([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
        for method in ("rbf", "linear"):
            with self.subTest(method=method), self.assertRaisesRegex(ValueError, "affinely independent"):
                CircularInterpolator(features, self.angles, BOUNDS, method=method)


if __name__ == "__main__":
    unittest.main()
