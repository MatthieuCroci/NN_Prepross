"""Independent feature-shift and finite-difference checks of real-Ry gradients."""
import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from warmstart.angle_study import objective as module
from warmstart.krylov_patch.backend import DynamicsEvaluator, thermal_targets


def ket(theta):
    result = np.ones(1)
    for angle in theta:
        result = np.kron(result, [np.cos(angle / 2), np.sin(angle / 2)])
    return result


def complex_fixture(n=5):
    rng = np.random.default_rng(2026111331)
    groups = []
    for interval, indices in [((1, 3), [0, 2]), ((0, 1), [1, 3])]:
        dimension = 2 ** (interval[1] - interval[0] + 1)
        raw = rng.normal(size=(2, dimension, dimension)) + 1j * rng.normal(size=(2, dimension, dimension))
        operators = (raw + raw.conj().swapaxes(-1, -2)) / 2
        groups.append({"interval": interval, "indices": np.asarray(indices), "operators": operators})
    return SimpleNamespace(n=n, observable_count=4, operator_groups=groups)


def independent_features(dynamics, theta):
    values = np.empty(dynamics.observable_count)
    for group in dynamics.operator_groups:
        a, b = group["interval"]
        state = ket(theta[a:b + 1])
        for index, operator in zip(group["indices"], group["operators"]):
            values[index] = np.vdot(state, operator @ state).real
    return values


class AngleObjectiveTests(unittest.TestCase):
    def setUp(self):
        self.dynamics = complex_fixture()
        self.theta = np.array([.2, -.6, .8, 1.1, -.9])
        self.target = np.array([.1, .3, -.2, .4])
        self.objective = module.ProductAngleObjective(self.dynamics, self.target)

    def test_complex_hermitian_features_and_exact_parameter_shift_jacobian(self):
        features, jacobian = self.objective.features_and_jacobian(self.theta)
        np.testing.assert_allclose(features, independent_features(self.dynamics, self.theta), atol=1e-12)
        expected = np.empty_like(jacobian)
        for site in range(5):
            shift = np.zeros(5)
            shift[site] = np.pi / 2
            expected[:, site] = (independent_features(self.dynamics, self.theta + shift)
                                - independent_features(self.dynamics, self.theta - shift)) / 2
        np.testing.assert_allclose(jacobian, expected, atol=2e-12, rtol=2e-12)
        for group in self.dynamics.operator_groups:
            outside = sorted(set(range(5)) - set(range(group["interval"][0], group["interval"][1] + 1)))
            np.testing.assert_array_equal(jacobian[np.ix_(group["indices"], outside)], 0.)

    def test_scalar_mse_gradient_matches_independent_finite_differences(self):
        value, gradient = self.objective.value_and_grad(self.theta)
        def independent_cost(theta):
            return np.mean((independent_features(self.dynamics, theta) - self.target) ** 2)
        self.assertAlmostEqual(value, independent_cost(self.theta), places=12)
        differences = np.empty(5)
        for site in range(5):
            shift = np.zeros(5)
            shift[site] = 1e-6
            differences[site] = (independent_cost(self.theta + shift) - independent_cost(self.theta - shift)) / 2e-6
        np.testing.assert_allclose(gradient, differences, atol=2e-8, rtol=2e-8)
        # A two-point feature parameter shift cannot simply be applied to
        # the squared cost: cos(theta)^2 supplies a concrete counterexample.
        dynamics = SimpleNamespace(n=1, observable_count=1, operator_groups=[
            {"interval": (0, 0), "indices": np.array([0]), "operators": np.array([np.diag([1., -1.])])}])
        objective = module.ProductAngleObjective(dynamics, [0.])
        angle = np.array([.37])
        _, analytic = objective.value_and_grad(angle)
        naive = (objective.value(angle + np.pi / 2) - objective.value(angle - np.pi / 2)) / 2
        self.assertAlmostEqual(analytic[0], -np.sin(.74), places=12)
        self.assertGreater(abs(analytic[0] - naive), .5)

    def test_periodicity_and_target_copy(self):
        value, gradient = self.objective.value_and_grad(self.theta)
        original_target = self.objective.target.copy()
        self.target[:] = 999
        np.testing.assert_array_equal(self.objective.target, original_target)
        self.assertFalse(self.objective.target.flags.writeable)
        for site in range(5):
            changed = self.theta.copy()
            changed[site] += 2 * np.pi
            shifted_value, shifted_gradient = self.objective.value_and_grad(changed)
            self.assertAlmostEqual(shifted_value, value, places=11)
            np.testing.assert_allclose(shifted_gradient, gradient, atol=2e-11, rtol=2e-11)

    def test_real_cached_features_match_frozen_dynamics_with_larger_target(self):
        fields = [.11, .19, .29]
        dynamics = DynamicsEvaluator(.6, fields, .75, buffer=0, tau=4.)
        target = thermal_targets(.6, fields, .75, buffer=2).target
        objective = module.ProductAngleObjective(dynamics, target)
        theta = np.array([.4, .7, 1.1])
        expected = dynamics.expectations(theta)
        features, jacobian = objective.features_and_jacobian(theta)
        np.testing.assert_allclose(features, expected, atol=1e-12, rtol=1e-12)
        self.assertAlmostEqual(objective.value(theta), np.mean((expected - target) ** 2), places=13)
        for site in range(3):
            shift = np.eye(3)[site] * np.pi / 2
            derivative = (dynamics.expectations(theta + shift) - dynamics.expectations(theta - shift)) / 2
            np.testing.assert_allclose(jacobian[:, site], derivative, atol=1e-12, rtol=1e-11)

    def test_large_chain_evaluation_uses_only_local_kets(self):
        z = np.diag([1., -1.])
        dynamics = SimpleNamespace(n=20, observable_count=2, operator_groups=[
            {"interval": (1, 2), "indices": np.array([0]), "operators": np.array([np.kron(z, z)])},
            {"interval": (18, 19), "indices": np.array([1]), "operators": np.array([np.kron(z, np.eye(2))])}])
        objective = module.ProductAngleObjective(dynamics, [0., 0.])
        original = module._local_product
        sizes = []
        def guarded(local, derivatives):
            sizes.append(len(local))
            self.assertLessEqual(len(local), 2)
            return original(local, derivatives)
        with patch.object(module, "_local_product", side_effect=guarded):
            features, jacobian = objective.features_and_jacobian(np.linspace(.1, .7, 20))
        self.assertEqual(sizes, [2, 2])
        self.assertEqual(jacobian.shape, (2, 20))
        self.assertTrue(np.isfinite(features).all())
        self.assertFalse(objective.diagnostics()["full_chain_ket_allocated"])
        self.assertEqual(objective.diagnostics()["largest_local_ket_dimension"], 4)

    def test_invalid_inputs_and_operator_layouts_are_rejected(self):
        for theta in (np.zeros(4), np.full(5, np.nan), np.ones(5, complex) * (1 + 1j)):
            with self.assertRaises(ValueError):
                self.objective.value_and_grad(theta)
        with self.assertRaises(ValueError):
            module.ProductAngleObjective(self.dynamics, [1, 2])
        duplicated = copy.deepcopy(self.dynamics)
        duplicated.operator_groups[1]["indices"][0] = 0
        with self.assertRaises(ValueError):
            module.ProductAngleObjective(duplicated, self.target)
        nonhermitian = copy.deepcopy(self.dynamics)
        nonhermitian.operator_groups[0]["operators"][0, 0, 0] += .1j
        with self.assertRaises(ValueError):
            module.ProductAngleObjective(nonhermitian, self.target)


if __name__ == "__main__":
    unittest.main()
