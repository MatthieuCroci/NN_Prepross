"""Independent mathematical and numerical checks of genuine Lanczos evolution."""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"
import unittest
from unittest.mock import patch

import numpy as np
from scipy.linalg import expm
from warmstart.krylov_patch import backend
from warmstart.patch_study.backend import build_problem as dense_problem
from warmstart.physics import product_density
from tests.test_patch_backend import tensor_operator, default_specs


class KrylovBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hx, cls.hz, cls.beta = .6, np.array([.11, .19, .29]), .75
        cls.free = backend.build_problem(cls.hx, cls.hz, cls.beta)
        cls.dense = dense_problem(cls.hx, cls.hz, cls.beta)

    def test_matrix_free_action_matches_dense_gkls_and_is_complex_hermitian(self):
        p, d = self.free, self.dense
        transform = d.energy_vectors.conj().T @ p.energy_vectors
        rng = np.random.default_rng(76214)
        x = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
        y = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
        old_x = transform @ x @ transform.conj().T
        expected = transform.conj().T @ (d.liouvillian @ old_x.reshape(-1)).reshape(8, 8) @ transform
        np.testing.assert_allclose(p.liouvillian_action(x), expected, atol=2e-12, rtol=2e-12)
        ax, ay = p.parent_action(x), p.parent_action(y)
        self.assertLess(abs(np.vdot(x, ay) - np.vdot(ax, y)), 1e-10)
        self.assertGreaterEqual(np.vdot(x, ax).real, -1e-10)
        np.testing.assert_allclose(p.parent_action(2j * x - .7 * y), 2j * ax - .7 * ay, atol=1e-11)
        np.testing.assert_allclose(p.liouvillian_action(np.stack([x, y])),
                                   np.stack([p.liouvillian_action(x), p.liouvillian_action(y)]), atol=1e-12)
        self.assertLess(abs(np.trace(p.liouvillian_action(x))), 1e-11)
        self.assertLess(np.linalg.norm(p.liouvillian_action(np.diag(p.gibbs_eigenvalues))), 1e-12)
        self.assertFalse(hasattr(p, "liouvillian"))
        self.assertFalse(hasattr(p, "modes"))

    def test_full_patch_complex_product_features_match_original_exponential(self):
        evaluator = backend.DynamicsEvaluator(self.hx, self.hz, beta=self.beta, buffer=None, tau=4.)
        theta, phases = np.array([[.3, .8, 1.2], [1.1, -.5, 2.]]), np.array([[.2, .7, -.4], [-.3, 1.2, .5]])
        moments = np.array([tensor_operator(3, spec) for spec in default_specs(3)])
        d = self.dense
        energy_moments = d.energy_vectors.conj().T @ moments @ d.energy_vectors
        propagator = expm(4 * d.liouvillian)
        expected = []
        for angles, phi in zip(theta, phases):
            rho = product_density(np.column_stack([angles, phi]))
            energy = d.energy_vectors.conj().T @ rho @ d.energy_vectors
            evolved = (propagator @ energy.reshape(-1)).reshape(8, 8)
            expected.append(np.einsum("mij,ji->m", energy_moments, evolved).real)
        actual = evaluator.expectations_batch(theta, phases)
        np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=1e-9)
        for index, diagnostic in enumerate(evaluator.krylov_diagnostics):
            self.assertTrue(diagnostic["converged"])
            self.assertLessEqual(diagnostic["physical_error_bound_estimate"], diagnostic["physical_tolerance"])
            self.assertLessEqual(np.max(np.abs(actual[:, index] - np.asarray(expected)[:, index])),
                                 diagnostic["physical_error_bound_estimate"] + 2e-11)

    def test_weighted_error_bound_includes_conditioning_and_recurrence_defect(self):
        # A less well-conditioned Gibbs state makes omission of S^-1 visible.
        free = backend.build_problem(.45, [.12, .21, .31], beta=2.)
        dense = dense_problem(.45, [.12, .21, .31], beta=2.)
        rng = np.random.default_rng(671)
        raw = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
        observable = (raw + raw.conj().T) / 2
        transformed = dense.energy_vectors.conj().T @ free.energy_vectors
        dense_observable = transformed @ observable @ transformed.conj().T
        expected = (expm(1.3 * dense.liouvillian.conj().T) @ dense_observable.reshape(-1)).reshape(8, 8)
        expected = transformed.conj().T @ expected @ transformed
        result, diagnostic = backend.lanczos_evolve(free, observable, 1.3,
                                                   {"atol": 1e-7, "rtol": 1e-7, "check_every": 1})
        factor = np.linalg.norm(free.scale * observable) / np.sqrt(free.gibbs_eigenvalues.min())
        predicted = factor * (diagnostic["terminal_beta"] * diagnostic["residual_integral"]
                              + diagnostic["recurrence_defect_frobenius"] * 1.3
                              * np.exp(1.3 * max(0., -diagnostic["projected_min_eigenvalue"])))
        self.assertAlmostEqual(diagnostic["physical_error_bound_estimate"], predicted, places=13)
        error = np.linalg.norm(result - expected)
        self.assertLessEqual(error, predicted + 5e-11)
        self.assertLessEqual(predicted, diagnostic["physical_tolerance"])
        self.assertGreater(1 / np.sqrt(free.gibbs_eigenvalues.min()), 10)
        self.assertGreater(diagnostic["iterations"], 1)

    def test_identity_zero_time_and_zero_observable_are_fixed(self):
        identity, diagnostic = backend.lanczos_evolve(self.free, np.eye(8), 4.)
        np.testing.assert_allclose(identity, np.eye(8), atol=1e-11, rtol=0)
        self.assertTrue(diagnostic["converged"])
        zero, info = backend.lanczos_evolve(self.free, np.zeros((8, 8)), 4.)
        np.testing.assert_array_equal(zero, np.zeros((8, 8)))
        self.assertEqual(info["action_count"], 0)
        observable = tensor_operator(3, [(1, "y")])
        initial, info = backend.lanczos_evolve(self.free, observable, 0.)
        np.testing.assert_array_equal(initial, observable)
        self.assertEqual(info["action_count"], 0)

    def test_basis_cap_fails_closed_and_nonhermitian_action_is_rejected(self):
        rng = np.random.default_rng(516)
        raw = rng.normal(size=(8, 8))
        observable = (raw + raw.T) / 2
        with self.assertRaises(backend.KrylovConvergenceError):
            backend.lanczos_evolve(self.free, observable, 4.,
                                   {"max_basis": 1, "min_basis": 1, "check_every": 1, "atol": 1e-14, "rtol": 0.})
        original = self.free.parent_action
        with patch.object(self.free, "parent_action", side_effect=lambda x: original(x) + 1j * x):
            with self.assertRaises(ArithmeticError):
                backend.lanczos_evolve(self.free, observable, 4.)

    def test_larger_thermal_target_is_independent_of_dynamic_sampler(self):
        fields = [.11, .17, .24, .29]
        dense = dense_problem(.6, fields, .75)
        operators = np.array([tensor_operator(4, spec) for spec in default_specs(4)])
        expected = np.einsum("mij,ji->m", operators, dense.gibbs).real
        with patch.object(backend, "build_problem", side_effect=AssertionError("Static target built sampler")):
            targets = backend.thermal_targets(.6, fields, .75, buffer=3)
        np.testing.assert_allclose(targets.target, expected, atol=2e-12, rtol=2e-12)
        self.assertTrue(targets.diagnostics()["thermal_only"])
        self.assertFalse(targets.diagnostics()["full_liouvillian_constructed"])
        self.assertEqual(targets.diagnostics()["full_chain_observable_fraction"], 1.)

    def test_n20_paths_only_build_requested_local_hilbert_matrices(self):
        fields = np.linspace(.1, .3, 20)
        specs = [((9, "y"),), ((9, "x"), (10, "z"))]
        original_thermal = backend._thermal_data
        dynamic_sizes, thermal_sizes = [], []

        def guarded_dynamic(hx, hz, beta, J, max_sites):
            self.assertLessEqual(len(hz), 4)
            dynamic_sizes.append(len(hz))
            return original_thermal(hx, hz, beta, J, max_sites)

        def guarded_thermal(hx, hz, beta, J, max_sites):
            self.assertLessEqual(len(hz), 8)
            thermal_sizes.append(len(hz))
            return original_thermal(hx, hz, beta, J, max_sites)

        with patch.object(backend, "_thermal_data", side_effect=guarded_dynamic), \
                patch("warmstart.patch_study.backend.build_problem", side_effect=AssertionError("Dense Liouvillian builder used")):
            evaluator = backend.DynamicsEvaluator(.6, fields, .75, buffer=1, specs=specs)
            values = evaluator.expectations_batch(np.zeros((2, 20)))
        with patch.object(backend, "_thermal_data", side_effect=guarded_thermal), \
                patch.object(backend, "build_problem", side_effect=AssertionError("Thermal path used generator")):
            target = backend.thermal_targets(.6, fields, .75, buffer=3, specs=specs)
        self.assertEqual(dynamic_sizes, [3, 4])
        self.assertEqual(thermal_sizes, [7, 8])
        self.assertEqual(values.shape, (2, 2))
        self.assertEqual(target.target.shape, (2,))
        self.assertFalse(evaluator.diagnostics()["full_liouvillian_constructed"])
        self.assertLessEqual(evaluator.diagnostics()["max_patch_size"], 4)


if __name__ == "__main__":
    unittest.main()
