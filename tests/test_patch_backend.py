"""Independent exact checks of the buffered finite-patch approximation.

These checks establish small-system correctness and local allocation, not
accuracy of finite buffers on long chains or global Gibbs convergence.
"""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import unittest
from unittest.mock import patch

import numpy as np
from scipy.linalg import expm

from experiments.local_fields_feasibility import build_local_problem
from warmstart.physics import product_density
from warmstart.patch_study import backend


PAULIS = {"x": np.array([[0, 1], [1, 0]], complex),
          "y": np.array([[0, -1j], [1j, 0]], complex),
          "z": np.diag([1, -1]).astype(complex)}


def tensor_operator(n, specification):
    specification = dict(specification)
    answer = np.ones((1, 1), complex)
    for site in range(n):
        answer = np.kron(answer, PAULIS[specification[site]] if site in specification else np.eye(2))
    return answer


def default_specs(n):
    return [((site, axis),) for site in range(n) for axis in "xyz"] + [
        ((site, first), (site + 1, second))
        for site in range(n - 1) for first in "xyz" for second in "xyz"]


def direct_state(problem, theta, phases, elapsed):
    rho = product_density(np.column_stack([theta, phases]))
    energy = problem.energy_vectors.conj().T @ rho @ problem.energy_vectors
    evolved = (expm(elapsed * problem.liouvillian) @ energy.reshape(-1)).reshape(rho.shape)
    return problem.energy_vectors @ evolved @ problem.energy_vectors.conj().T


class PatchBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hx, cls.hz, cls.beta = 0.6, np.array([0.11, 0.17, 0.24, 0.29]), 0.75
        cls.old = build_local_problem(cls.hx, cls.hz, cls.beta)
        cls.new = backend.build_problem(cls.hx, cls.hz, cls.beta)
        cls.full = backend.PatchObservableEvaluator(cls.hx, cls.hz, beta=cls.beta, buffer=None, tau=4.)
        cls.theta = np.array([[0.3, 0.8, 1.1, -0.2], [1.7, -0.4, 2.1, 0.7]])
        cls.phases = np.array([[0.2, -0.3, 0.7, 1.4], [-0.5, 1.1, -0.8, 0.4]])

    def test_per_site_generator_has_exact_old_nfold_rate_and_same_gibbs_state(self):
        old, new = self.old, self.new
        np.testing.assert_allclose(new.hamiltonian, old.hamiltonian, atol=1e-13, rtol=0)
        np.testing.assert_allclose(new.gibbs, old.gibbs, atol=1e-12, rtol=0)
        # Compare in the laboratory basis to avoid arbitrary eigenvector
        # phases changing the matrix representation of either generator.
        old_basis = np.kron(old.energy_vectors, old.energy_vectors.conj())
        new_basis = np.kron(new.energy_vectors, new.energy_vectors.conj())
        old_lab = old_basis @ old.liouvillian @ old_basis.conj().T
        new_lab = new_basis @ new.liouvillian @ new_basis.conj().T
        np.testing.assert_allclose(new_lab, 4 * old_lab, atol=2e-12, rtol=2e-12)
        np.testing.assert_allclose(new.decay_rates, 4 * old.decay_rates, atol=2e-12, rtol=2e-12)
        self.assertLess(np.linalg.norm(new.liouvillian @ np.diag(new.gibbs_eigenvalues).reshape(-1)), 1e-11)

    def test_full_patch_matches_original_generator_for_complex_products_and_y(self):
        operators = np.array([tensor_operator(4, spec) for spec in default_specs(4)])
        expected = []
        for theta, phase in zip(self.theta, self.phases):
            # tau=4 in the site-rate convention is exactly old t=16.
            state = direct_state(self.old, theta, phase, 16.)
            expected.append(np.einsum("mij,ji->m", operators, state).real)
        actual = self.full.expectations_batch(self.theta, phases=self.phases)
        np.testing.assert_allclose(actual, expected, atol=2e-10, rtol=2e-10)
        np.testing.assert_allclose(self.full.target, np.einsum("mij,ji->m", operators, self.old.gibbs).real,
                                   atol=2e-11, rtol=2e-11)
        for index in range(2):
            np.testing.assert_allclose(self.full.expectations(self.theta[index], phases=self.phases[index]),
                                       actual[index], atol=1e-12, rtol=1e-12)
        expected_reward = np.mean((np.asarray(expected) - self.full.target) ** 2, axis=1)
        np.testing.assert_allclose(self.full.reward_batch(self.theta, phases=self.phases), expected_reward,
                                   atol=1e-12, rtol=1e-10)

    def test_tau_zero_reproduces_analytic_product_pauli_moments(self):
        zero = backend.PatchObservableEvaluator(self.hx, self.hz, beta=self.beta, buffer=0, tau=0.)
        bloch = np.stack([np.sin(self.theta) * np.cos(self.phases),
                          np.sin(self.theta) * np.sin(self.phases), np.cos(self.theta)], axis=-1)
        expected = np.concatenate([bloch.reshape(2, 12), *[
            np.einsum("bi,bj->bij", bloch[:, site], bloch[:, site + 1]).reshape(2, 9)
            for site in range(3)]], axis=1)
        np.testing.assert_allclose(zero.expectations_batch(self.theta, phases=self.phases), expected,
                                   atol=2e-11, rtol=2e-11)
        self.assertGreater(np.max(np.abs(expected[:, [1, 4, 7, 10]])), 0.2)

    def test_patch_uses_restricted_fields_and_only_local_initial_state(self):
        fields = np.array([0.1, 0.13, 0.19, 0.27, 0.3])
        evaluator = backend.PatchObservableEvaluator(0.7, fields, beta=0.75, buffer=1, tau=0.9,
                                                     specs=[((2, "y"),)])
        self.assertEqual(tuple(evaluator.observable_intervals), ((1, 3),))
        theta = np.array([0.4, -0.3, 1.2, 0.7, 2.1])
        phase = np.array([0.2, 0.5, -0.7, 1.1, -0.2])
        local = backend.build_problem(0.7, fields[1:4], beta=0.75)
        state = direct_state(local, theta[1:4], phase[1:4], 0.9)
        observable = tensor_operator(3, [(1, "y")])
        expected = np.trace(observable @ state).real
        self.assertAlmostEqual(evaluator.expectations(theta, phases=phase)[0], expected, places=10)
        self.assertAlmostEqual(evaluator.target[0], np.trace(observable @ local.gibbs).real, places=11)
        changed, changed_phases = theta.copy(), phase.copy()
        changed[[0, 4]] += 1.3
        changed_phases[[0, 4]] -= 0.8
        np.testing.assert_allclose(evaluator.expectations(changed, phases=changed_phases),
                                   evaluator.expectations(theta, phases=phase), atol=1e-13, rtol=0)

    def test_supports_grow_monotonically_and_covering_buffer_equals_full(self):
        evaluators = [backend.PatchObservableEvaluator(self.hx, self.hz, beta=self.beta, buffer=b, tau=4.)
                      for b in (0, 1, 4)]
        specs = default_specs(4)
        for index, spec in enumerate(specs):
            support = [site for site, _ in spec]
            previous = set()
            for buffer, evaluator in zip((0, 1, 4), evaluators):
                left, right = evaluator.observable_intervals[index]
                self.assertEqual((left, right), (max(0, min(support) - buffer), min(3, max(support) + buffer)))
                current = set(range(left, right + 1))
                self.assertTrue(previous <= current)
                previous = current
        np.testing.assert_allclose(evaluators[-1].expectations_batch(self.theta, phases=self.phases),
                                   self.full.expectations_batch(self.theta, phases=self.phases), atol=2e-11, rtol=2e-11)
        np.testing.assert_allclose(evaluators[-1].target, self.full.target, atol=2e-11, rtol=2e-11)

    def test_n20_builds_only_local_patches_and_never_a_full_chain_oracle(self):
        original_builder = backend.build_problem
        original_outer, original_kron = np.outer, np.kron
        built_sizes = []

        def guarded_builder(hx, hz_sites, *args, **kwargs):
            size = len(hz_sites)
            self.assertLessEqual(size, 4, "A buffer-one single/pair observable must use at most four sites")
            built_sizes.append(size)
            return original_builder(hx, hz_sites, *args, **kwargs)

        def bounded_outer(first, second, *args, **kwargs):
            self.assertLessEqual(np.size(first) * np.size(second), 256 ** 2,
                                 "A full-chain density matrix must never be allocated")
            return original_outer(first, second, *args, **kwargs)

        def bounded_kron(first, second, *args, **kwargs):
            a, b = np.atleast_1d(first), np.atleast_1d(second)
            rank = max(a.ndim, b.ndim)
            shape_a = (1,) * (rank - a.ndim) + a.shape
            shape_b = (1,) * (rank - b.ndim) + b.shape
            self.assertLessEqual(max(x * y for x, y in zip(shape_a, shape_b)), 256,
                                 "A global chain operator or state must never be constructed")
            return original_kron(first, second, *args, **kwargs)

        with patch.object(backend, "build_problem", side_effect=guarded_builder), \
                patch.object(np, "outer", side_effect=bounded_outer), \
                patch.object(np, "kron", side_effect=bounded_kron), \
                patch("warmstart.physics.build_problem", side_effect=AssertionError("Hidden full-chain physics oracle")), \
                patch("experiments.local_fields_feasibility.build_local_problem", side_effect=AssertionError("Hidden full-chain oracle")):
            evaluator = backend.PatchObservableEvaluator(0.6, np.linspace(0.1, 0.3, 20),
                                                         beta=0.75, buffer=1, tau=4.)
            actual = evaluator.expectations_batch(np.zeros((2, 20)), phases=np.zeros((2, 20)))
        self.assertTrue(built_sizes)
        self.assertEqual(actual.shape, (2, 3 * 20 + 9 * 19))
        self.assertEqual(evaluator.target.shape, (231,))
        self.assertTrue(np.isfinite(actual).all())
        self.assertTrue(np.isfinite(evaluator.target).all())
        self.assertEqual(len(built_sizes), len(evaluator.intervals))
        self.assertTrue(all(right - left + 1 <= 4 for left, right in evaluator.intervals))

    def test_interval_geometry_is_nested_for_large_chain_without_allocations(self):
        for n in (1, 4, 20, 1000):
            for support in ((0,), (n - 1,), (n // 2,)):
                previous = set()
                for buffer in (0, 1, 2, 4, None):
                    start, end = backend.patch_interval(n, support, buffer)
                    self.assertTrue(0 <= start <= end < n)
                    current = set(range(start, end + 1))
                    self.assertTrue(previous <= current)
                    self.assertTrue(set(support) <= current)
                    previous = current
        for n, support, buffer in ((0, (0,), 1), (4, (-1,), 1), (4, (4,), 1), (4, (1,), -1)):
            with self.subTest(n=n, support=support, buffer=buffer), self.assertRaises(ValueError):
                backend.patch_interval(n, support, buffer)

    def test_cached_factory_rejects_old_rate_and_reward_target_swap_is_explicit(self):
        with self.assertRaises(ValueError):
            backend.PatchObservableEvaluator(self.hx, self.hz, beta=self.beta, buffer=None,
                                              problem_factory=lambda start, end: self.old)
        changed_target = self.full.target + 0.01
        moments = self.full.expectations_batch(self.theta, phases=self.phases)
        expected = np.mean((moments - changed_target) ** 2, axis=1)
        np.testing.assert_allclose(self.full.reward_batch(self.theta, phases=self.phases, target=changed_target),
                                   expected, atol=1e-13, rtol=1e-12)
        for bad in (np.zeros(4), np.full(39, np.nan)):
            with self.assertRaises(ValueError):
                self.full.reward_batch(self.theta, target=bad)
        with self.assertRaises(ValueError):
            self.full.expectations_batch(self.theta, phases=np.zeros((2, 3)))
        with self.assertRaises(ValueError):
            self.full.expectations_batch(self.theta.astype(complex) + 1j)

    def test_impossible_full_chain_request_is_rejected_before_matrix_construction(self):
        with patch.object(backend, "build_problem", side_effect=AssertionError("Guard should reject before building")):
            with self.assertRaises(ValueError):
                backend.PatchObservableEvaluator(0.6, np.full(20, 0.2), beta=0.75, buffer=None)


if __name__ == "__main__":
    unittest.main()
