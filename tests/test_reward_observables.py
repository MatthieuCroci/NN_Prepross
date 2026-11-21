"""Independent generator and partial-trace checks for exact reward features."""

import os
for _blas_variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_blas_variable] = "1"

import unittest

import numpy as np
from scipy.linalg import expm

from experiments.local_fields_feasibility import build_local_problem
from warmstart.physics import PAULI, product_density
from warmstart.reward_study.observables import ObservableEvaluator


def partial_trace_pair(rho, left, n=4):
    """Independent tensor-index partial trace retaining an adjacent pair."""
    retained = [left, left + 1]
    removed = [site for site in range(n) if site not in retained]
    permutation = retained + removed + [site + n for site in retained] + [site + n for site in removed]
    tensor = rho.reshape([2] * (2 * n)).transpose(permutation).reshape(4, 2 ** (n - 2), 4, 2 ** (n - 2))
    return np.trace(tensor, axis1=1, axis2=3)


class RewardObservableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.problems = [build_local_problem(.4, [.1, .15, .25, .3], .75),
                        build_local_problem(.8, [.1, .3, .1, .3], 1.5)]
        cls.times = np.array([0., .7, 5.3])
        cls.evaluators = [ObservableEvaluator(problem, cls.times) for problem in cls.problems]
        rng = np.random.default_rng(764)
        cls.rhos = np.array([product_density(rng.uniform(-np.pi, np.pi, (4, 2))) for _ in range(3)])

    def test_heisenberg_features_match_original_generator_for_two_cases(self):
        for problem, evaluator in zip(self.problems, self.evaluators):
            with self.subTest(hx=problem.hx, beta=problem.beta):
                observed = evaluator.expectations_batch(self.rhos)
                self.assertEqual(observed.shape, (3, 3, 39))
                self.assertEqual(observed.dtype, np.float64)
                self.assertEqual(evaluator.observable_names[0], "X[0]")
                self.assertEqual(evaluator.observable_names[12], "X[0]X[1]")
                self.assertEqual(evaluator.observable_names[-1], "Z[2]Z[3]")
                np.testing.assert_allclose(evaluator.operators[0], evaluator.base_operators, rtol=0, atol=3e-10)
                np.testing.assert_allclose(evaluator.operators, evaluator.operators.conj().swapaxes(-1, -2),
                                           rtol=0, atol=1e-14)
                for ti, elapsed in enumerate(self.times):
                    propagator = expm(elapsed * problem.liouvillian)
                    for bi, rho in enumerate(self.rhos):
                        energy_rho = problem.energy_vectors.conj().T @ rho @ problem.energy_vectors
                        energy_evolved = (propagator @ energy_rho.reshape(-1)).reshape(16, 16)
                        evolved = problem.energy_vectors @ energy_evolved @ problem.energy_vectors.conj().T
                        expected = np.array([np.trace(operator @ evolved).real for operator in evaluator.base_operators])
                        np.testing.assert_allclose(observed[bi, ti], expected, rtol=0, atol=3e-10)
                np.testing.assert_allclose(evaluator.expectations(self.rhos[0]), observed[0], rtol=0, atol=1e-14)
                np.testing.assert_allclose(evaluator.direct_expectations(self.rhos[0]), observed[0], rtol=0, atol=3e-10)
                np.testing.assert_allclose(evaluator.expectations(problem.gibbs),
                                           np.broadcast_to(evaluator.target, (3, 39)), rtol=0, atol=3e-10)
                self.assertGreater(evaluator.precompute_seconds, 0)

    def test_pair_distances_match_partial_traces_including_entangled_state(self):
        problem, evaluator = self.problems[1], self.evaluators[1]
        psi = np.zeros(16, dtype=complex)
        psi[0], psi[15] = 1 / np.sqrt(2), 1j / np.sqrt(2)
        entangled = np.outer(psi, psi.conj())
        rhos = np.concatenate([self.rhos, entangled[None]])
        distances = evaluator.block_distances(evaluator.expectations_batch(rhos))
        self.assertEqual(distances.shape, (4, 3, 3))
        for left in range(3):
            np.testing.assert_allclose(evaluator.target_blocks[left], partial_trace_pair(problem.gibbs, left),
                                       rtol=0, atol=1e-12)
        for ti, elapsed in enumerate(self.times):
            propagator = expm(elapsed * problem.liouvillian)
            for bi, rho in enumerate(rhos):
                energy_rho = problem.energy_vectors.conj().T @ rho @ problem.energy_vectors
                energy_evolved = (propagator @ energy_rho.reshape(-1)).reshape(16, 16)
                evolved = problem.energy_vectors @ energy_evolved @ problem.energy_vectors.conj().T
                for left in range(3):
                    delta = partial_trace_pair(evolved, left) - partial_trace_pair(problem.gibbs, left)
                    expected = np.abs(np.linalg.eigvalsh((delta + delta.conj().T) / 2)).sum() / 2
                    self.assertAlmostEqual(distances[bi, ti, left], expected, places=10)
        np.testing.assert_allclose(evaluator.block_distances(evaluator.expectations(problem.gibbs)), 0,
                                   rtol=0, atol=1e-10)

    def test_initial_derivatives_match_original_generator_and_stationary_gibbs(self):
        for problem, evaluator in zip(self.problems, self.evaluators):
            observed = evaluator.derivative_expectations_batch(self.rhos)
            self.assertEqual(observed.shape, (3, 39))
            for index, rho in enumerate(self.rhos):
                energy_rho = problem.energy_vectors.conj().T @ rho @ problem.energy_vectors
                energy_derivative = (problem.liouvillian @ energy_rho.reshape(-1)).reshape(16, 16)
                derivative = problem.energy_vectors @ energy_derivative @ problem.energy_vectors.conj().T
                expected = np.array([np.trace(operator @ derivative).real for operator in evaluator.base_operators])
                np.testing.assert_allclose(observed[index], expected, rtol=0, atol=3e-10)
            np.testing.assert_allclose(evaluator.derivative_expectations(self.rhos[0]), observed[0], rtol=0, atol=1e-14)
            np.testing.assert_allclose(evaluator.derivative_expectations(problem.gibbs), 0, rtol=0, atol=1e-10)

    def test_invalid_times_states_and_feature_shapes_are_rejected(self):
        problem, evaluator = self.problems[0], self.evaluators[0]
        for times in ([], [-1], [np.inf], [[1]], [1 + 0j]):
            with self.subTest(times=times), self.assertRaises(ValueError):
                ObservableEvaluator(problem, times)
        invalid = [np.zeros((16, 16)), np.eye(16), np.full((16, 16), np.nan), np.eye(4)]
        negative = np.eye(16) / 16
        negative[0, 0], negative[1, 1] = -.1, .225
        invalid.append(negative)
        for rho in invalid:
            with self.subTest(shape=rho.shape), self.assertRaises(ValueError):
                evaluator.expectations(rho)
        with self.assertRaises(ValueError):
            evaluator.expectations_batch(np.empty((0, 16, 16)))
        for features in (np.zeros((3, 38)), np.zeros((2, 39)), np.full((3, 39), np.nan)):
            with self.subTest(shape=features.shape), self.assertRaises(ValueError):
                evaluator.block_distances(features)


if __name__ == "__main__":
    unittest.main()
