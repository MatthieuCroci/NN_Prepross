"""Check the cached benchmark evaluator against the validated reference."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from run_benchmark import Evaluator, simple_states
from check_benchmark_robustness import mean_field_energy_grad
from warm_start import build_problem, product_density, trace_distance


class BenchmarkEvaluatorTests(unittest.TestCase):
    def test_mean_field_energy_and_gradient_against_full_hamiltonian(self):
        p = build_problem(n=3, hx=.9, hz=.2, beta=3.)
        theta = np.array([.3, .8, 1.1])
        energy, gradient = mean_field_energy_grad(p, theta)
        def exact_energy(values):
            rho = product_density(np.column_stack([values, np.zeros(3)]))
            return np.trace(p.hamiltonian @ rho).real
        self.assertAlmostEqual(energy, exact_energy(theta), places=13)
        step = 1e-6
        finite = [(exact_energy(theta+step*e)-exact_energy(theta-step*e))/(2*step)
                  for e in np.eye(3)]
        assert_allclose(gradient, finite, atol=1e-9)

    def test_cached_distances_and_hitting_times_match_reference(self):
        for beta in [1., 3.]:
            with self.subTest(beta=beta):
                p = build_problem(n=3, hx=.9, hz=.2, beta=beta)
                evaluator = Evaluator(p)
                rho = product_density([[.5, .3], [.8, -.5], [1.2, .1]])
                coeff = p.coefficients(rho)
                for time in [0, 1/p.gap]:
                    self.assertAlmostEqual(evaluator.distance(coeff, time),
                                           trace_distance(p.evolve(rho, time), p.gibbs), places=10)
                self.assertAlmostEqual(evaluator.hitting_time(rho), p.hitting_time(rho), places=7)
                self.assertEqual(evaluator.hitting_time(p.gibbs), 0.)

    def test_thermal_baseline_is_exact_for_one_site(self):
        p = build_problem(n=1, hx=.7, hz=.2, beta=1.3)
        states, _ = simple_states(p)
        assert_allclose(states["onsite_thermal"], p.gibbs, atol=1e-13)
        p = build_problem(n=3)
        states, _ = simple_states(p)
        for name, rho in states.items():
            with self.subTest(name=name):
                self.assertAlmostEqual(np.trace(rho).real, 1., places=13)
                self.assertGreater(np.linalg.eigvalsh(rho).min(), -1e-13)


if __name__ == "__main__":
    unittest.main()
