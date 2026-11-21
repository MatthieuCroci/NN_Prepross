"""Physical checks of fixed comparison recipes, without held-out performance."""

import unittest

import numpy as np
from scipy.linalg import expm

from warmstart.comparison_states import make_simple_states
from warmstart.physics import PAULI, product_density, site_operator


class ComparisonStateTests(unittest.TestCase):
    def test_all_recipes_are_physical_and_preparation_metadata_matches(self):
        states = make_simple_states([0.6, 0.2, 1.0])
        expected = {"zero", "plus", "one", "field_aligned", "maximally_mixed",
                    "onsite_thermal", "balanced_zeros_ones", "interacting_meanfield"}
        self.assertEqual(set(states), expected)
        for name, record in states.items():
            rho = record["rho"]
            with self.subTest(name=name):
                self.assertEqual(rho.shape, (8, 8))
                np.testing.assert_allclose(rho, rho.conj().T, atol=1e-13)
                self.assertAlmostEqual(float(np.trace(rho).real), 1.0, places=12)
                self.assertGreaterEqual(np.linalg.eigvalsh(rho).min(), -1e-12)
                if record["category"] == "pure":
                    np.testing.assert_allclose(rho @ rho, rho, atol=1e-12)
                    np.testing.assert_allclose(product_density(record["angles"]), rho, atol=1e-13)
        balanced = states["balanced_zeros_ones"]["rho"]
        self.assertAlmostEqual(float(np.trace(balanced @ balanced).real), 0.5, places=12)
        self.assertLess(abs(balanced[0, -1]), 1e-12)  # Mixture, not a GHZ state.
        self.assertFalse(states["interacting_meanfield"]["within_shared_ry_ansatz"])
        self.assertFalse(states["interacting_meanfield"]["details"]["relaxation_time_objective_used"])

    def test_field_alignment_sign_and_exact_single_site_thermal_state(self):
        hx, hz, beta = 0.6, -0.4, 1.1
        states = make_simple_states([hx, hz, beta], n=1)
        hamiltonian = -hx * PAULI["x"] - hz * PAULI["z"]
        field_norm = np.hypot(hx, hz)
        ground = states["field_aligned"]["rho"]
        self.assertAlmostEqual(float(np.trace(ground @ hamiltonian).real), -field_norm, places=12)
        self.assertAlmostEqual(float(np.trace(ground @ PAULI["x"]).real), hx / field_norm, places=12)
        self.assertAlmostEqual(float(np.trace(ground @ PAULI["z"]).real), hz / field_norm, places=12)
        exact = expm(-beta * hamiltonian)
        exact /= np.trace(exact)
        np.testing.assert_allclose(states["onsite_thermal"]["rho"], exact, atol=1e-13)
        zero_field = make_simple_states([0.0, 0.0, 1.0], n=1)
        np.testing.assert_allclose(zero_field["onsite_thermal"]["rho"], np.eye(2) / 2, atol=1e-13)

    def test_mean_field_energy_matches_full_hamiltonian_and_is_reproducible(self):
        n, hx, hz = 3, 0.6, 0.2
        states = make_simple_states([hx, hz, 1.0], n=n, meanfield_seed=20261114)
        hamiltonian = np.zeros((2 ** n, 2 ** n), dtype=complex)
        for i in range(n):
            hamiltonian -= hx * site_operator("x", i, n) + hz * site_operator("z", i, n)
            if i + 1 < n:
                hamiltonian -= site_operator("z", i, n) @ site_operator("z", i + 1, n)
        meanfield = states["interacting_meanfield"]
        details = meanfield["details"]
        self.assertEqual(len(details["runs"]), 7)
        self.assertTrue(details["at_least_one_optimizer_converged"])
        self.assertAlmostEqual(float(np.trace(meanfield["rho"] @ hamiltonian).real),
                               details["energy"], places=12)
        for run in details["runs"]:
            angles = np.column_stack([run["angles"], np.zeros(n)])
            actual = float(np.trace(product_density(angles) @ hamiltonian).real)
            self.assertAlmostEqual(actual, run["energy"], places=12)
            self.assertLessEqual(run["energy"], run["initial_energy"] + 1e-12)
        for baseline in ["zero", "one", "plus", "field_aligned"]:
            energy = float(np.trace(states[baseline]["rho"] @ hamiltonian).real)
            self.assertLessEqual(details["energy"], energy + 1e-12)
        repeated = make_simple_states([hx, hz, 1.0], n=n, meanfield_seed=20261114)
        np.testing.assert_allclose(repeated["interacting_meanfield"]["rho"], meanfield["rho"], atol=1e-13)

    def test_invalid_inputs_rejected_before_state_generation(self):
        for features in [[0.6, 0.2], [[0.6, 0.2, 1.0]], [0.6, np.nan, 1.0],
                         [0.6, 0.2, 0.0], [0.6, 0.2, -1.0], [0.6j, 0.2, 1.0]]:
            with self.subTest(features=features), self.assertRaises(ValueError):
                make_simple_states(features)
        for n in [0, 6, 3.0, True]:
            with self.subTest(n=n), self.assertRaises(ValueError):
                make_simple_states([0.6, 0.2, 1.0], n=n)
        for seed in [-1, 0.5, True]:
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                make_simple_states([0.6, 0.2, 1.0], meanfield_seed=seed)


if __name__ == "__main__":
    unittest.main()
