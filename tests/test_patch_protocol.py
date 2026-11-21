"""Synthetic protocol checks; no production patch-study artifacts are read."""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy.linalg import expm

from warmstart.patch_study import backend, benchmark
from warmstart.physics import product_density
from warmstart.teacher import _Evaluator


CONFIG = json.loads((Path(__file__).parents[1] / "configs/patch_study_v1.json").read_text())


class PatchProtocolTests(unittest.TestCase):
    def test_fixed_design_separates_exact_audits_from_scaling_only_cases(self):
        design = benchmark.make_design(CONFIG)
        self.assertEqual(design, benchmark.make_design(copy.deepcopy(CONFIG)))
        self.assertEqual(len(design), 27)
        self.assertEqual(len(set(row["id"] for row in design)), 27)
        for n, expected in ((4, 12), (5, 8), (6, 4), (10, 1), (20, 1), (40, 1)):
            rows = [row for row in design if row["n"] == n]
            self.assertEqual(len(rows), expected)
            self.assertEqual(len(set(row["seed"] for row in rows)), expected)
            for row in rows:
                self.assertEqual(row["scope"], "exact_audit" if n <= 6 else "scaling_only")
                self.assertEqual(row["parameters"]["beta"], 0.75)
                self.assertEqual(len(row["parameters"]["hz_sites"]), n)
                self.assertTrue(0.2 <= row["parameters"]["hx"] <= 1.0)
                self.assertTrue(all(0.1 <= field <= 0.3 for field in row["parameters"]["hz_sites"]))

    def test_candidates_are_fixed_without_thermal_or_timing_oracles(self):
        for n in (4, 6, 20):
            parameters = {"hx": 0.6, "hz_sites": np.linspace(0.11, 0.29, n).tolist(), "beta": 0.75}
            with patch.object(benchmark, "build_problem", side_effect=AssertionError("Physics oracle used")), \
                    patch.object(benchmark.TruthEvaluator, "hitting_time", side_effect=AssertionError("Timing oracle used")), \
                    patch.object(benchmark, "PatchObservableEvaluator", side_effect=AssertionError("Thermal oracle used")):
                first = benchmark.make_candidates(parameters, 123456)
                again = benchmark.make_candidates(parameters, 123456)
                changed_beta = benchmark.make_candidates(dict(parameters, beta=1.5), 123456)
            self.assertEqual(first["theta"].shape, (128, n))
            self.assertTrue(np.isfinite(first["theta"]).all())
            np.testing.assert_array_equal(first["theta"], again["theta"])
            np.testing.assert_array_equal(first["theta"], changed_beta["theta"])
            np.testing.assert_allclose(first["theta"][3], np.arctan2(parameters["hx"], parameters["hz_sites"]), atol=1e-13)
            self.assertFalse(first["metadata"]["global_optimum_certified"])
            self.assertFalse(first["metadata"]["beta_used"])

    def test_reward_ranking_uses_no_true_times_and_has_correct_inversions(self):
        config = dict(CONFIG, top_count=2)
        exact, approximate = np.array([0.1, 0.3, 0.2, 0.4]), np.array([0.4, 0.1, 0.3, 0.2])
        truth = np.array([10., 1., 5., 2.])
        result = benchmark.compare_rewards(exact, approximate, truth, config)
        self.assertEqual(result["selected_index"], 1)
        self.assertEqual(result["exact_reward_winner_index"], 0)
        self.assertAlmostEqual(result["spearman"], -0.8)
        self.assertAlmostEqual(result["kendall"], -2 / 3)
        self.assertEqual(result["pairwise_inversion_count"], 5)
        self.assertEqual(result["pairwise_comparable_count"], 6)
        self.assertEqual(result["top_overlap"], 0.0)
        self.assertAlmostEqual(result["selected_exact_reward_ratio"], 3.0)
        self.assertAlmostEqual(result["selected_exact_reward_excess"], 0.2)
        self.assertAlmostEqual(result["true_time_over_exact_reward_winner"], 0.1)
        self.assertAlmostEqual(result["reward_max_abs_error_eta_pool"], 0.3)
        self.assertTrue(result["finite_pool_2eta_bound_valid"])
        self.assertFalse(result["global_optimum_certified"])
        changed = benchmark.compare_rewards(exact, approximate, truth[::-1], config)
        for key in ("selected_index", "exact_reward_winner_index", "spearman", "kendall", "top_overlap", "selected_exact_reward_excess"):
            self.assertEqual(result[key], changed[key])
        json.dumps(result, allow_nan=False)

    def test_ties_and_zero_reference_rewards_do_not_create_false_precision(self):
        exact = np.array([0., .1, .2, .3])
        truth = np.array([2., 3., 4., 5.])
        result = benchmark.compare_rewards(exact, [.2, 0., .1, .3], truth, CONFIG)
        self.assertIsNone(result["selected_exact_reward_ratio"])
        self.assertFalse(result["reward_ratio_resolved"])
        self.assertAlmostEqual(result["selected_exact_reward_excess"], 0.1)
        ties = benchmark.compare_rewards(exact, np.zeros(4), truth, CONFIG)
        self.assertEqual(ties["selected_index"], 0)
        self.assertFalse(ties["correlation_resolved"])
        self.assertIsNone(ties["spearman"])
        self.assertIsNone(ties["kendall"])
        self.assertIsNone(ties["pairwise_inversion_fraction"])
        self.assertEqual(ties["approximate_tie_fraction_among_exact_nonties"], 1.0)
        json.dumps(ties, allow_nan=False)
        for arguments in (([], [], []), ([0, .1, .2, .3], [0, 1, np.nan, 3], truth),
                          (exact, exact, [1, 2, 0, 4])):
            with self.assertRaises(ValueError):
                benchmark.compare_rewards(*arguments, CONFIG)

    def test_error_decomposition_exposes_cancellation_between_dynamics_and_target(self):
        exact = np.array([[.2, .4], [.6, .8]])
        target = np.array([.1, .2])
        result = benchmark.feature_errors(exact, target, exact + .05, target + .05)
        self.assertAlmostEqual(result["features"]["rmse"], .05)
        self.assertAlmostEqual(result["targets"]["rmse"], .05)
        self.assertAlmostEqual(result["residuals"]["rmse"], 0.0)
        opposite = benchmark.feature_errors(exact, target, exact + .05, target - .05)
        self.assertAlmostEqual(opposite["residuals"]["rmse"], .1)

    def test_real_matvec_truth_evaluator_preserves_complex_phases(self):
        for n in (2, 3):
            problem = backend.build_problem(.6, np.linspace(.1, .3, n), .75)
            original = _Evaluator(problem, .01, 1e-9, 1e-10)
            accelerated = benchmark.TruthEvaluator(problem, .01, 1e-9, 1e-10)
            for phases in (np.zeros(n), np.linspace(.2, 1.1, n)):
                rho = product_density(np.column_stack([np.linspace(.3, 1.2, n), phases]))
                coefficients = accelerated.coefficients(rho)
                np.testing.assert_allclose(coefficients, problem.coefficients(rho), atol=1e-12, rtol=1e-12)
                elapsed = accelerated.hitting_time(rho)
                self.assertAlmostEqual(elapsed, original.hitting_time(rho), places=8)
                energy = problem.energy_vectors.conj().T @ rho @ problem.energy_vectors
                direct = (expm(elapsed * problem.liouvillian) @ energy.reshape(-1)).reshape(2 ** n, 2 ** n)
                delta = direct - np.diag(problem.gibbs_eigenvalues)
                distance = np.abs(np.linalg.eigvalsh((delta + delta.conj().T) / 2)).sum() / 2
                self.assertAlmostEqual(distance, .01, places=8)
                np.testing.assert_allclose(accelerated.energy_delta(coefficients, elapsed), delta, atol=1e-11, rtol=1e-10)

    def test_empirical_gates_use_declared_boundaries_and_do_not_become_certificates(self):
        base = benchmark.compare_rewards([.1, .2, .3, .4], [.1, .2, .3, .4], [1, 2, 3, 4], CONFIG)
        records = []
        for n in (4, 5, 6):
            values = dict(base, spearman=CONFIG["gates"]["mean_spearman_min"],
                          top_overlap=CONFIG["gates"]["mean_top_overlap_min"],
                          true_time_over_exact_reward_winner=CONFIG["gates"]["mean_true_time_ratio_max"])
            records.append({"n": n, "scope": "exact_audit", "truth": {"exact_reward_winner_over_best_pool": 1.},
                            "buffers": {str(buffer): {"variants": {variant: copy.deepcopy(values) for variant in benchmark.VARIANTS},
                                                       "costs": {"full_chain_observable_fraction": 0.}}
                                        for buffer in CONFIG["buffers"]}})
        summary = benchmark.aggregate(records, CONFIG)
        self.assertFalse(summary["global_optimum_certified"])
        for n in (4, 5, 6):
            for buffer in CONFIG["buffers"]:
                self.assertTrue(summary["exact"][str(n)]["buffers"][str(buffer)]["all_gates_pass"])
        changed = copy.deepcopy(records)
        changed[0]["buffers"]["0"]["variants"]["deployable"]["spearman"] -= .001
        changed[1]["buffers"]["1"]["variants"]["deployable"]["true_time_over_exact_reward_winner"] = 1.151
        rejected = benchmark.aggregate(changed, CONFIG)
        self.assertFalse(rejected["exact"]["4"]["buffers"]["0"]["gate_conditions"]["mean_spearman"])
        self.assertFalse(rejected["exact"]["5"]["buffers"]["1"]["gate_conditions"]["worst_true_time_ratio"])
        json.dumps(rejected, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
