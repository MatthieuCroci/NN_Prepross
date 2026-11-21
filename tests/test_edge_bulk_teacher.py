"""Synthetic physics and search checks; no held-out dataset is loaded."""

import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import OptimizeResult, minimize
from threadpoolctl import threadpool_limits

from warmstart.edge_bulk.controls import PhysicalEvaluator, product_state, wrap_angles
from warmstart.edge_bulk.teacher import _winner_provenance, search_torus, solve_instance
from warmstart.physics import build_problem, product_density, site_operator


CONFIG = json.loads((Path(__file__).parents[1] / "configs/edge_bulk_n4_v1.json").read_text())
FEATURES = np.array([[0.6, 0.2, 1.0]])


class EdgeBulkTeacherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.thread_limit = threadpool_limits(limits=1)

    @classmethod
    def tearDownClass(cls):
        cls.thread_limit.restore_original_limits()

    def test_control_order_periodicity_and_shared_subfamily(self):
        theta = np.array([0.37, -0.91])
        rho = product_state(theta)
        self.assertEqual(rho.shape, (16, 16))
        np.testing.assert_allclose(rho, rho.conj().T, atol=1e-14)
        self.assertAlmostEqual(np.trace(rho).real, 1.0, places=13)
        self.assertAlmostEqual(np.trace(rho @ rho).real, 1.0, places=13)
        self.assertGreater(np.linalg.eigvalsh(rho).min(), -1e-13)
        np.testing.assert_allclose(rho, product_state(theta + [2 * np.pi, -4 * np.pi]), atol=1e-14)
        for site, expected in enumerate(theta[[0, 1, 1, 0]]):
            self.assertAlmostEqual(np.trace(rho @ site_operator("x", site, 4)).real,
                                   np.sin(expected), places=13)
            self.assertAlmostEqual(np.trace(rho @ site_operator("z", site, 4)).real,
                                   np.cos(expected), places=13)
        shared = product_density(np.tile([theta[0], 0.0], (4, 1)))
        np.testing.assert_allclose(product_state([theta[0], theta[0]]), shared, atol=1e-14)

    def test_two_dimensional_periodic_seam_and_multiple_minima(self):
        target = np.array([np.pi - 0.023, -np.pi + 0.031])

        def objective(theta):
            delta = theta - target
            return 2 - np.cos(delta).sum() + 0.3 * (1 - np.cos(delta[0] - delta[1]))

        result = search_torus(objective, 12)
        self.assertTrue(result["winner_is_refined_minimum"])
        self.assertLess(np.max(np.abs(wrap_angles(result["theta_star"] - target))), 2e-6)
        self.assertLess(abs(result["value_star"]), 1e-11)
        multiple = search_torus(lambda theta: 2 - np.cos(2 * theta[0]) - np.cos(2 * theta[1]), 12)
        good = [item for item in multiple["minima"] if abs(item["value"]) < 1e-10]
        self.assertEqual(len(good), 4)
        self.assertFalse(multiple["global_optimum_certified"])

    def test_exploratory_failures_are_recorded_but_do_not_hide_a_good_winner(self):
        def objective(theta):
            return 3 - np.cos(theta[0] - 1.1) - np.cos(theta[1] + 0.7)

        def fail_one(fun, initial, **kwargs):
            if np.linalg.norm(initial) < 1e-12:
                return OptimizeResult(x=initial, fun=fun(initial), success=False,
                                      message="intentional exploratory failure", nfev=1, nit=0)
            return minimize(fun, initial, **kwargs)

        with patch("warmstart.edge_bulk.teacher.minimize", side_effect=fail_one):
            result = search_torus(objective, 12, extra_angles=[[0.0, 0.0]])
        self.assertEqual(result["failed_refinement_count"], 1)
        self.assertFalse(result["all_refinements_successful"])
        self.assertTrue(result["winner_is_refined_minimum"])
        self.assertAlmostEqual(result["value_star"], 1.0, places=10)
        self.assertTrue(any(not item["success"] for item in result["refinements"]))

    def test_unresolved_winner_does_not_claim_convergence(self):
        target = np.array([0.137, -0.381])
        def never_converge(fun, initial, **kwargs):
            # A failed optimizer can visit a better point than it returns.
            fun(target)
            return OptimizeResult(x=initial, fun=fun(initial), success=False,
                                  message="intentional failure", nfev=1, nit=0)
        with patch("warmstart.edge_bulk.teacher.minimize", side_effect=never_converge):
            result = search_torus(lambda theta: 2 - np.cos(theta - target).sum(), 8)
        self.assertFalse(result["winner_is_refined_minimum"])
        self.assertFalse(result["minima"])
        self.assertAlmostEqual(result["value_star"], 0.0, places=13)
        np.testing.assert_allclose(result["theta_star"], target, atol=1e-13)
        self.assertTrue(result["achieved_candidates"])
        self.assertTrue(any(item["source"] == "winning_candidate_retry" for item in result["refinements"]))

    def test_carried_shared_winner_keeps_exact_earlier_verification(self):
        # Regression for the actual first-generation rejection: the finer
        # search retained a better, verified earlier point, but its new local
        # refinement differed by 2e-9 rad and 5.5e-7 in hitting time.
        theta, elapsed = 0.7222684534414481, 26.115068031917993
        earlier = {"intervals": 360, "theta_star": theta, "value_star": elapsed,
                   "winner_is_refined_minimum": True,
                   "refinements": [{"theta": theta, "value": elapsed,
                                    "verified_local_minimum": True}]}
        finer = {"intervals": 720, "theta_star": theta, "value_star": elapsed,
                 "winner_is_refined_minimum": False,
                 "refinements": [{"theta": 0.7222684514966269, "value": 26.115068582289584,
                                  "verified_local_minimum": True}]}
        provenance = _winner_provenance([earlier, finer])
        self.assertTrue(provenance["verified"] and provenance["inherited_verification_used"])
        self.assertFalse(provenance["last_search_winner_is_refined_minimum"])
        self.assertEqual(provenance["exact_matching_verified_refinements"][0]["intervals"], 360)
        self.assertFalse(_winner_provenance([finer])["verified"])
        # Merely nearby coordinates or objective values are not inherited proof.
        altered = copy.deepcopy(earlier)
        altered["refinements"][0]["value"] += 1e-12
        self.assertFalse(_winner_provenance([altered, finer])["verified"])

    def test_fallback_grids_run_when_times_agree_but_winners_are_unverified(self):
        # Stub only search convergence flags. The actual hitting-time objective
        # and original-generator state checks still run at the reported state.
        shared_intervals, torus_intervals = [], []

        def stub(objective, intervals, extras, *args):
            two_angles = intervals in (24, 48, 96)
            calls = torus_intervals if two_angles else shared_intervals
            calls.append(intervals)
            theta = [0.8, 0.8] if two_angles else 0.8
            elapsed = float(objective(theta))
            verified = len(calls) == 3
            return {"intervals": intervals, "theta_star": theta, "value_star": elapsed,
                    "winner_is_refined_minimum": verified, "refinements": [], "minima": [],
                    "grid_angles": [0.8], "grid_values": [[elapsed]] if two_angles else [elapsed],
                    "all_refinements_successful": verified, "failed_refinement_count": int(not verified)}

        parameters = dict(zip(("hx_over_J", "hz_over_J", "beta_J"), FEATURES[0]))
        with patch("warmstart.edge_bulk.teacher.search_periodic", side_effect=stub), \
                patch("warmstart.edge_bulk.teacher.search_torus", side_effect=stub):
            result = solve_instance(parameters, CONFIG)
        self.assertEqual(shared_intervals, [360, 720, 1440])
        self.assertEqual(torus_intervals, [24, 48, 96])
        self.assertEqual(result["status"], "accepted", result["rejection_reasons"])
        self.assertTrue(result["shared_independent_verification"]["valid"])
        self.assertTrue(result["independent_verification"]["valid"])

    def test_evaluator_reuses_physics_and_matches_reference_evolution(self):
        features = np.repeat(FEATURES, 2, axis=0)
        angle = np.array([1.1, 0.9])
        with patch("warmstart.edge_bulk.controls.build_problem", wraps=build_problem) as builder:
            evaluator = PhysicalEvaluator(features, [1.0, 1.0], CONFIG["physics"])
            self.assertEqual(builder.call_count, 1)
            metrics = evaluator.evaluate([angle, angle + [2 * np.pi, -2 * np.pi]])
            self.assertEqual(builder.call_count, 1)
        reference_time = evaluator.problems[0].hitting_time(product_state(angle), 0.01)
        np.testing.assert_allclose(metrics["times"], reference_time, rtol=1e-9, atol=1e-8)
        verification = evaluator.verify_predictions([angle, angle], indices=[0])
        self.assertTrue(verification["valid"], verification)
        self.assertLess(verification["max_trace_distance_residual"], 1e-8)
        self.assertLess(verification["max_direct_spectral_norm"], 1e-8)
        with patch.object(evaluator.evaluators[0], "time", return_value=0.0):
            wrong_time = evaluator.verify_predictions([angle, angle], indices=[0])
        self.assertFalse(wrong_time["valid"])
        self.assertGreater(wrong_time["max_trace_distance_residual"], 0.01)
        json.dumps(metrics, allow_nan=False)
        json.dumps(verification, allow_nan=False)

    def test_full_teacher_label_is_audited_and_dominates_its_shared_candidate(self):
        parameters = dict(zip(("hx_over_J", "hz_over_J", "beta_J"), FEATURES[0]))
        result = solve_instance(parameters, CONFIG)
        self.assertEqual(result["status"], "accepted", result["rejection_reasons"])
        self.assertEqual(len(result["theta_star"]), 2)
        self.assertTrue(np.all(np.abs(result["theta_star"]) <= np.pi))
        self.assertTrue(result["quality"]["last_two_grids_agree"])
        self.assertTrue(result["quality"]["winner_is_refined_minimum"])
        self.assertTrue(result["shared_angle_reference"]["last_two_grids_agree"])
        self.assertEqual(result["shared_time"], result["shared_angle_reference"]["t_epsilon"])
        self.assertLessEqual(result["t_star"], result["shared_time"] + 1e-7)
        audit = result["independent_verification"]
        self.assertTrue(audit["valid"] and audit["nearby_threshold_bracket_matches"])
        self.assertLess(audit["max_direct_spectral_norm"], 1e-8)
        self.assertEqual([row["position"] for row in audit["samples"]], ["before", "at", "after"])
        self.assertTrue(result["shared_independent_verification"]["valid"])
        self.assertLess(result["shared_independent_verification"]["max_direct_spectral_norm"], 1e-8)
        self.assertFalse(result["global_optimum_certified"])
        json.dumps(result, allow_nan=False)

    def test_invalid_sampler_controls_and_inputs_fail_closed(self):
        parameters = dict(zip(("hx_over_J", "hz_over_J", "beta_J"), FEATURES[0]))
        for section, key, value in [
            ("physics", "training_n", 3), ("physics", "filter_fhat", "other_filter"),
            ("control", "ansatz", "same_Ry_angle_on_every_site"),
            ("control", "site_angle_indices", [0, 0, 1, 1]),
        ]:
            config = copy.deepcopy(CONFIG)
            config[section][key] = value
            result = solve_instance(parameters, config)
            self.assertEqual(result["status"], "rejected")
            self.assertIsNone(result["theta_star"])
            self.assertIsNone(result["t_star"])
            self.assertTrue(result["rejection_reasons"])
        for angles in [[1.0], [1.0, 2.0, 3.0], [np.nan, 0.0], [1j, 0.0]]:
            with self.assertRaises(ValueError):
                product_state(angles)
        for features, times in [([], []), (FEATURES, [0.0]),
                                ([[0.6, 0.2, -1.0]], [1.0]), (FEATURES + 1j, [1.0])]:
            with self.assertRaises(ValueError):
                PhysicalEvaluator(features, times, CONFIG["physics"])


if __name__ == "__main__":
    unittest.main()
