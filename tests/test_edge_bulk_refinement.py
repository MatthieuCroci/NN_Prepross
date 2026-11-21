"""Refinement provenance/control-flow tests on synthetic physical instances."""

import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

from warmstart.edge_bulk.controls import _AngleEvaluator
from warmstart.edge_bulk.data import canonical_hash
from warmstart.edge_bulk.refine_teacher import (BASE_SOURCE_NAMES, DEFAULT_EXTENSION_CONFIG,
    _supplementary, refine_record, source_hashes)
from warmstart.physics import build_problem


CONFIG = json.loads((Path(__file__).parents[1] / "configs/edge_bulk_n4_v1.json").read_text())


class RefinementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.limits = threadpool_limits(limits=1)
        cls.problem = build_problem(n=4, hx=0.6, hz=0.2, beta=1.0)
        cls.time = _AngleEvaluator(cls.problem, 0.01).time([0.8, 0.8])

    @classmethod
    def tearDownClass(cls):
        cls.limits.restore_original_limits()

    def base_record(self):
        # Minimal synthetic completed-search metadata: this fixture tests the
        # extension's provenance and physical checks, not a search optimum.
        return {
            "id": "synthetic", "group_id": "synthetic_group", "split": "train",
            "status": "rejected", "theta_star": None, "t_star": None,
            "rejection_reasons": ["Finest two-angle scans disagree beyond tolerance"],
            "parameters": {"hx_over_J": 0.6, "hz_over_J": 0.2, "beta_J": 1.0},
            "n": 4, "epsilon": 0.01, "config_sha256": canonical_hash(CONFIG),
            "source_fingerprints": {key: source_hashes()[key] for key in BASE_SOURCE_NAMES},
            "search_runs": [self.search_result(96, self.time)],
            "shared_angle_reference": {"theta": 0.8, "t_epsilon": self.time,
                "last_two_grids_agree": True, "winner_is_refined_minimum": True},
            "shared_time": self.time, "quality": {"grid_comparisons": []},
            "independent_verification": {"valid": True},
            "shared_independent_verification": {"valid": True},
            "wall_time_seconds": 1.0,
        }

    @staticmethod
    def search_result(intervals, elapsed):
        candidate = {"theta": [0.8, 0.8], "value": elapsed, "source": "synthetic_test"}
        return {"intervals": intervals, "theta_star": [0.8, 0.8], "value_star": elapsed,
            "winner_is_refined_minimum": True, "minima": [candidate],
            "best_achieved_candidate": candidate, "achieved_candidates": [candidate],
            "refinements": [{**candidate, "success": True, "verified_local_minimum": True}],
            "grid_angles": [0.8], "grid_values": [[elapsed]],
            "all_refinements_successful": True, "failed_refinement_count": 0}

    def test_extension_preserves_original_and_verifies_new_state(self):
        original = self.base_record()
        before = copy.deepcopy(original)

        def search(objective, intervals, *args):
            return self.search_result(intervals, objective([0.8, 0.8]))

        with patch("warmstart.edge_bulk.refine_teacher.search_torus", side_effect=search), \
                patch("warmstart.edge_bulk.refine_teacher._supplementary", return_value=[]):
            result = refine_record(original, CONFIG)
        self.assertEqual(original, before)
        self.assertEqual(result["status"], "accepted", result["rejection_reasons"])
        extension = result["refinement_extension"]
        self.assertEqual(extension["base_record_snapshot"], before)
        self.assertEqual(extension["base_record_canonical_sha256"], canonical_hash(before))
        self.assertEqual(extension["added_grid_intervals"], [192])
        self.assertEqual(result["config_sha256"], before["config_sha256"])
        self.assertEqual(result["source_fingerprints"], before["source_fingerprints"])
        self.assertEqual(result["search_runs"][0], before["search_runs"][0])
        self.assertTrue(result["independent_verification"]["valid"])
        self.assertTrue(result["shared_independent_verification"]["valid"])
        self.assertLess(result["independent_verification"]["max_direct_spectral_norm"], 1e-8)
        json.dumps(result, allow_nan=False)

    def test_no_acceptance_when_final_grid_agreement_remains_unresolved(self):
        original = self.base_record()
        calls = []

        def search(objective, intervals, *args):
            calls.append(intervals)
            return self.search_result(intervals, objective([0.8, 0.8]))

        def disagreement(previous, current, agreement):
            return {"previous_intervals": previous["intervals"], "current_intervals": current["intervals"],
                    "absolute_time_difference": 1.0, "allowed_difference": 0.001, "agrees": False}

        with patch("warmstart.edge_bulk.refine_teacher.search_torus", side_effect=search), \
                patch("warmstart.edge_bulk.refine_teacher._supplementary", return_value=[]), \
                patch("warmstart.edge_bulk.refine_teacher._comparison", side_effect=disagreement):
            result = refine_record(original, CONFIG)
        self.assertEqual(calls, [192, 384])
        self.assertEqual(result["status"], "rejected")
        self.assertIsNone(result["theta_star"])
        self.assertIsNone(result["t_star"])
        self.assertIn("Finest two-angle scans disagree beyond tolerance", result["rejection_reasons"])

    def test_wrong_sources_config_or_larger_budget_fail_before_search(self):
        variants = []
        changed_source = self.base_record()
        changed_source["source_fingerprints"]["warmstart/physics.py"] = "0" * 64
        variants.append((changed_source, CONFIG, DEFAULT_EXTENSION_CONFIG))
        changed_config = copy.deepcopy(CONFIG)
        changed_config["physics"]["trace_distance_epsilon"] = 0.02
        variants.append((self.base_record(), changed_config, DEFAULT_EXTENSION_CONFIG))
        larger = copy.deepcopy(DEFAULT_EXTENSION_CONFIG)
        larger["additional_grid_intervals"].append(768)
        variants.append((self.base_record(), CONFIG, larger))
        for record, config, policy in variants:
            with patch("warmstart.edge_bulk.refine_teacher.search_torus") as search:
                result = refine_record(record, config, policy)
            self.assertFalse(search.called)
            self.assertEqual(result["status"], "rejected")
            self.assertIsNone(result["theta_star"])

    def test_joint_refinement_follows_a_narrow_curved_valley(self):
        class Objective:
            @staticmethod
            def time(theta):
                x, y = theta
                return float(1 + 1e4 * (y - 0.2 - 0.15 * x * x) ** 2 + (x - 0.55) ** 2)

        seeds = [{"theta": [0.1, 0.2015], "value": Objective.time([0.1, 0.2015])}]
        runs = _supplementary(Objective(), seeds, 192, CONFIG["teacher"],
                             DEFAULT_EXTENSION_CONFIG["supplementary_refinement"])
        self.assertTrue(runs[0]["verified_local_minimum"])
        np.testing.assert_allclose(runs[0]["theta"], [0.55, 0.245375], atol=1e-5)
        self.assertAlmostEqual(runs[0]["value"], 1.0, places=9)


if __name__ == "__main__":
    unittest.main()
