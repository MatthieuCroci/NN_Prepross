"""Synthetic optimizer budget, selection, and interpretation checks."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from warmstart.angle_study import benchmark

CONFIG = json.loads((Path(__file__).parents[1] / "configs/angle_study_v1.json").read_text())


class Quadratic:
    def __init__(self):
        self.calls = 0

    def value_and_grad(self, theta):
        self.calls += 1
        return float(theta @ theta), 2 * theta


class AngleProtocolTests(unittest.TestCase):
    def test_fixed_fresh_design_and_eight_starts_use_no_rewards(self):
        design = benchmark.make_design(CONFIG)
        self.assertEqual(design, benchmark.make_design(copy.deepcopy(CONFIG)))
        self.assertEqual([sum(row["n"] == n for row in design) for n in (6, 8)], [6, 4])
        self.assertEqual(len({row["id"] for row in design}), 10)
        item = design[0]
        with patch.object(benchmark, "DynamicsEvaluator", side_effect=AssertionError("Reward oracle used")), \
                patch.object(benchmark, "direct_trajectory", side_effect=AssertionError("Truth oracle used")):
            starts = benchmark.make_starts(item["parameters"], item["seed"])
            again = benchmark.make_starts(item["parameters"], item["seed"])
        self.assertEqual(starts["theta"].shape, (8, 6))
        np.testing.assert_array_equal(starts["theta"], again["theta"])
        self.assertEqual(starts["metadata"]["source_pool_indices"], [3, 5, 0, 1, 96, 97, 98, 99])
        self.assertFalse(starts["metadata"]["selection_uses_rewards"])

    def test_optimizer_scales_both_outputs_and_saves_physical_costs(self):
        objective = Quadratic()
        def fake_minimize(fun, initial, **kwargs):
            self.assertEqual(kwargs["method"], "L-BFGS-B")
            self.assertTrue(kwargs["jac"])
            value, gradient = fun(np.array([.5, 1.]))
            self.assertEqual(value, 1.25e6)
            np.testing.assert_array_equal(gradient, [1e6, 2e6])
            fun(np.array([2., 3.]))
            return SimpleNamespace(success=False, status=1, message="synthetic nonconvergence")
        with patch.object(benchmark, "minimize", side_effect=fake_minimize):
            result = benchmark.optimize_run(objective, np.array([1., 2.]), CONFIG)
        self.assertEqual(result["evaluation_count"], objective.calls)
        self.assertEqual(result["evaluation_count"], 3)
        self.assertEqual(result["initial_cost"], 5.)
        self.assertEqual(result["best_cost"], 1.25)
        self.assertEqual(result["best_call"], 2)
        self.assertFalse(result["saved_costs_scaled"])
        self.assertFalse(result["success"])
        self.assertAlmostEqual(result["best_gradient_norm"], np.sqrt(5))

    def test_hard_budget_counts_seed_and_repeats_and_retains_seed(self):
        config = copy.deepcopy(CONFIG)
        config["optimizer"]["max_evaluations"] = 4
        objective = Quadratic()
        def repeat_forever(fun, initial, **kwargs):
            for _ in range(20):
                fun(np.array([2., 3.]))
            raise AssertionError("Budget failed to interrupt")
        with patch.object(benchmark, "minimize", side_effect=repeat_forever):
            result = benchmark.optimize_run(objective, np.zeros(2), config)
        self.assertEqual(objective.calls, 4)
        self.assertEqual(result["evaluation_count"], 4)
        self.assertEqual(result["gradient_evaluation_count"], 4)
        self.assertEqual(result["termination"], "evaluation_budget_exhausted")
        self.assertEqual(result["best_cost"], 0.)
        self.assertEqual(result["best_call"], 1)
        self.assertTrue(result["seed_included_in_budget"])
        self.assertTrue(result["repeated_points_count_as_evaluations"])
        self.assertEqual([row["call"] for row in result["history"]], [1, 2, 3, 4])

    def test_reward_winners_ignore_truth_and_truth_scope_is_capped(self):
        starts = np.arange(16, dtype=float).reshape(8, 2) / 10
        results = {"patch": [], "full": []}
        for i, theta in enumerate(starts):
            results["patch"].append({"best_cost": 0. if i in (2, 3) else 1., "best_theta": benchmark.wrap(theta).tolist(),
                                      "true_time": 999 if i == 2 else .01})
            results["full"].append({"best_cost": float(i), "best_theta": benchmark.wrap(theta + .3).tolist(),
                                     "true_time": 999 if i == 0 else .01})
        winners = benchmark.select_winners(results)
        self.assertEqual(winners, {"patch": 2, "full": 0})
        states, mapping = benchmark.freeze_truth_states(starts, results, winners)
        self.assertEqual(set(mapping), {f"seed_{i}" for i in range(8)} | {f"patch_end_{i}" for i in range(8)} | {"full_winner"})
        self.assertLessEqual(len(states), 17)
        for i in range(8):
            self.assertEqual(mapping[f"seed_{i}"], mapping[f"patch_end_{i}"])
        self.assertNotIn("full_end_1", mapping)

    def test_spatial_reversal_is_separate_from_full_cost_improvement(self):
        reversed_cost = benchmark.cost_changes(.2, .1, .2, .3, CONFIG)
        self.assertTrue(reversed_cost["patch_cost_improved"])
        self.assertTrue(reversed_cost["full_cost_worsened"])
        self.assertTrue(reversed_cost["spatial_reward_reversal"])
        both = benchmark.cost_changes(.2, .1, .2, .1, CONFIG)
        self.assertTrue(both["full_cost_improved"])
        self.assertFalse(both["spatial_reward_reversal"])
        tiny = benchmark.cost_changes(.2, .2 - 1e-8, .2, .2 + 1e-8, CONFIG)
        self.assertFalse(tiny["patch_cost_improved"])
        self.assertFalse(tiny["spatial_reward_reversal"])
        self.assertNotIn("time_worsened", both)


if __name__ == "__main__":
    unittest.main()
