"""Independent synthetic tests of reward-study design and selection policies.

These tests never load production observations, candidate times, or audit
results. The fixed candidate pool is a reference set, not an optimality proof.
"""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from warmstart.reward_study import benchmark


CONFIG = json.loads((Path(__file__).parents[1] / "configs/reward_study_v1.json").read_text())


class RewardProtocolTests(unittest.TestCase):
    def test_design_is_fixed_and_separates_hamiltonians_across_splits(self):
        design = benchmark.make_design(CONFIG)
        self.assertEqual(design, benchmark.make_design(copy.deepcopy(CONFIG)))
        self.assertEqual(len(design), 96)
        self.assertEqual(len({row["id"] for row in design}), 96)
        groups, hamiltonians = {}, {}
        for row in design:
            parameters = row["parameters"]
            hamiltonian = (parameters["hx"], *parameters["hz_sites"])
            group = row["group_id"]
            groups.setdefault(group, []).append(row)
            self.assertEqual(hamiltonians.setdefault(hamiltonian, (row["split"], group)),
                             (row["split"], group))
            self.assertEqual(len(parameters["hz_sites"]), 4)
            self.assertTrue(0.2 <= parameters["hx"] <= 1.0)
            self.assertTrue(all(0.1 <= value <= 0.3 for value in parameters["hz_sites"]))
        self.assertEqual(len(groups), 32)
        self.assertEqual(len(hamiltonians), 32)
        for split in ("development", "audit"):
            self.assertEqual(sum(rows[0]["split"] == split for rows in groups.values()), 16)
            self.assertEqual(sum(row["split"] == split for row in design), 48)
        for rows in groups.values():
            self.assertEqual(len(rows), 3)
            self.assertEqual({row["split"] for row in rows}, {rows[0]["split"]})
            self.assertEqual(len({row["group_seed"] for row in rows}), 1)
            self.assertEqual(sorted(row["parameters"]["beta"] for row in rows), [0.75, 1.125, 1.5])
            self.assertEqual(len({(row["parameters"]["hx"], *row["parameters"]["hz_sites"])
                                  for row in rows}), 1)

    def test_candidates_are_deterministic_distinct_and_need_no_true_physics(self):
        parameters = {"hx": 0.6, "hz_sites": [0.11, 0.17, 0.24, 0.29], "beta": 0.75}
        other_beta = dict(parameters, beta=1.5)
        # Candidate creation may minimize product energy, but must not solve
        # Gibbs dynamics or use any convergence-time labels.
        with patch.object(benchmark, "build_local_problem", side_effect=AssertionError("physics oracle used")), \
                patch("warmstart.physics.build_problem", side_effect=AssertionError("physics oracle used")), \
                patch("warmstart.physics.SpectralProblem.hitting_time", side_effect=AssertionError("true time used")), \
                patch("warmstart.teacher._Evaluator.hitting_time", side_effect=AssertionError("true time used")):
            first = benchmark.make_candidates(parameters, 20261119, CONFIG)
            again = benchmark.make_candidates(copy.deepcopy(parameters), 20261119, CONFIG)
            thermal_change = benchmark.make_candidates(other_beta, 20261119, CONFIG)
        theta = np.asarray(first["theta"])
        self.assertEqual(theta.shape, (128, 4))
        self.assertEqual(theta.dtype, np.dtype("float64"))
        self.assertTrue(np.isfinite(theta).all())
        self.assertTrue(((theta >= -np.pi) & (theta < np.pi)).all())
        self.assertEqual(len(np.unique(np.round(theta, 12), axis=0)), 128)
        np.testing.assert_array_equal(theta, again["theta"])
        np.testing.assert_array_equal(theta, thermal_change["theta"])
        np.testing.assert_array_equal(first["labels"], again["labels"])
        self.assertEqual(np.asarray(first["labels"]).shape, (128,))
        self.assertEqual(first["field_index"], 3)
        self.assertEqual(first["meanfield_index"], 5)
        expected_field = np.arctan2(parameters["hx"], parameters["hz_sites"])
        np.testing.assert_allclose(theta[first["field_index"]], expected_field, atol=1e-13)

    def test_selection_regret_is_against_the_pool_and_does_not_choose_by_truth(self):
        times = np.array([10.0, 2.0, 4.0, 8.0])
        score = np.array([0.0, 9.0, 3.0, 5.0])
        result = benchmark.selection_statistics(times, score, field_index=2)
        self.assertEqual(result["selected_index"], 0)
        self.assertEqual(result["pool_best_index"], 1)
        self.assertEqual(result["selected_time"], 10.0)
        self.assertEqual(result["pool_best_time"], 2.0)
        self.assertEqual(result["ratio_to_pool_best"], 5.0)
        self.assertEqual(result["ratio_to_field"], 2.5)
        self.assertFalse(result["within_5_percent"])
        self.assertFalse(result["global_optimum_certified"])
        self.assertEqual(result["reference_scope"], "best_in_fixed_128_candidate_pool")
        changed = benchmark.selection_statistics(times[::-1], score, field_index=2)
        self.assertEqual(changed["selected_index"], result["selected_index"])
        ties = benchmark.selection_statistics(times, [0, 0, 1, 1], field_index=2)
        self.assertEqual(ties["selected_index"], 0)

    def test_primary_selection_uses_log_regret_and_rejects_audit_records(self):
        first, second = CONFIG["methods"][:2]
        records = []
        for index in range(2):
            selections = {name: {"ratio_to_pool_best": 10.0} for name in CONFIG["methods"]}
            selections[first]["ratio_to_pool_best"] = [1.0, 4.0][index]
            selections[second]["ratio_to_pool_best"] = 2.1
            records.append({"split": "development", "selections": selections})
        result = benchmark.choose_primary(records, CONFIG)
        # The geometric means are 2 and 2.1, although the arithmetic means
        # are 2.5 and 2.1. This distinguishes the predeclared criterion.
        self.assertEqual(result["primary_method"], first)
        self.assertAlmostEqual(result["development_mean_log_regret"][first], np.log(2.0))
        self.assertAlmostEqual(result["development_mean_log_regret"][second], np.log(2.1))
        for record in records:
            record["selections"][second]["ratio_to_pool_best"] = record["selections"][first]["ratio_to_pool_best"]
        self.assertEqual(benchmark.choose_primary(records, CONFIG)["primary_method"], first)
        contaminated = copy.deepcopy(records)
        contaminated[1]["split"] = "audit"
        with self.assertRaises(ValueError):
            benchmark.choose_primary(contaminated, CONFIG)
        with self.assertRaises(ValueError):
            benchmark.choose_primary([], CONFIG)

    def test_progressive_selection_reports_false_pruning_and_accounts_for_cost(self):
        # At t4 keep 0..63; at t8 keep 63..32; choose 45 at t16. The
        # genuine pool winner 127 is deliberately discarded immediately.
        blocks = np.full((128, 5, 3), 0.5)
        blocks[:, 2, :] = (np.arange(128) / 128)[:, None]
        blocks[:, 3, :] = ((127 - np.arange(128)) / 128)[:, None]
        blocks[45, 4, :] = 0.0
        truth = np.full(128, 10.0)
        truth[127], truth[45] = 1.0, 5.0
        result = benchmark.progressive_screen(blocks, truth, 20261119, CONFIG)
        self.assertEqual(result["stages"][0]["retained_indices"], list(range(64)))
        self.assertEqual(result["stages"][1]["retained_indices"], list(range(63, 31, -1)))
        self.assertEqual(result["final_survivors"], list(range(63, 31, -1)))
        self.assertEqual(result["selected_index"], 45)
        self.assertEqual(result["pool_best_index"], 127)
        self.assertEqual(result["ratio_to_pool_best"], 5.0)
        self.assertTrue(result["all_nearbest_discarded_before_final"])
        for stage in result["stages"]:
            self.assertEqual(stage["nearbest_total"], 1)
            self.assertEqual(stage["nearbest_retained"], 0)
            self.assertTrue(stage["all_nearbest_discarded"])
        discarded = set(result["discarded_indices"])
        self.assertEqual(discarded, set(range(32)) | set(range(64, 128)))
        audit = result["random_reject_audit_indices"]
        self.assertEqual(len(audit), CONFIG["screening"]["random_reject_audit_count"])
        self.assertEqual(len(set(audit)), len(audit))
        self.assertTrue(set(audit) <= discarded)
        costs = result["cost_models"]
        self.assertEqual(costs["observable_timepoint_contractions"], 224)
        self.assertEqual(costs["all_candidates_at_three_windows"], 384)
        self.assertEqual(costs["all_candidates_only_at_endpoint16"], 128)
        self.assertEqual(costs["continued_trajectory_time_units"], 1024)
        self.assertEqual(costs["all_candidates_full_time16"], 2048)
        self.assertEqual(costs["random_reject_audit_extra_endpoint_contractions"], len(audit))
        expected_extra = sum(8 if index < 32 else 12 for index in audit)
        self.assertEqual(costs["random_reject_audit_extra_continued_time_units"], expected_extra)
        self.assertFalse(costs["measured_wall_time_saving"])

        # Replacing truth by unrelated values must alter diagnostics only.
        changed_truth = np.linspace(1.0, 20.0, 128)
        changed = benchmark.progressive_screen(blocks, changed_truth, 20261119, CONFIG)
        for key in ("selected_index", "final_survivors", "discarded_indices", "random_reject_audit_indices", "cost_models"):
            self.assertEqual(changed[key], result[key])
        for before, after in zip(result["stages"], changed["stages"]):
            self.assertEqual(before["retained_indices"], after["retained_indices"])

    def test_reward_scores_handle_exponential_stalled_and_worsening_errors(self):
        sample_times = np.asarray(CONFIG["times"], dtype=float)
        values = np.zeros((4, 5, 39))
        values[0, :, 0] = 0.8 * np.exp(-0.1 * sample_times)
        values[1, :, 0] = 0.8
        values[2, :, 0] = 0.2 + 0.02 * sample_times
        derivatives = np.zeros((4, 39))
        derivatives[:, 0] = [-0.08, 0.0, 0.02, 0.0]
        blocks = np.zeros((4, 5, 3))
        blocks[:, :, 0] = np.abs(values[:, :, 0]) / 2
        scores = benchmark.reward_scores(values, derivatives, blocks, np.zeros(39), CONFIG)
        self.assertEqual(list(scores), CONFIG["methods"])
        for score in scores.values():
            self.assertEqual(score.shape, (4,))
            self.assertTrue(np.isfinite(score).all())
        expected_crossing = np.log(0.4 / CONFIG["epsilon"]) / 0.1
        for name in ("extrapolated_total_4_8", "extrapolated_total_8_16"):
            self.assertAlmostEqual(scores[name][0], expected_crossing)
            self.assertEqual(scores[name][1], CONFIG["extrapolation"]["finite_penalty"])
            self.assertEqual(scores[name][2], CONFIG["extrapolation"]["finite_penalty"])
        self.assertLess(scores["negative_initial_progress_0_2"][0], 0.0)
        self.assertEqual(scores["negative_initial_progress_0_2"][1], 0.0)
        self.assertGreater(scores["negative_initial_progress_0_2"][2], 0.0)
        self.assertEqual(scores["moment_stationarity_t0"][1], 0.0)
        self.assertEqual(scores["moment_stationarity_t0"][3], 0.0)
        self.assertAlmostEqual(scores["site_mse_t8"][0], values[0, 3, 0] ** 2 / 12)
        self.assertAlmostEqual(scores["local_moment_mse_t8"][0], values[0, 3, 0] ** 2 / 39)
        # Exact-zero and subfloor errors must never create NaN/Inf or an
        # attractive score through division by a nonpositive fitted rate.
        tiny = values.copy()
        tiny[3, :, 0] = np.finfo(float).tiny
        tiny_blocks = blocks.copy()
        tiny_blocks[3, :, 0] = np.finfo(float).tiny
        tiny_scores = benchmark.reward_scores(tiny, derivatives, tiny_blocks, np.zeros(39), CONFIG)
        self.assertTrue(all(np.isfinite(score).all() for score in tiny_scores.values()))

    def test_optimizer_budget_includes_initial_and_retains_best_on_nonconvergence(self):
        settings = dict(CONFIG["exploitation"], max_objective_calls_per_start_including_initial=7,
                        xatol=1e-14, fatol=0.0)
        theta = np.repeat(np.array([-2.0, -1.0, 1.0, 2.0])[:, None], 4, axis=1)
        target = np.array([0.4, -0.3, 0.7, -0.2])
        actual_calls = []

        def objective(angles):
            self.assertTrue(((angles >= -np.pi) & (angles < np.pi)).all())
            actual_calls.append(tuple(angles))
            return float(np.sum(1 - np.cos(angles - target)))

        result = benchmark.optimize_starts(objective, theta, [0, 1, 2, 3], settings)
        self.assertEqual(len(result["runs"]), 4)
        self.assertEqual(result["unique_objective_evaluations"], len(actual_calls))
        self.assertEqual(len(set(actual_calls)), len(actual_calls))
        self.assertEqual(result["objective_calls"], sum(run["objective_calls_including_initial"] for run in result["runs"]))
        self.assertLessEqual(result["objective_calls"], 4 * 7)
        self.assertTrue(any(not run["success"] for run in result["runs"]))
        for run in result["runs"]:
            self.assertLessEqual(run["objective_calls_including_initial"], 7)
            self.assertEqual(run["objective_calls_including_initial"], 1 + run["scipy_nfev"])
            self.assertLessEqual(run["best_score"], run["initial_score"])
            expected = np.sum(1 - np.cos(np.asarray(run["best_theta"]) - target))
            self.assertAlmostEqual(run["best_score"], expected)

    def test_run_freezes_selection_and_hash_before_first_audit_case(self):
        config = copy.deepcopy(CONFIG)
        config["output_directory"] = "results/synthetic_protocol_test"
        observed_splits = []
        fingerprints = {"synthetic_test_only": "fixed"}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config))

            def fake_evaluate(item, selected_config, folder, config_hash, sources, primary_method=None):
                self.assertEqual(sources, fingerprints)
                self.assertEqual(config_hash, benchmark.canonical_hash(config))
                observed_splits.append(item["split"])
                if item["split"] == "development":
                    self.assertIsNone(primary_method)
                    self.assertFalse((folder / "selection.json").exists())
                else:
                    selection = json.loads((folder / "selection.json").read_text())
                    manifest = json.loads((folder / "manifest.json").read_text())
                    self.assertEqual(selection["status"], "frozen_before_audit_features_or_truth")
                    self.assertEqual(manifest["status"], "selection_frozen_before_audit")
                    self.assertEqual(manifest["selection_sha256"], benchmark.sha(folder / "selection.json"))
                    self.assertEqual(primary_method, config["methods"][0])
                    self.assertEqual(selection["primary_method"], primary_method)
                    self.assertEqual(len(selection["development_ids"]), 48)
                return {**item, "selections": {name: {"ratio_to_pool_best": 1.0} for name in config["methods"]}}

            with patch.object(benchmark, "ROOT", root), \
                    patch.object(benchmark, "source_hashes", return_value=fingerprints), \
                    patch.object(benchmark, "evaluate_case", side_effect=fake_evaluate), \
                    patch.object(benchmark, "summarize", return_value={"status": "completed"}), \
                    patch("builtins.print"):
                benchmark.run(config_path)
            self.assertEqual(observed_splits, ["development"] * 48 + ["audit"] * 48)
            manifest = json.loads((root / config["output_directory"] / "manifest.json").read_text())
            self.assertEqual(manifest["status"], "completed")
            self.assertEqual(manifest["records"], 96)

    def test_nonfinite_or_misaligned_observations_fail_closed(self):
        values, derivatives = np.zeros((2, 5, 39)), np.zeros((2, 39))
        blocks, target = np.zeros((2, 5, 3)), np.zeros(39)
        for argument in range(4):
            inputs = [value.copy() for value in (values, derivatives, blocks, target)]
            inputs[argument].flat[0] = np.nan
            with self.subTest(argument=argument), self.assertRaises(ValueError):
                benchmark.reward_scores(*inputs, CONFIG)
        with self.assertRaises(ValueError):
            benchmark.reward_scores(values[:, :-1], derivatives, blocks, target, CONFIG)
        blocks[0, 0, 0] = -0.1
        with self.assertRaises(ValueError):
            benchmark.reward_scores(values, derivatives, blocks, target, CONFIG)
        for bad_times, bad_scores in (([1, 0], [0, 1]), ([1, 2], [0, np.inf]), ([1, 2], [0])):
            with self.subTest(times=bad_times, scores=bad_scores), self.assertRaises(ValueError):
                benchmark.selection_statistics(bad_times, bad_scores, field_index=0)


if __name__ == "__main__":
    unittest.main()
