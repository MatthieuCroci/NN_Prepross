"""Final-comparison contracts without production data or physics runs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from contextlib import ExitStack
import unittest
from unittest.mock import patch
import numpy as np
from warmstart.mixed_nn import evaluate as evaluation

ROOT = Path(__file__).resolve().parents[1]


class EvaluationProtocolTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT/"configs/mixed_nn_v1.json").read_text())

    def test_fixed_same_size_rbf_reflection_and_no_cross_size_fit(self):
        rng = np.random.default_rng(47)
        features = np.column_stack((rng.uniform(.2, 1., 12), rng.uniform(.1, .3, (12, 8))))
        labels = rng.uniform(-2, 2, (12, 8))
        model = evaluation.SameSizeRBF(features, labels, self.config)
        queries = features[:3].copy(); queries[:, 1:] += .00001
        reflected = queries.copy(); reflected[:, 1:] = queries[:, :0:-1]
        expected = model.predict(queries)[:, ::-1]
        actual = model.predict(reflected)
        np.testing.assert_allclose(np.exp(1j*actual), np.exp(1j*expected), atol=2e-13)
        self.assertEqual(model.diagnostics()["training_count"], 12)
        self.assertEqual(model.choice, self.config["interpolation"])
        with self.assertRaises(ValueError): model.predict(queries[:, :7])

    def test_large_chain_evaluation_never_builds_full_problem(self):
        n = 20
        operator = np.asarray([[[1., 0.], [0., -1.]]]); operator.flags.writeable = False
        theta = np.zeros((9, n))
        case = {"id": "synthetic20", "n": n, "features": np.asarray([.6]+[.2]*n),
                "geometry": [{"interval": [0, 0], "indices": [0]}], "operators": [operator],
                "target": np.asarray([.3]), "teacher_reward": .49, "field_reward": .49, "shared_reward": .49}
        with patch.object(evaluation, "build_problem", side_effect=AssertionError("full allocation")), patch.object(evaluation, "DynamicsEvaluator", side_effect=AssertionError("full allocation")), patch.object(evaluation, "checked_trajectory", side_effect=AssertionError("trajectory")):
            record, arrays = evaluation.evaluate_controls(case, theta, self.config)
        self.assertFalse(record["actual_time_evaluated"])
        self.assertNotIn("times", arrays)
        np.testing.assert_allclose(arrays["rewards"], .49, atol=1e-15)

    def test_summary_keeps_small_system_times_separate_from_large_rewards(self):
        records = []
        for n in self.config["sizes"]:
            for i in range(self.config["splits"][str(n)]["test"]):
                rewards = np.arange(1., 10.)*(n/6)
                row = {"id": f"n{n}_{i}", "n": n, "rewards": dict(zip(evaluation.METHODS, rewards)),
                       "actual_time_evaluated": n in (6, 8)}
                if n in (6, 8):
                    row["times"] = dict(zip(evaluation.METHODS, np.arange(1., 10.)+i))
                    row["physical_checks"] = [{}]*9
                records.append(row)
        result = evaluation.summarize(records, self.config)
        self.assertEqual(result["actual_trajectory_count"], 144)
        self.assertEqual(set(result["actual_time_by_size"]), {"6", "8"})
        self.assertEqual(result["instances"], 64)
        self.assertAlmostEqual(result["equal_size_mean_reward_over_field"]["nn"], 1/6)
        self.assertFalse(result["global_convergence_certified_at_large_n"])
        self.assertEqual(result["reward_by_size"]["20"]["paired_nn_reward"]["rbf"]["nn_wins"], 16)

    def test_end_to_end_mock_freezes_choices_then_all_predictions_before_comparison(self):
        # Exercise the real orchestration/files/summary without test physics.
        with TemporaryDirectory() as temporary, ExitStack() as stack:
            root = Path(temporary)
            config = dict(self.config)
            config.update(dataset_directory="dataset", run_directory="run", test_directory="output", legacy_checkpoint="legacy.pt")
            dataset, run, output = root/"dataset", root/"run", root/"output"
            dataset.mkdir(); run.mkdir()
            (dataset/"manifest.json").write_text('{}')
            (run/"manifest.json").write_text('{}'); (run/"selection.json").write_text('{}')
            checkpoint = run/"selected.pt"; checkpoint.write_bytes(b"selected")
            (root/"legacy.pt").write_bytes(b"legacy")
            config["legacy_checkpoint_sha256"] = evaluation.sha(root/"legacy.pt")
            config_path = root/"config.json"; config_path.write_text(json.dumps(config))
            for name in ("warmstart/mixed_nn/evaluate.py", "warmstart/patch_nn/evaluate.py", "warmstart/patch_nn/model.py"):
                path = root/name; path.parent.mkdir(parents=True, exist_ok=True); path.write_text("source")
            rows = [{"id": f"test_n{n}_{i}", "n": n, "features": [.6]+[.2]*n,
                     "teacher_angles": [.4]*n, "shared_angles": [.4]*n,
                     "parameters": {"hx": .6, "hz_sites": [.2]*n}, "seed": i}
                    for n in config["sizes"] for i in range(config["splits"][str(n)]["test"])]
            by_id = {row["id"]: row for row in rows}
            events = []
            def unlock(folder, selection, **kwargs):
                frozen = json.loads(Path(selection).read_text())
                self.assertEqual(frozen["status"], "choices_frozen")
                self.assertEqual(frozen["rbf_choice"], config["interpolation"])
                self.assertFalse((output/"prediction_freeze.json").exists())
                events.append("unlock")
                (dataset/"test_manifest.json").write_text('{}')
            def prepare(*args):
                self.assertEqual(events, ["unlock"])
                events.append("predictions")
                return {n: {"ids": np.asarray([r["id"] for r in rows if r["n"] == n]),
                            "features": np.asarray([r["features"] for r in rows if r["n"] == n]),
                            "theta": np.full((config["splits"][str(n)]["test"], 9, n), .4),
                            "methods": np.asarray(evaluation.METHODS)} for n in config["sizes"]}, {}
            def physical(payload):
                identifier, theta, _, _, frozen_hash = payload
                self.assertEqual(events[:2], ["unlock", "predictions"])
                self.assertEqual(frozen_hash, evaluation.sha(output/"prediction_freeze.json"))
                frozen = json.loads((output/"prediction_freeze.json").read_text())
                for name, digest in frozen["artifacts_sha256"].items(): self.assertEqual(evaluation.sha(output/name), digest)
                n = by_id[identifier]["n"]
                row = {"id": identifier, "n": n, "actual_time_evaluated": n in (6, 8),
                       "rewards": {name: 1. for name in evaluation.METHODS}}
                if n in (6, 8): row.update(times={name: 1. for name in evaluation.METHODS}, physical_checks=[{}]*9)
                return row
            store = SimpleNamespace(close=lambda: None, get_case=lambda key: {**by_id[key], "target": np.zeros(3)})
            fake_dynamics = SimpleNamespace(expectations_batch=lambda theta: np.zeros((len(theta), 3)), diagnostics=lambda: {})
            mocks = {"ROOT": root, "_verify_training": lambda *args: ({"provenance": {"source_fingerprints": {}}}, {"status": "checkpoint_selected"}, checkpoint),
                     "generate_test": unlock, "load_split": lambda folder, split: rows,
                     "load_model": lambda path: (None, {}), "SameSizeRBF": lambda *args: SimpleNamespace(diagnostics=lambda: {}),
                     "prepare_predictions": prepare, "_initialize_worker": lambda *args: None,
                     "_STORE": store, "_case_job": physical, "CaseStore": lambda *args, **kwargs: store,
                     "DynamicsEvaluator": lambda *args, **kwargs: fake_dynamics}
            for name, value in mocks.items(): stack.enter_context(patch.object(evaluation, name, value))
            stack.enter_context(patch("warmstart.patch_nn.model.load_model", return_value=(None, {})))
            result = evaluation.evaluate(config_path, workers=1)
            self.assertEqual(result["actual_trajectory_count"], 144)
            self.assertEqual([r["id"] for r in result["horizon_diagnostic"]], [f"test_n20_{i}" for i in range(4)])
            self.assertTrue(all(not r["used_for_selection"] and not r["spatial_error_audit"] for r in result["horizon_diagnostic"]))
            self.assertEqual(json.loads((output/"manifest.json").read_text())["status"], "completed")


if __name__ == "__main__": unittest.main()
