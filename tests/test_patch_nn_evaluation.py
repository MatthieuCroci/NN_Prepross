"""Synthetic final-evaluation ordering tests, with every physical call mocked."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from warmstart.patch_nn import evaluate as module
from warmstart.patch_nn import model as model_module
from warmstart.patch_nn import baselines


ROOT = Path(__file__).resolve().parents[1]


def write(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2) + "\n")


class FinalEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / "configs/patch_nn_n6_v1.json").read_text())

    def test_rbf_augments_only_supplied_training_data_and_is_reflection_equivariant(self):
        rng = np.random.default_rng(211)
        features = np.column_stack((rng.uniform(.2, 1., 16), rng.uniform(.1, .3, (16, 6))))
        angles = rng.uniform(-np.pi, np.pi, (16, 6))
        model = module.ReflectedRBF(features, angles, {"kernel": "cubic", "smoothing": .0001}, self.config)
        np.testing.assert_array_equal(model.nodes[:16], features)
        np.testing.assert_array_equal(model.nodes[16:, 0], features[:, 0])
        np.testing.assert_array_equal(model.nodes[16:, 1:], features[:, 1:][:, ::-1])
        np.testing.assert_allclose(model.targets[:16, :6], np.cos(angles), atol=0, rtol=0)
        np.testing.assert_allclose(model.targets[16:, 6:], np.sin(angles[:, ::-1]), atol=0, rtol=0)
        query = np.column_stack((rng.uniform(.2, 1., 4), rng.uniform(.1, .3, (4, 6))))
        reverse = query.copy(); reverse[:, 1:] = reverse[:, 1:][:, ::-1]
        direct, reflected = model.predict(query), model.predict(reverse)
        np.testing.assert_allclose(np.sin(reflected), np.sin(direct[:, ::-1]), atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(np.cos(reflected), np.cos(direct[:, ::-1]), atol=1e-12, rtol=1e-12)
        # Inference and its symmetry check cannot add validation/test nodes.
        self.assertEqual(len(model.nodes), 32)

    def test_numerical_retries_preserve_state_and_acceptance_thresholds(self):
        theta = np.array([.1, -.2, .3, .4, .5, -.6])
        observed = []

        def trajectory(problem, angles, specs, settings):
            observed.append((angles.copy(), settings["ode"].copy()))
            if len(observed) < 3:
                raise ArithmeticError("synthetic numerical verification failure")
            return {"hitting_time": 3., "endpoint_moments": np.zeros(63)}

        with patch.object(module, "direct_trajectory", side_effect=trajectory):
            result = module.checked_trajectory(SimpleNamespace(n=6), theta, self.config)
        self.assertEqual(result["retry_count"], 2)
        for index, (angles, settings) in enumerate(observed):
            np.testing.assert_array_equal(angles, theta)
            self.assertEqual([settings["rtol"], settings["atol"]], self.config["ode_retry_tolerances"][index])
            self.assertEqual(settings["verification_atol"], self.config["ode"]["verification_atol"])
            self.assertEqual(settings["endpoint_agreement_atol"], self.config["ode"]["endpoint_agreement_atol"])
        with patch.object(module, "direct_trajectory", side_effect=ValueError("programming/shape problem")) as call:
            with self.assertRaises(ValueError):
                module.checked_trajectory(SimpleNamespace(n=6), theta, self.config)
            self.assertEqual(call.call_count, 1)

    def test_validation_evaluator_loads_only_validation_and_uses_fixed_teacher_times(self):
        features = np.array([[.4, .11, .12, .13, .14, .15, .16],
                             [.6, .21, .22, .23, .24, .25, .26]])
        loaded = {"features": features, "teacher_angles": np.zeros((2, 6)), "ids": np.array(["validation_0", "validation_1"])}
        calls = []

        def trajectory(problem, theta, config):
            calls.append(theta.copy())
            return {"hitting_time": float(2. + theta.mean()), "endpoint_moments": np.zeros(63)}

        with patch.object(module, "load_split", return_value=loaded) as loader, \
                patch.object(module, "build_problem", return_value=SimpleNamespace(n=6)) as builder, \
                patch.object(module, "checked_trajectory", side_effect=trajectory):
            evaluator = module.ValidationEvaluator("synthetic_dataset", self.config)
            first = evaluator.evaluate(np.ones((2, 6)))
            second = evaluator.evaluate(np.full((2, 6), 2.))
        loader.assert_called_once_with(Path("synthetic_dataset"), "validation")
        self.assertEqual(builder.call_count, 2)
        np.testing.assert_array_equal(evaluator.teacher_times, [2., 2.])
        np.testing.assert_array_equal(first["ratios"], [1.5, 1.5])
        np.testing.assert_array_equal(second["ratios"], [2., 2.])
        self.assertEqual(len(calls), 6)

    def test_choices_and_all_predictions_are_frozen_before_test_trajectories(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset, run, output = root / "dataset", root / "run", root / "result"
            dataset.mkdir(); run.mkdir()
            config = dict(self.config, dataset_directory=str(dataset), run_directory=str(run), test_directory=str(output))
            config_path = root / "config.json"; write(config_path, config)
            write(dataset / "manifest.json", {"source_fingerprints": {}})
            checkpoint = run / "selected.pt"; checkpoint.write_bytes(b"synthetic checkpoint")
            selection = {"status": "checkpoint_selected", "checkpoint_path": str(checkpoint),
                         "checkpoint_sha256": module.sha(checkpoint),
                         "training_manifest_sha256": module.sha(dataset / "manifest.json"),
                         "config_sha256": module.canonical_hash(config)}
            write(run / "selection.json", selection)
            write(run / "manifest.json", {"status": "completed", "provenance": {
                "config_sha256": module.canonical_hash(config), "dataset_manifest_sha256": module.sha(dataset / "manifest.json"),
                "source_fingerprints": {}}, "artifacts_sha256": {"selected.pt": module.sha(checkpoint),
                    "selection.json": module.sha(run / "selection.json")}})
            train_features = np.array([[.4, .11, .12, .13, .14, .15, .16],
                                       [.6, .21, .22, .23, .24, .25, .26]])
            labels = np.full((2, 6), .2)
            test_features = np.array([[.8, .18, .16, .17, .19, .15, .14]])
            test = {"ids": np.array(["test_0"]), "features": test_features, "teacher_angles": np.full((1, 6), .3),
                    "target": np.array([[.1]]), "geometry": [{"interval": [0, 5], "indices": [0]}],
                    "operators": [np.eye(64)[None, None]]}
            write(dataset / "design.json", [{"id": "test_0", "seed": 1,
                  "parameters": {"hx": .8, "hz_sites": test_features[0, 1:].tolist(), "beta": .75}}])
            events, fits, physical = [], [], []

            class FakeRBF:
                def __init__(self, features, angles, choice, settings):
                    np.testing.assert_array_equal(features, train_features)
                    np.testing.assert_array_equal(angles, labels)
                    self.choice = choice; fits.append(choice)
                def predict(self, features):
                    level = (.1 if self.choice["kernel"] == "cubic" else .2) + self.choice["smoothing"]
                    return np.full((len(features), 6), level)
                def diagnostics(self):
                    return {"choice": self.choice}

            class FakeValidation:
                features = train_features + .001
                def __init__(self, *args):
                    pass
                def evaluate(self, theta):
                    times = 1. + theta[:, 0]
                    return {"summary": {"mean_ratio": float(times.mean())}, "times": times, "diagnostics": []}
                def diagnostics(self):
                    return {"synthetic": True}

            class FakeFull:
                target = np.array([.1])
                def __init__(self, *args, **kwargs):
                    pass
                def expectations_batch(self, theta):
                    return np.zeros((len(theta), 1))
                def diagnostics(self):
                    return {"synthetic": True}

            def frozen_choice():
                choice = json.loads((output / "selection.json").read_text())
                self.assertEqual(choice["status"], "choices_frozen")
                self.assertEqual(choice["rbf_choice"], {"kernel": "cubic", "smoothing": 0.})
                self.assertEqual(choice["checkpoint_sha256"], module.sha(checkpoint))
                return choice

            def loader(path, split):
                events.append(("load", split))
                if split == "train":
                    return {"features": train_features, "teacher_angles": labels}
                self.assertEqual(split, "test"); frozen_choice()
                return test

            def generate(path, selection_path):
                events.append(("generate", "test")); frozen_choice()
                self.assertEqual(len(fits), 6)
                write(dataset / "test_manifest.json", {"synthetic": True})

            def trajectory(problem, theta, settings):
                frozen_choice()
                freeze = json.loads((output / "prediction_freeze.json").read_text())
                self.assertTrue(freeze["all_predictions_frozen_before_any_test_trajectory"])
                self.assertEqual(freeze["predictions_sha256"], module.sha(output / "predictions.npz"))
                with np.load(output / "predictions.npz", allow_pickle=False) as saved:
                    self.assertEqual(saved["theta"].shape, (1, 9, 6))
                physical.append(theta.copy())
                return {"hitting_time": float(2. + np.square(theta).sum()), "endpoint_moments": np.zeros(1)}

            starts = {"theta": np.arange(8)[:, None] * np.ones((1, 6)) / 10}
            with patch.object(module, "load_split", side_effect=loader), \
                    patch.object(module, "generate_test", side_effect=generate), \
                    patch.object(module, "ReflectedRBF", FakeRBF), \
                    patch.object(module, "ValidationEvaluator", FakeValidation), \
                    patch.object(model_module, "load_model", return_value=(SimpleNamespace(parameters=lambda: []), {})), \
                    patch.object(model_module, "predict_angles", side_effect=lambda model, x: np.full((len(x), 6), .4)), \
                    patch.object(module, "build_problem", return_value=SimpleNamespace(n=6)), \
                    patch.object(module, "DynamicsEvaluator", FakeFull), \
                    patch.object(module, "ProductAngleObjective", return_value=object()), \
                    patch.object(module, "make_starts", return_value=starts), \
                    patch.object(module, "optimize_run", side_effect=lambda obj, theta, c: {"best_cost": float(theta.sum()), "best_theta": theta.tolist()}), \
                    patch.object(baselines, "optimize_shared_angle", return_value={"theta": [.25] * 6, "global_optimum_certified": False}), \
                    patch.object(module, "checked_trajectory", side_effect=trajectory), \
                    patch.object(module, "_prediction_timing", return_value={"includes_physics": False}):
                summary = module.final_test(config_path, run)
            self.assertEqual(events, [("load", "train"), ("generate", "test"), ("load", "test")])
            self.assertEqual(len(physical), 9)
            self.assertEqual(len(fits), 7)  # Six validation candidates; one frozen refit on train.
            self.assertEqual(summary["physical_check_count"], 9)
            self.assertIn("finite_budget_surrogate_references", summary["reference_scope"])


if __name__ == "__main__":
    unittest.main()
