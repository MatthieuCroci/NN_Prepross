"""Two-angle training, physical checkpoint selection, and reserved-test boundaries."""

import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from warmstart.edge_bulk.controls import PhysicalEvaluator, product_state
from warmstart.edge_bulk.model import load_model, predict_angles
from warmstart.edge_bulk import train as training_module
from warmstart.edge_bulk.train import angle_metrics, fit_seed, validate_config
from warmstart.physics import build_problem


ROOT = Path(__file__).resolve().parents[1]


class EdgeBulkTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.config = json.loads((ROOT / "configs/edge_bulk_n4_v1.json").read_text())
        cls.bounds = cls.config["input_bounds"]
        cls.physics = cls.config["physics"]
        cls.control = cls.config["control"]
        cls.training = {
            "features": np.array([[0.3, 0.15, 1.], [0.6, 0.2, 1.],
                                  [0.8, 0.25, 1.], [0.9, 0.15, 1.]]),
            "theta": np.array([[0.7, 0.9], [0.8, 1.0], [1.0, 1.1], [1.1, 1.2]])}
        features = np.array([[0.4, 0.2, 1.], [0.7, 0.2, 1.]])
        target = np.array([[0.75, 0.95], [0.95, 1.05]])
        times = np.array([
            build_problem(n=4, hx=hx, hz=hz, beta=beta).hitting_time(product_state(angles), epsilon=0.01)
            for (hx, hz, beta), angles in zip(features, target)])
        cls.validation = {"features": features, "theta": target, "teacher_time": times,
                          "shared_time": times * 1.1,
                          "id": np.array(["synthetic0", "synthetic1"]),
                          "group_id": np.array(["group0", "group1"])}
        cls.settings = {"epochs": 10, "learning_rate": 0.01, "batch_size": 2,
                        "validation_every_epochs": 5, "weight_decay": 0}

    def test_physical_checkpoint_selection_and_reproducibility(self):
        evaluator = PhysicalEvaluator(self.validation["features"], self.validation["teacher_time"], self.physics)
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            first_folder = Path(temporary) / "first"
            first = fit_seed(11, self.training, self.validation, self.bounds, self.settings,
                             evaluator, first_folder, {"synthetic": True},
                             control_spec=self.control, physics_config=self.physics)
            second = fit_seed(11, self.training, self.validation, self.bounds, self.settings,
                              evaluator, Path(temporary) / "second", {"synthetic": True},
                              control_spec=self.control, physics_config=self.physics)
            model, checkpoint = load_model(first_folder / "best.pt")
            history = json.loads((first_folder / "history.json").read_text())
            best = min(history, key=lambda row: row["validation_time"]["mean_ratio"])
            self.assertEqual(checkpoint["epoch"], best["epoch"])
            self.assertEqual(first["best_epoch"], second["best_epoch"])
            self.assertEqual(first["best_validation_time"], second["best_validation_time"])
            measured = evaluator.evaluate(predict_angles(model, self.validation["features"]))
            self.assertEqual(measured["summary"], first["best_validation_time"])
            self.assertEqual(first["parameter_count"], 1250)
            self.assertEqual(checkpoint["control_spec"], self.control)
            self.assertEqual(checkpoint["physics_config"], self.physics)
            self.assertFalse(checkpoint["test_evaluated"])
            self.assertEqual([row["epoch"] for row in history], [0, 5, 10])
            with np.load(first_folder / "validation_predictions.npz", allow_pickle=False) as saved:
                self.assertEqual(saved["theta_predicted"].shape, (2, 2))
                np.testing.assert_array_equal(saved["shared_time"], self.validation["shared_time"])
                np.testing.assert_array_equal(saved["theta_predicted"], predict_angles(model, self.validation["features"]))

    def test_physical_score_ties_keep_first_checkpoint(self):
        class ConstantEvaluator:
            def evaluate(self, angles):
                count = len(angles)
                return {"times": [1.] * count, "ratios": [1.] * count,
                        "summary": {"mean_ratio": 1., "median_ratio": 1., "p90_ratio": 1.,
                                    "max_ratio": 1., "min_ratio": 1., "count": count}}

        settings = {**self.settings, "epochs": 3, "validation_every_epochs": 1}
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(temporary) / "tie"
            result = fit_seed(11, self.training, self.validation, self.bounds, settings,
                              ConstantEvaluator(), folder, {})
            self.assertEqual(result["best_epoch"], 0)
            history = json.loads((folder / "history.json").read_text())
            self.assertLess(history[-1]["training_angles"]["circular_loss"],
                            history[0]["training_angles"]["circular_loss"])

    def test_run_evaluates_only_train_and_validation_and_records_provenance(self):
        # Synthetic loader fixtures isolate orchestration from the separately
        # tested dataset schema. The actual four-qubit physical evaluator runs.
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temporary).resolve()
            config = copy.deepcopy(self.config)
            config["dataset"] = "data/synthetic"
            config["output_directory"] = "runs/synthetic"
            config["training"].update(epochs=1, validation_every_epochs=1, seeds=[11], batch_size=2)
            dataset = root / config["dataset"]
            dataset.mkdir(parents=True)
            canonical = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            manifest = {"config": config, "config_sha256": canonical, "source_fingerprints": {}}
            (dataset / "manifest.json").write_text(json.dumps(manifest))
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config))
            for name in ("warmstart/physics.py", "warmstart/edge_bulk/controls.py", "warmstart/edge_bulk/data.py",
                         "warmstart/edge_bulk/teacher.py", "warmstart/edge_bulk/model.py", "warmstart/edge_bulk/train.py"):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("# Synthetic source fingerprint fixture.\n")

            def synthetic_loader(directory, split):
                self.assertEqual(directory, dataset)
                if split == "train":
                    return self.training
                if split == "validation":
                    return self.validation
                raise AssertionError("The trainer must not request final-test predictions")

            with patch.object(training_module, "ROOT", root), \
                    patch.object(training_module, "audit_dataset", return_value={"valid": True}) as audit, \
                    patch.object(training_module, "load_split", side_effect=synthetic_loader) as loader:
                result = training_module.run(config_path)
            self.assertEqual([call.args[1] for call in loader.call_args_list], ["train", "validation"])
            self.assertEqual(audit.call_count, 2)
            self.assertFalse(result["test_evaluated"])
            self.assertTrue(result["physical_verification_passed"])
            output = root / config["output_directory"]
            check = json.loads((output / "selected_validation_physics_check.json").read_text())
            self.assertEqual(check["count"], len(self.validation["features"]))
            run_manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(run_manifest["status"], "trained_validation_selected_test_pending")
            self.assertIn("best.pt", run_manifest["artifacts_sha256"])
            _, checkpoint = load_model(output / "best.pt")
            self.assertEqual(checkpoint["provenance"]["dataset_config_sha256"], canonical)
            self.assertEqual(checkpoint["control_spec"]["site_angle_indices"], [0, 1, 1, 0])

    def test_final_test_selection_or_wrong_control_is_rejected(self):
        validate_config(self.config)
        mutations = [
            ("selection", "use_test_split", True),
            ("selection", "metric", "training_circular_loss"),
            ("control", "site_angle_indices", [0, 0, 1, 1]),
            ("control", "output_names", ["theta_bulk", "theta_edge"]),
            ("physics", "training_n", 3),
            ("architecture", "layers", [3, 32, 32, 1]),
        ]
        for section, key, value in mutations:
            with self.subTest(section=section, key=key), self.assertRaises(ValueError):
                config = copy.deepcopy(self.config)
                config[section][key] = value
                validate_config(config)

    def test_angle_metrics_respect_both_periods_and_reject_shape_mismatch(self):
        target = np.array([[0.2, 0.6], [0.8, 1.3]])
        prediction = target + 2 * np.pi * np.array([[1, -2], [0, 3]])
        self.assertLess(angle_metrics(prediction, target)["circular_loss"], 1e-28)
        with self.assertRaisesRegex(ValueError, "shape"):
            angle_metrics(prediction[:, 0], target)


if __name__ == "__main__":
    unittest.main()
