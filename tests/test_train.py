"""Integration checks for checkpoint selection and reproducible training."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from warmstart.evaluate import CachedPhysicalEvaluator
from warmstart.model import load_model, predict_angles
from warmstart.physics import build_problem, product_density
from warmstart.train import fit_seed, validate_config


class TrainingTests(unittest.TestCase):
    def test_physical_checkpoint_selection_and_reproducibility(self):
        torch.set_num_threads(1)
        bounds = {"hx_over_J": [0.2, 1.0], "hz_over_J": [0.1, 0.3], "beta_J": [0.75, 1.5]}
        physics = {
            "family": "uniform_nearest_neighbor_mixed_field_ising", "boundary": "open",
            "coupling_J": 1.0, "training_n": 3, "sampler": "gaussian_kms_v1",
            "proposal_normalization": "local_xyz_over_sqrt_3n",
            "filter_fhat": "exp(-beta_omega/4-(beta_omega)^2/8)",
            "trace_distance_epsilon": 0.01,
        }
        train = {"features": np.array([[0.3, 0.15, 1.], [0.6, 0.2, 1.],
                                        [0.8, 0.25, 1.], [0.9, 0.15, 1.]]),
                 "theta": np.array([0.7, 0.8, 1.0, 1.1])}
        features = np.array([[0.4, 0.2, 1.], [0.7, 0.2, 1.]])
        target_angles = np.array([0.75, 0.95])
        times = np.array([
            build_problem(n=3, hx=hx, hz=hz, beta=beta).hitting_time(
                product_density(np.tile([theta, 0.0], (3, 1))), epsilon=0.01)
            for (hx, hz, beta), theta in zip(features, target_angles)])
        validation = {"features": features, "theta": target_angles, "teacher_time": times,
                      "id": np.array(["synthetic0", "synthetic1"]),
                      "group_id": np.array(["g0", "g1"])}
        evaluator = CachedPhysicalEvaluator(features, times, physics)
        settings = {"epochs": 10, "learning_rate": 0.01, "batch_size": 2,
                    "validation_every_epochs": 5, "weight_decay": 0}
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            first = fit_seed(11, train, validation, bounds, settings, evaluator,
                             Path(temporary) / "first", {})
            second = fit_seed(11, train, validation, bounds, settings, evaluator,
                              Path(temporary) / "second", {})
            model, checkpoint = load_model(Path(temporary) / "first/best.pt")
            import json
            history = json.loads((Path(temporary) / "first/history.json").read_text())
            best = min(history, key=lambda row: row["validation_time"]["mean_ratio"])
            self.assertEqual(checkpoint["epoch"], best["epoch"])
            self.assertEqual(first["best_epoch"], second["best_epoch"])
            self.assertEqual(first["best_validation_time"], second["best_validation_time"])
            measured = evaluator.evaluate(predict_angles(model, features))
            self.assertEqual(measured["summary"], first["best_validation_time"])
            self.assertEqual(first["parameter_count"], 353)
            self.assertFalse(checkpoint["test_evaluated"])
            self.assertEqual([row["epoch"] for row in history], [0, 5, 10])

    def test_final_test_selection_is_rejected(self):
        import json
        root = Path(__file__).resolve().parents[1]
        config = json.loads((root / "configs/train_v1.json").read_text())
        validate_config(config)
        config["selection"]["use_test_split"] = True
        with self.assertRaises(ValueError):
            validate_config(config)


if __name__ == "__main__":
    unittest.main()
