"""Tiny real-gradient training loops with synthetic validation measurements."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from warmstart.patch_nn import training as module
from warmstart.patch_nn.model import load_model, predict_angles
from tests.test_patch_nn_objective import fixture


ROOT = Path(__file__).resolve().parents[1]


def tiny_data(prefix):
    geometry, operators, target, field, _ = fixture()
    features = np.array([[.4, .11, .18, .25, .12, .28, .2],
                         [.6, .22, .14, .19, .26, .16, .11],
                         [.8, .17, .29, .13, .21, .24, .16]])
    return {"features": features, "teacher_angles": np.full((3, 6), .5), "target": target,
            "field_reward": field, "teacher_reward": field / 2,
            "ids": np.array([f"{prefix}_{i}" for i in range(3)]),
            "geometry": geometry, "operators": [a.real.copy() for a in operators]}


class TrainingSelectionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.config = json.loads((ROOT / "configs/patch_nn_n6_v1.json").read_text())
        self.config["training"].update(warmup_epochs=2, physics_epochs=3, validation_every=2, batch_size=2)

    def test_stage_schedule_physics_gradient_calls_and_earliest_best_checkpoint(self):
        train, validation = tiny_data("train"), tiny_data("validation")
        train_reward = module._cache(train, self.config["field_reward_floor"])
        predictions = []
        scores = iter([1.4, 1.1, .9, .9])

        def callback(theta):
            predictions.append(theta.copy())
            score = next(scores)
            ratios = np.full(len(theta), score)
            return {"times": ratios.copy(), "ratios": ratios,
                    "summary": {"mean_ratio": float(ratios.mean())}}

        with TemporaryDirectory() as temporary:
            folder = Path(temporary) / "seed_11"
            with patch("warmstart.patch_nn.data.load_split", side_effect=AssertionError("No datasets opened in tiny loop")), \
                    patch.object(train_reward, "forward", wraps=train_reward.forward) as physics:
                result = module.fit_seed(11, train, validation, self.config, callback, folder,
                                         training_reward=train_reward)
            # Only the three physics epochs differentiate the reward;
            # warmup uses circular imitation. Each epoch has two minibatches.
            self.assertEqual(physics.call_count, 6)
            self.assertEqual(result["validation_check_count"], 4)
            self.assertEqual((result["best_stage"], result["best_epoch"], result["best_global_epoch"]),
                             ("physics", 2, 4))
            checks = json.loads((folder / "validation_checks.json").read_text())
            self.assertEqual([(r["stage"], r["epoch"]) for r in checks],
                             [("initial", 0), ("warmup", 2), ("physics", 2), ("physics", 3)])
            history = json.loads((folder / "history.json").read_text())
            self.assertEqual([r["loss_kind"] for r in history],
                             ["circular_teacher_imitation"] * 2 + ["mean_Q_over_field_Q"] * 3)
            self.assertTrue(all(np.isfinite(r["maximum_unclipped_gradient_norm"]) for r in history))
            physics_rates = [r["learning_rate"] for r in history if r["stage"] == "physics"]
            self.assertTrue(all(a > b for a, b in zip(physics_rates, physics_rates[1:])))
            model, metadata = load_model(folder / "best.pt")
            np.testing.assert_array_equal(predict_angles(model, validation["features"]), predictions[2])
            self.assertFalse(metadata["test_evaluated"])
            with np.load(folder / "validation_predictions.npz", allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["theta_predicted"], predictions[2])
                np.testing.assert_array_equal(saved["time_ratio"], np.full(3, .9))

    def test_inconsistent_or_nonfinite_validation_measurements_fail_closed(self):
        for bad in ({"times": [1., 1.], "ratios": [1., 2.], "summary": {"mean_ratio": 1.}},
                    {"times": [1., np.nan], "ratios": [1., 1.], "summary": {"mean_ratio": 1.}},
                    {"times": [1., 0.], "ratios": [1., 1.], "summary": {"mean_ratio": 1.}}):
            with self.assertRaises(ArithmeticError):
                module._physical_validation(lambda prediction: copy.deepcopy(bad), np.zeros((2, 6)))


if __name__ == "__main__":
    unittest.main()
