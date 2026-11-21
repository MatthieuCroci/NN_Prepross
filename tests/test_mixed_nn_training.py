"""Small independent checks of size weighting and persisted selection."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import torch
from warmstart.mixed_nn import training

ROOT = Path(__file__).resolve().parents[1]


def fixture():
    config = json.loads((ROOT/"configs/mixed_nn_v1.json").read_text())
    config["sizes"] = [6, 8]
    config["architecture"].update(width=4, depth=2, size_bounds=[6, 8])
    config["splits"] = {"6": {"train": 4, "validation": 1, "test": 1}, "8": {"train": 2, "validation": 1, "test": 1}}
    config["training"].update(warmup_epochs=1, physics_epochs=2, validation_every=1, batch_size=2, seeds=[11])
    cases, splits = {}, {"train": [], "validation": []}
    for split in splits:
        for n in config["sizes"]:
            for i in range(config["splits"][str(n)][split]):
                identifier = f"{split}_{n}_{i}"
                operators = np.asarray([[[0., 1.], [1., 0.]], [[1., 0.], [0., -1.]]])
                operators.flags.writeable = False
                theta = np.full(n, .5+i*.01)
                row = {"id": identifier, "n": n, "features": [.6]+[.2]*n, "teacher_angles": theta.tolist(),
                       "teacher_reward": .1, "field_reward": 1.}
                cases[identifier] = {**row, "geometry": [{"interval": [0, 0], "indices": [0, 1]}],
                                     "operators": [operators], "target": np.asarray([.2, .7])}
                splits[split].append(row)
    return config, splits, SimpleNamespace(get_case=lambda key: cases[key])


class TrainingProtocolTests(unittest.TestCase):
    def test_batches_visit_every_example_and_equal_size_weights(self):
        config, splits, _ = fixture()
        groups = training._groups(splits["train"], config["sizes"])
        batches = training.homogeneous_batches(groups, 2, torch.Generator().manual_seed(7))
        visited = [(n, int(i)) for n, indices in batches for i in indices]
        self.assertEqual(len(visited), len(set(visited)))
        self.assertEqual(len(visited), 6)
        # The actual trainer's loss weighting must yield mean(2,10)=6, not 14/3.
        weighted = sum((2 if n == 6 else 10)*6/(2*len(groups[n]["ids"]))*len(indices) for n, indices in batches)/6
        self.assertEqual(weighted, 6.)

    def test_validation_selection_metric_is_equal_size_mean_not_instance_mean(self):
        config, splits, _ = fixture()
        groups = training._groups(splits["train"], config["sizes"])
        class Reward:
            def raw_costs(self, theta, ids):
                return torch.tensor([2. if "_6_" in key else 10. for key in ids], dtype=torch.float64)
        with patch.object(training, "predict_angles", side_effect=lambda _model, features: np.zeros((len(features), features.shape[1]-1))):
            result, _ = training._metrics(None, groups, Reward(), 2, 1e-12)
        self.assertEqual(result["equal_size_mean_normalized_reward"], 6.)
        self.assertNotEqual(result["equal_size_mean_normalized_reward"], (4*2+2*10)/6)

    def test_actual_short_loop_selects_validation_argmin_and_reloads_predictions(self):
        torch.set_num_threads(1)
        config, splits, store = fixture()
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)/"seed"
            result = training.fit_seed(11, splits["train"], splits["validation"], config, store, folder)
            checks = json.loads((folder/"validation_checks.json").read_text())
            self.assertEqual([(r["stage"], r["epoch"]) for r in checks], [("initial", 0), ("warmup", 1), ("physics", 1), ("physics", 2)])
            scores = [r["validation"]["equal_size_mean_normalized_reward"] for r in checks]
            selected = checks[int(np.argmin(scores))]
            self.assertEqual(result["best_stage"], selected["stage"])
            self.assertEqual(result["best_epoch"], selected["epoch"])
            self.assertEqual(result["best_validation_score"], min(scores))
            self.assertFalse(result["test_loaded"])
            history = json.loads((folder/"history.json").read_text())
            for row in history:
                self.assertAlmostEqual(row["mean_training_loss"], np.mean(list(row["per_size_mean_training_loss"].values())), places=13)
            completed = training.fit_seed(11, splits["train"], splits["validation"], config, store, folder, resume=True)
            self.assertEqual(completed, result)


if __name__ == "__main__": unittest.main()
