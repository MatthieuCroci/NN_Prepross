"""Independent zero-shot interface and transfer-rule tests; no n8 physics."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from warmstart.patch_nn.model import load_model
from warmstart.transfer_n8 import benchmark as module


ROOT = Path(__file__).resolve().parents[1]


class TransferInterfaceTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / "configs/transfer_n8_v1.json").read_text())

    def test_frozen_model_n6_interface_n8_reflection_and_weight_integrity(self):
        checkpoint = ROOT / self.config["checkpoint"]
        before_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        self.assertEqual(before_hash, self.config["checkpoint_expected_sha256"])
        model, _ = load_model(checkpoint)
        before = {name: value.detach().clone() for name, value in model.state_dict().items()}
        six = torch.tensor([[.6, .12, .18, .24, .27, .2, .14]], dtype=torch.float64)
        with torch.no_grad():
            torch.testing.assert_close(model(six), model.forward_chain(six[:, 0], six[:, 1:]), rtol=0, atol=0)
        eight = np.array([[.6, .12, .18, .24, .27, .2, .14, .11, .29],
                          [.4, .19, .22, .16, .13, .26, .17, .21, .15]])
        reflected = eight.copy(); reflected[:, 1:] = reflected[:, 1:][:, ::-1]
        prediction = module.predict_chain(model, eight)
        self.assertEqual(prediction.shape, (2, 8))
        np.testing.assert_allclose(module.predict_chain(model, reflected), prediction[:, ::-1], rtol=2e-12, atol=2e-12)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)
        self.assertEqual(hashlib.sha256(checkpoint.read_bytes()).hexdigest(), before_hash)

    def test_rbf_window_mapping_circular_average_and_coverage(self):
        class ContextPredictor:
            def __init__(self):
                self.seen = []
            def predict(self, features):
                self.seen.append(features.copy())
                h = features[:, 1:]
                neighbors = np.zeros_like(h)
                neighbors[:, 1:] += h[:, :-1]
                neighbors[:, :-1] += h[:, 1:]
                return np.arctan2(features[:, :1], h) + .3 * neighbors

        features = np.array([[.5, .11, .14, .19, .24, .28, .21, .17, .13]])
        predictor = ContextPredictor()
        got = module.predict_window_rbf(predictor, features)
        phasors = np.zeros((1, 8), dtype=complex)
        counts = np.zeros(8, dtype=int)
        for start in range(3):
            window = np.column_stack((features[:, 0], features[:, start + 1:start + 7]))
            prediction = ContextPredictor().predict(window)
            phasors[:, start:start + 6] += np.exp(1j * prediction)
            counts[start:start + 6] += 1
        np.testing.assert_array_equal(counts, [1, 2, 3, 3, 3, 3, 2, 1])
        expected = np.angle(phasors / counts)
        np.testing.assert_allclose(np.sin(got), np.sin(expected), atol=2e-13, rtol=2e-13)
        np.testing.assert_allclose(np.cos(got), np.cos(expected), atol=2e-13, rtol=2e-13)
        reflected = features.copy(); reflected[:, 1:] = reflected[:, 1:][:, ::-1]
        reversed_prediction = module.predict_window_rbf(ContextPredictor(), reflected)
        np.testing.assert_allclose(reversed_prediction, got[:, ::-1], rtol=2e-13, atol=2e-13)
        # Three six-site inputs were evaluated, with no eight-site refit.
        seen = np.concatenate(predictor.seen)
        self.assertEqual(seen.shape, (3, 7))

    def test_window_cancellation_uses_predeclared_field_fallback(self):
        class CancellingPredictor:
            def predict(self, features):
                middle = np.isclose(features[:, 1], .12, atol=1e-14, rtol=0)
                return np.where(middle[:, None], np.pi, 0.) * np.ones((len(features), 6))

        features = np.array([[.5, .10, .12, .14, .16, .18, .20, .22, .24]])
        predicted = module.predict_window_rbf(CancellingPredictor(), features)
        expected = np.zeros((1, 8))
        expected[0, [1, 6]] = np.arctan2(.5, features[0, [2, 7]])
        np.testing.assert_allclose(predicted, expected, rtol=1e-12, atol=1e-12)

    def test_fresh_fixed_design_including_reflection_collision_check(self):
        design = module.make_design(self.config)
        self.assertEqual(design, module.make_design(self.config))
        self.assertEqual(len(design), 32)
        self.assertEqual(len({r["id"] for r in design}), 32)
        keys = set()
        for row in design:
            self.assertEqual(row["n"], 8)
            values = row["features"]
            self.assertEqual(len(values), 9)
            self.assertTrue(.2 <= values[0] <= 1.)
            self.assertTrue(all(.1 <= h <= .3 for h in values[1:]))
            key = min(tuple(values), (values[0], *values[:0:-1]))
            self.assertNotIn(key, keys); keys.add(key)
        mirrored = dict(design[0]["parameters"])
        mirrored["hz_sites"] = mirrored["hz_sites"][::-1]
        with self.assertRaises((ArithmeticError, ValueError)):
            module.make_design(self.config, prior_parameters=[mirrored])

    def test_evaluation_rejects_endpoint_disagreement_and_preserves_controls(self):
        entry = module.make_design(self.config)[0]
        controls = np.arange(9)[:, None] * np.ones((1, 8)) / 10
        arrays = {"theta": controls.copy(), "full_features": np.zeros((9, 87))}
        seen = []
        def good(problem, theta, config):
            seen.append(theta.copy())
            return {"hitting_time": float(1. + theta[0]), "endpoint_moments": np.zeros(87), "all_checks_valid": True}
        with patch.object(module, "build_problem", return_value=object()), \
                patch.object(module, "checked_trajectory", side_effect=good):
            record, physical = module.evaluate_case(entry, arrays, self.config, "protocol", "frozen-predictions")
        np.testing.assert_array_equal(seen, controls)
        np.testing.assert_array_equal(physical["theta"], controls)
        self.assertEqual(record["prediction_freeze_sha256"], "frozen-predictions")
        self.assertEqual(list(record["methods"]), list(module.METHODS))
        def bad(*args):
            return {"hitting_time": 1., "endpoint_moments": np.full(87, 2e-7)}
        with patch.object(module, "build_problem", return_value=object()), \
                patch.object(module, "checked_trajectory", side_effect=bad):
            with self.assertRaises(ArithmeticError):
                module.evaluate_case(entry, arrays, self.config, "protocol", "frozen-predictions")

    def test_full_driver_freezes_learned_then_baseline_controls_before_truth(self):
        # Two synthetic cases exercise the actual filesystem/driver ordering;
        # neither preparation nor physical dynamics is evaluated here.
        design = module.make_design(self.config)[:2]
        source_config = json.loads((ROOT / self.config["source_config"]).read_text())
        provenance = {"rbf_choice": {"kernel": "linear", "smoothing": .01}, "no_n8_training_or_choice": True}
        events = []
        class FixedRBF:
            fallback_components = 0
            def __init__(self, features, labels, choice, config):
                self.choice = choice
            def predict(self, features):
                return np.arctan2(features[:, :1], features[:, 1:])
            def diagnostics(self):
                return {"choice": self.choice}

        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "transfer"
            config = dict(self.config, output_directory=str(output))
            config_path = Path(temporary) / "config.json"
            config_path.write_text(json.dumps(config))

            def prepare(entry, learned, settings, protocol):
                events.append("prepare")
                freeze = json.loads((output / "learned_freeze.json").read_text())
                self.assertTrue(freeze["all_learned_predictions_frozen_before_any_n8_physics"])
                self.assertEqual(freeze["predictions_sha256"], module.sha(output / "learned_predictions.npz"))
                self.assertFalse((output / "prediction_freeze.json").exists())
                self.assertFalse(any((output / "records").iterdir()))
                angles = np.vstack((learned, np.full((7, 8), .2)))
                runs = [{"success": True, "evaluation_count": 1, "budget": 250} for _ in range(8)]
                costs = {"standalone_build_seconds": 0., "precompute_seconds": 0.,
                         "max_patch_size": 8, "full_chain_observable_fraction": .5}
                record = {**entry, "protocol_sha256": protocol, "teacher_runs": {"patch": runs, "full": runs},
                          "teacher_winner_indices": {"patch": 0, "full": 0}, "patch_costs": costs, "full_costs": costs,
                          "thermal_costs": {"construction_seconds": 0., "max_patch_size": 8, "full_chain_observable_fraction": .5},
                          "optimizer_seconds": {"patch": 0., "full": 0.}, "shared_angle": {"wall_seconds": 0.}, "wall_seconds": 0.}
                arrays = {"theta": angles, "patch_features": np.zeros((9, 87)), "full_features": np.zeros((9, 87)),
                          "patch_target": np.zeros(87), "full_target": np.zeros(87),
                          "patch_reward": np.zeros(9), "full_reward": np.zeros(9)}
                return record, arrays

            def evaluate(entry, arrays, settings, protocol, frozen_hash):
                events.append("truth")
                self.assertEqual(events[:2], ["prepare", "prepare"])
                freeze = json.loads((output / "prediction_freeze.json").read_text())
                self.assertTrue(freeze["all_baseline_controls_frozen_before_any_hitting_times"])
                self.assertEqual(module.sha(output / "prediction_freeze.json"), frozen_hash)
                self.assertEqual(freeze["predictions_sha256"], module.sha(output / "predictions.npz"))
                with np.load(output / "predictions.npz", allow_pickle=False) as saved:
                    self.assertEqual(saved["theta"].shape, (2, 9, 8))
                times = np.arange(1., 10.)
                times[[0, 2]] = [2., 1.] if entry["id"] == design[0]["id"] else [4., 4.]
                record = {**entry, "protocol_sha256": protocol, "prediction_freeze_sha256": frozen_hash, "wall_seconds": 0.}
                return record, {"times": times, "theta": arrays["theta"], "direct_endpoint_features": np.zeros((9, 87))}

            with patch.object(module, "_load_sources", return_value=(source_config, {}, provenance)), \
                    patch.object(module, "_prior_designs", return_value=([], {})), \
                    patch.object(module, "make_design", return_value=design), \
                    patch.object(module, "ReflectedRBF", FixedRBF), \
                    patch.object(module, "_timing", return_value={"includes_physics": False}), \
                    patch.object(module, "prepare_case", side_effect=prepare), \
                    patch.object(module, "evaluate_case", side_effect=evaluate):
                summary = module.run(config_path, workers=1)
            self.assertEqual(events, ["prepare", "prepare", "truth", "truth"])
            self.assertEqual(summary["physical_check_count"], 18)
            self.assertAlmostEqual(summary["methods"]["nn"]["mean_ratio"], 1.5)
            self.assertAlmostEqual(summary["methods"]["nn"]["mean_time"], 3.)
            self.assertEqual(summary["nn_vs_comparators"]["patch_teacher"]["first_wins"], 0)
            self.assertEqual(summary["nn_vs_comparators"]["patch_teacher"]["second_wins"], 1)
            self.assertEqual(summary["nn_vs_comparators"]["patch_teacher"]["ties"], 1)
            self.assertIn("not_global_time_optima", summary["reference_scope"])
            self.assertTrue(summary["no_retraining"] and summary["no_nn_refinement"])


if __name__ == "__main__":
    unittest.main()
