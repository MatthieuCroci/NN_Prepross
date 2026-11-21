"""Predictor, periodic gradient, and safe checkpoint contract checks."""

import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
from numpy.testing import assert_allclose
import torch

from warmstart.edge_bulk.model import ARCHITECTURE, EdgeBulkMLP, circular_loss, load_model, predict_angles


BOUNDS = {"hx_over_J": [0.2, 1.0], "hz_over_J": [0.1, 0.3], "beta_J": [0.75, 1.5]}


class NonBuiltinMetadata:
    """An intentionally unsupported checkpoint value; it has no side effects."""


class EdgeBulkModelTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(41)
            self.model = EdgeBulkMLP(BOUNDS)
        self.features = np.array([[0.3, 0.15, 1.0], [0.8, 0.25, 1.25]], dtype=np.float64)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "model.pt"

    def checkpoint(self):
        return {
            "schema_version": 1,
            "architecture": copy.deepcopy(ARCHITECTURE),
            "input_bounds": copy.deepcopy(BOUNDS),
            "model_state_dict": copy.deepcopy(self.model.state_dict()),
            "selected_epoch": 12,
            "run": {"seed": 41, "validation_history": [1.2, 1.1], "note": None},
        }

    def test_architecture_shape_dtype_and_trainable_gradient(self):
        self.assertEqual(sum(parameter.numel() for parameter in self.model.parameters()), 1250)
        self.assertTrue(all(parameter.dtype == torch.float64 and parameter.device.type == "cpu"
                            for parameter in self.model.parameters()))
        features = torch.tensor(self.features, dtype=torch.float64)
        predictions = self.model(features)
        self.assertEqual(predictions.shape, (2, 2))
        self.assertEqual(predictions.dtype, torch.float64)
        loss = circular_loss(predictions, torch.tensor([[0.7, 1.1], [0.9, 1.2]], dtype=torch.float64))
        loss.backward()
        gradients = [parameter.grad for parameter in self.model.parameters()]
        self.assertTrue(all(gradient is not None and torch.isfinite(gradient).all() for gradient in gradients))
        self.assertGreater(sum(float(gradient.abs().sum()) for gradient in gradients), 0)

    def test_fixed_normalization_is_stored_and_input_is_unchanged(self):
        features = torch.tensor([[0.2, 0.1, 0.75], [0.6, 0.2, 1.125], [1.0, 0.3, 1.5]], dtype=torch.float64)
        original = features.clone()
        expected = np.array([[-1] * 3, [0] * 3, [1] * 3])
        assert_allclose(self.model.normalize_features(features).numpy(), expected, atol=3e-16)
        self.assertTrue(torch.equal(features, original))
        self.assertIn("lower_bounds", dict(self.model.named_buffers()))
        self.assertIn("upper_bounds", self.model.state_dict())
        self.assertNotIn("lower_bounds", dict(self.model.named_parameters()))

    def test_output_is_unrestricted_angle(self):
        with torch.no_grad():
            self.model.network[-1].weight.zero_()
            self.model.network[-1].bias.fill_(10 * np.pi)
        predictions = predict_angles(self.model, self.features)
        assert_allclose(predictions, np.full((2, 2), 10 * np.pi), atol=1e-13)
        self.assertEqual(predictions.dtype, np.dtype("float64"))

    def test_circular_loss_periodicity_and_exact_gradient(self):
        pred = torch.tensor([[0.2, -1.0], [2.3, 0.6], [-0.2, 0.9]], dtype=torch.float64, requires_grad=True)
        target = torch.tensor([[-0.4, 0.1], [1.3, 0.1], [-0.6, 0.4]], dtype=torch.float64)
        loss = circular_loss(pred, target)
        shifted = circular_loss(pred + 2 * np.pi, target - 4 * np.pi)
        self.assertAlmostEqual(float(loss.detach()), float(shifted.detach()), places=14)
        gradient, = torch.autograd.grad(loss, pred)
        assert_allclose(gradient.numpy(), torch.sin(pred.detach() - target).numpy() / 6, atol=1e-15)
        self.assertLess(float(circular_loss(target + 2 * np.pi, target)), 1e-28)
        small = torch.tensor([[1e-10, 1e-10]], dtype=torch.float64)
        self.assertGreater(float(circular_loss(small, torch.zeros_like(small))), 0)

    def test_circular_loss_rejects_silent_broadcasting(self):
        with self.assertRaisesRegex(ValueError, "identical nonempty shapes"):
            circular_loss(torch.zeros(2, dtype=torch.float64), torch.zeros((2, 1), dtype=torch.float64))
        with self.assertRaisesRegex(ValueError, "finite"):
            circular_loss(torch.tensor([[float("nan"), 0.0]]), torch.zeros((1, 2)))

    def test_checkpoint_roundtrip_and_eval_mode(self):
        before = predict_angles(self.model, self.features)
        torch.save(self.checkpoint(), self.path)
        rng_before = torch.random.get_rng_state().clone()
        restored, metadata = load_model(self.path)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng_before))
        self.assertFalse(restored.training)
        self.assertEqual(metadata["selected_epoch"], 12)
        self.assertNotIn("model_state_dict", metadata)
        assert_allclose(predict_angles(restored, self.features), before, rtol=0, atol=0)
        self.assertTrue(torch.equal(restored.lower_bounds, self.model.lower_bounds))

    def test_unsupported_schema_and_architecture_rejected(self):
        for key, value in (("layers", [3, 8, 1]), ("hidden_activation", "relu"), ("dtype", "float32")):
            with self.subTest(key=key):
                checkpoint = self.checkpoint()
                checkpoint["architecture"][key] = value
                torch.save(checkpoint, self.path)
                with self.assertRaisesRegex(ValueError, "unsupported checkpoint architecture"):
                    load_model(self.path)
        checkpoint = self.checkpoint()
        checkpoint["schema_version"] = 2
        torch.save(checkpoint, self.path)
        with self.assertRaisesRegex(ValueError, "schema_version"):
            load_model(self.path)

    def test_checkpoint_normalization_disagreement_rejected(self):
        checkpoint = self.checkpoint()
        checkpoint["input_bounds"]["hx_over_J"][1] = 1.1
        torch.save(checkpoint, self.path)
        with self.assertRaisesRegex(ValueError, "normalization buffers disagree"):
            load_model(self.path)

    def test_custom_hidden_widths_roundtrip_and_invalid_endpoints(self):
        model = EdgeBulkMLP(BOUNDS, layers=[3, 8, 6, 2])
        checkpoint = self.checkpoint()
        checkpoint["architecture"] = model.architecture
        checkpoint["model_state_dict"] = model.state_dict()
        torch.save(checkpoint, self.path)
        restored, _ = load_model(self.path)
        self.assertEqual(restored.layers, (3, 8, 6, 2))
        assert_allclose(predict_angles(restored, self.features), predict_angles(model, self.features),
                        rtol=0, atol=0)
        for layers in ([3, 8, 1], [2, 8, 2], [3, 0, 2], [3, True, 2], [3, 8.0, 2]):
            with self.subTest(layers=layers), self.assertRaisesRegex(ValueError, "layers"):
                EdgeBulkMLP(BOUNDS, layers=layers)

    def test_each_angle_component_has_its_own_periodicity(self):
        pred = torch.tensor([[0.3, -0.6], [0.8, 1.4]], dtype=torch.float64)
        target = torch.zeros_like(pred)
        shifts = torch.tensor([[2 * np.pi, -4 * np.pi], [0, 6 * np.pi]], dtype=torch.float64)
        self.assertAlmostEqual(float(circular_loss(pred + shifts, target)),
                               float(circular_loss(pred, target)), places=14)

    def test_checkpoint_dtype_and_nonfinite_weights_rejected(self):
        for replacement, expression in ((torch.zeros((32, 3), dtype=torch.float32), "float64"),
                                        (torch.full((32, 3), float("nan"), dtype=torch.float64), "nonfinite")):
            with self.subTest(expression=expression):
                checkpoint = self.checkpoint()
                checkpoint["model_state_dict"]["network.0.weight"] = replacement
                torch.save(checkpoint, self.path)
                with self.assertRaisesRegex(ValueError, expression):
                    load_model(self.path)

    def test_unsafe_checkpoint_object_is_not_loaded(self):
        checkpoint = self.checkpoint()
        checkpoint["custom"] = NonBuiltinMetadata()
        torch.save(checkpoint, self.path)
        with self.assertRaisesRegex(ValueError, "weights-only"):
            load_model(self.path)

    def test_prediction_rejects_bad_shape_nonfinite_or_outside_domain(self):
        for features, expression in ((np.zeros((2, 2)), "shape"),
                                     (np.array([[0.5, np.nan, 1.0]]), "finite"),
                                     (np.array([[1.01, 0.2, 1.0]]), "outside")):
            with self.subTest(expression=expression), self.assertRaisesRegex(ValueError, expression):
                predict_angles(self.model, features)
        self.assertTrue(self.model.training)

    def test_prediction_preserves_training_flag_and_accepts_read_only_array(self):
        self.features.setflags(write=False)
        output = predict_angles(self.model, self.features)
        self.assertEqual(output.shape, (2, 2))
        self.assertTrue(self.model.training)
        self.model.eval()
        predict_angles(self.model, self.features)
        self.assertFalse(self.model.training)


if __name__ == "__main__":
    unittest.main()
