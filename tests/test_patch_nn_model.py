"""Structural tests for the shared reflection-equivariant control policy."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from warmstart.patch_nn.model import ReflectionChainNN, load_model, predict_angles


class ReflectionModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2026111342)
        self.model = ReflectionChainNN(input_bounds={"hx": [.2, 1.], "hz_sites": [.1, .3]},
                                       width=32, depth=5).double()
        # The production head starts at zero. Exercise actual message passing,
        # rather than obtaining a vacuous symmetry check of the field baseline.
        with torch.no_grad():
            for parameter in self.model.parameters():
                parameter.normal_(mean=0., std=.08)
        self.features = torch.tensor([[.6, .11, .18, .25, .12, .28, .2],
                                      [.8, .22, .14, .19, .26, .16, .11]], dtype=torch.float64)

    def test_architecture_size_and_reflection_on_nonuniform_chains(self):
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 10561)
        predicted = self.model(self.features)
        reflected = torch.cat((self.features[:, :1], self.features[:, 1:].flip(1)), dim=1)
        self.assertEqual(tuple(predicted.shape), (2, 6))
        torch.testing.assert_close(self.model(reflected), predicted.flip(1), atol=2e-12, rtol=2e-12)
        torch.testing.assert_close(self.model.forward_chain(self.features[:, 0], self.features[:, 1:]),
                                   predicted, atol=0, rtol=0)

    def test_shared_rule_handles_other_lengths_and_symmetric_inputs(self):
        # A structural check only: this does not establish useful size transfer.
        for n in (2, 4, 10):
            hz = torch.linspace(.11, .29, n, dtype=torch.float64)[None, :]
            hx = torch.tensor([.53], dtype=torch.float64)
            predicted = self.model.forward_chain(hx, hz)
            self.assertEqual(tuple(predicted.shape), (1, n))
            torch.testing.assert_close(self.model.forward_chain(hx, hz.flip(1)), predicted.flip(1),
                                       atol=2e-12, rtol=2e-12)
        hz = torch.tensor([[.11, .18, .27, .27, .18, .11]], dtype=torch.float64)
        symmetric = self.model.forward_chain(torch.tensor([.6], dtype=torch.float64), hz)
        torch.testing.assert_close(symmetric, symmetric.flip(1), atol=2e-12, rtol=2e-12)

    def test_zero_residual_is_positive_field_aligned_angle(self):
        with torch.no_grad():
            for parameter in self.model.parameters():
                parameter.zero_()
        expected = torch.atan2(self.features[:, :1], self.features[:, 1:])
        torch.testing.assert_close(self.model(self.features), expected, atol=2e-15, rtol=2e-15)
        self.assertTrue(torch.all((expected > 0) & (expected < np.pi / 2)))

    def test_reflection_equivariance_of_input_gradients(self):
        original = self.features.clone().requires_grad_(True)
        reverse = torch.cat((original.detach()[:, :1], original.detach()[:, 1:].flip(1)), dim=1)
        reverse.requires_grad_(True)
        weights = torch.arange(1, 7, dtype=torch.float64)[None, :]
        grad, = torch.autograd.grad((self.model(original) * weights).sum(), original)
        reflected_grad, = torch.autograd.grad((self.model(reverse) * weights.flip(1)).sum(), reverse)
        torch.testing.assert_close(reflected_grad[:, 0], grad[:, 0], atol=3e-11, rtol=3e-11)
        torch.testing.assert_close(reflected_grad[:, 1:], grad[:, 1:].flip(1), atol=3e-11, rtol=3e-11)

    def test_safe_checkpoint_roundtrip_and_declared_normalization(self):
        checkpoint = {"schema_version": 1, "architecture": self.model.architecture,
                      "input_bounds": self.model.input_bounds, "model_state_dict": self.model.state_dict(),
                      "seed": 91, "epoch": 7}
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.pt"
            torch.save(checkpoint, path)
            restored, metadata = load_model(path)
            np.testing.assert_array_equal(predict_angles(restored, self.features.numpy()),
                                          predict_angles(self.model, self.features.numpy()))
            self.assertEqual(metadata["seed"], 91)
            self.assertNotIn("model_state_dict", metadata)
            checkpoint["model_state_dict"]["bounds_low"] = torch.tensor([.0, .0], dtype=torch.float64)
            torch.save(checkpoint, path)
            with self.assertRaises(ValueError):
                load_model(path)


if __name__ == "__main__":
    unittest.main()
