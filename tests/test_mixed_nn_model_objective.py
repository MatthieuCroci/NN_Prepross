"""Independent gradient, memory-contract and reflection checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import numpy as np
import torch

from warmstart.angle_study.objective import ProductAngleObjective
from warmstart.patch_nn.objective import CachedPatchReward
from warmstart.mixed_nn.model import MixedChainNN, load_model, predict_angles
from warmstart.mixed_nn.objective import AnalyticPatchCase, StreamedPatchReward


def fixtures():
    rng = np.random.default_rng(2026111339)
    geometry = [{"interval": [0, 2], "indices": [2, 0]}, {"interval": [3, 5], "indices": [1, 3]}]
    complex_ops = []
    for _ in geometry:
        raw = rng.normal(size=(3, 2, 8, 8)) + 1j * rng.normal(size=(3, 2, 8, 8))
        complex_ops.append((raw + raw.conj().swapaxes(-1, -2)) / 6.)
    target = rng.normal(size=(3, 4)) / 10
    field = np.array([.03, .2, .7])
    cases, references = {}, []
    for i in range(3):
        operators = [np.array(a[i].real, dtype=np.float64, order="C", copy=True) for a in complex_ops]
        for operator in operators:
            operator.flags.writeable = False
        cases[str(i)] = {"id": str(i), "n": 6, "geometry": geometry, "operators": operators,
                         "target": target[i], "field_reward": field[i], "teacher_angles": np.zeros(6)}
        groups = [dict(interval=g["interval"], indices=g["indices"], operators=a[i]) for g, a in zip(geometry, complex_ops)]
        references.append(ProductAngleObjective(SimpleNamespace(n=6, observable_count=4, operator_groups=groups), target[i]))
    return cases, references, geometry, complex_ops, target, field


class MixedGradientTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cases, self.references, self.geometry, self.complex_ops, self.target, self.field = fixtures()
        self.store = SimpleNamespace(get_case=lambda key: self.cases[key])

    def test_analytic_features_and_derivatives_match_immutable_complex_reference(self):
        theta = np.array([.2, -.3, .5, .9, 1.3, -.7])
        objective = AnalyticPatchCase(self.cases["1"], validate_operators=True)
        expected, jacobian = self.references[1].features_and_jacobian(theta)
        actual, derivative = objective.features_and_jacobian(theta)
        np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-12)
        np.testing.assert_allclose(derivative, jacobian, rtol=2e-12, atol=2e-12)
        cost, gradient = objective.value_and_grad(theta)
        expected_cost, expected_gradient = self.references[1].value_and_grad(theta)
        self.assertAlmostEqual(cost, expected_cost, places=13)
        np.testing.assert_allclose(gradient, expected_gradient, rtol=2e-12, atol=2e-12)
        for site in range(6):
            shift = np.eye(6)[site] * 1e-6
            finite = (objective.value(theta + shift) - objective.value(theta - shift)) / 2e-6
            self.assertAlmostEqual(finite, gradient[site], delta=2e-9)
        for old, group in zip(self.cases["1"]["operators"], objective.operator_groups):
            self.assertTrue(np.shares_memory(old, group["operators"]))
        shifted = objective.value_and_grad(theta + 2 * np.pi * np.array([1, -2, 0, 3, 0, -1]))
        self.assertAlmostEqual(shifted[0], cost, places=12)
        np.testing.assert_allclose(shifted[1], gradient, atol=2e-12, rtol=2e-12)

    def test_custom_backward_matches_old_torch_for_repeated_ids_and_upstream_weights(self):
        ids = ["2", "0", "2", "1"]
        theta = torch.tensor(np.random.default_rng(29).normal(size=(4, 6)), dtype=torch.float64, requires_grad=True)
        objective = StreamedPatchReward(self.store)
        values = objective(theta, ids)
        saved = values.grad_fn.saved_tensors
        self.assertEqual(len(saved), 1)
        self.assertEqual(tuple(saved[0].shape), (4, 6))
        self.assertEqual(saved[0].numel() * saved[0].element_size(), 4 * 6 * 8)
        weights = torch.tensor([.3, -.7, .4, 1.1], dtype=torch.float64)
        actual, = torch.autograd.grad((values * weights).sum(), theta)
        old = CachedPatchReward([a.real.copy() for a in self.complex_ops], self.geometry, self.target, self.field)
        old_theta = theta.detach().clone().requires_grad_(True)
        expected_values = old(old_theta, torch.tensor([2, 0, 2, 1]))
        expected, = torch.autograd.grad((expected_values * weights).sum(), old_theta)
        torch.testing.assert_close(values.detach(), expected_values.detach(), atol=2e-12, rtol=2e-12)
        torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-12)
        self.assertEqual(objective.diagnostics()["owned_operator_bytes"], 0)
        self.assertEqual(objective.diagnostics()["maximum_saved_gradient_bytes"], 192)

    def test_raw_cost_floor_invalid_batch_and_first_order_scope(self):
        objective = StreamedPatchReward(self.store)
        theta = torch.full((2, 6), .4, dtype=torch.float64, requires_grad=True)
        self.cases["0"]["field_reward"] = 0.
        raw = objective.raw_costs(theta, ["0", "1"])
        scaled = objective(theta, ["0", "1"])
        torch.testing.assert_close(scaled, raw / torch.tensor([1e-12, .2], dtype=torch.float64))
        gradient, = torch.autograd.grad(raw.sum(), theta, create_graph=True)
        with self.assertRaises(RuntimeError):
            torch.autograd.grad(gradient.sum(), theta)
        with self.assertRaises(ValueError):
            objective(torch.zeros((2, 8), dtype=torch.float64), ["0", "1"])
        with self.assertRaises(ValueError):
            objective(torch.zeros((2, 6), dtype=torch.float32), ["0", "1"])
        with self.assertRaises(ValueError):
            objective(theta, ["0"])

    def test_streamed_physics_gradient_reaches_encoder_and_global_context(self):
        torch.manual_seed(31)
        model = MixedChainNN({"hx": [.2, 1.], "hz_sites": [.1, .3]})
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.normal_(0., .04)
        features = torch.tensor([[.6, .11, .19, .24, .18, .22, .16]], dtype=torch.float64)
        loss = StreamedPatchReward(self.store)(model(features), ["1"]).mean()
        loss.backward()
        self.assertGreater(float(model.encoder.weight.grad.abs().max()), 1e-10)
        self.assertGreater(float(model.context[0].weight.grad.abs().max()), 1e-10)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))


class MixedModelTests(unittest.TestCase):
    def test_nontrivial_reflection_all_declared_sizes_and_parameter_count(self):
        torch.manual_seed(44)
        model = MixedChainNN({"hx": [.2, 1.], "hz_sites": [.1, .3]})
        self.assertEqual(sum(p.numel() for p in model.parameters()), 74817)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.normal_(0., .04)
        rng = np.random.default_rng(45)
        for n in [6, 8, 12, 16, 20]:
            x = np.column_stack(([.4, .7], rng.uniform(.1, .3, (2, n))))
            reverse = x.copy(); reverse[:, 1:] = reverse[:, 1:][:, ::-1]
            actual = predict_angles(model, x)
            self.assertEqual(actual.shape, (2, n))
            np.testing.assert_allclose(predict_angles(model, reverse), actual[:, ::-1], atol=2e-12, rtol=2e-12)

    def test_zero_head_field_alignment_safe_roundtrip_and_declared_extrapolation(self):
        model = MixedChainNN({"hx": [.2, 1.], "hz_sites": [.1, .3]})
        x = np.array([[.6, .11, .18, .22, .15, .17, .26]])
        np.testing.assert_allclose(predict_angles(model, x), np.arctan2(x[:, :1], x[:, 1:]), atol=0, rtol=0)
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.pt"
            torch.save({"schema_version": 1, "architecture": model.architecture, "model_details": model.model_details,
                        "input_bounds": model.input_bounds, "model_state_dict": model.state_dict(),
                        "training_sizes": [6, 8, 12, 16, 20]}, path)
            restored, _ = load_model(path)
            np.testing.assert_array_equal(predict_angles(restored, x), predict_angles(model, x))
        out = np.column_stack((np.array([.6]), np.full((1, 22), .2)))
        with self.assertRaises(ValueError):
            predict_angles(model, out)
        with self.assertWarns(RuntimeWarning):
            self.assertEqual(predict_angles(model, out, allow_extrapolation=True).shape, (1, 22))

if __name__ == "__main__":
    unittest.main()
