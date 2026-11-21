"""Independent quantum expectation and derivative checks for NN training."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from warmstart.angle_study.objective import ProductAngleObjective
from warmstart.patch_nn.objective import CachedPatchReward


def fixture():
    rng = np.random.default_rng(2026111341)
    geometry = [dict(interval=(0, 2), indices=list(range(21))),
                dict(interval=(2, 4), indices=list(range(21, 42))),
                dict(interval=(4, 5), indices=list(range(42, 63)))]
    complex_operators = []
    for group in geometry:
        width = group["interval"][1] - group["interval"][0] + 1
        d = 2 ** width
        raw = rng.normal(size=(3, 21, d, d)) + 1j * rng.normal(size=(3, 21, d, d))
        complex_operators.append((raw + raw.conj().swapaxes(-1, -2)) / (2 * np.sqrt(d)))
    target = rng.normal(scale=.1, size=(3, 63))
    field = np.array([.04, .2, .7])
    references = []
    for index in range(3):
        groups = [dict(interval=g["interval"], indices=np.asarray(g["indices"]), operators=a[index])
                  for g, a in zip(geometry, complex_operators)]
        references.append(ProductAngleObjective(SimpleNamespace(n=6, observable_count=63,
                                                                operator_groups=groups), target[index]))
    return geometry, complex_operators, target, field, references


class CachedRewardTests(unittest.TestCase):
    def setUp(self):
        self.geometry, self.complex_operators, self.target, self.field, self.references = fixture()
        self.reward = CachedPatchReward([a.real.copy() for a in self.complex_operators],
                                       self.geometry, self.target, self.field, floor=1e-12)
        self.indices = torch.tensor([2, 0, 2, 1], dtype=torch.long)
        self.theta = torch.tensor(np.random.default_rng(92).normal(size=(4, 6)),
                                  dtype=torch.float64, requires_grad=True)

    def test_batched_raw_cost_and_gradient_match_complex_numpy_reference(self):
        raw = self.reward.raw_costs(self.theta, self.indices)
        gradient, = torch.autograd.grad(raw.sum(), self.theta)
        expected = [self.references[i].value_and_grad(theta)
                    for i, theta in zip(self.indices.tolist(), self.theta.detach().numpy())]
        np.testing.assert_allclose(raw.detach().numpy(), [r[0] for r in expected], rtol=2e-12, atol=2e-13)
        np.testing.assert_allclose(gradient.detach().numpy(), [r[1] for r in expected], rtol=2e-11, atol=2e-12)
        # The imaginary antisymmetric parts are not zero in this fixture:
        # dropping them is valid because all prepared product kets are real.
        self.assertGreater(max(np.max(abs(a.imag)) for a in self.complex_operators), .1)

    def test_normalized_mean_has_correct_per_instance_and_batch_factors(self):
        values = self.reward(self.theta, self.indices)
        gradient, = torch.autograd.grad(values.mean(), self.theta)
        expected = [self.references[i].value_and_grad(theta)
                    for i, theta in zip(self.indices.tolist(), self.theta.detach().numpy())]
        denominators = self.field[self.indices.numpy()]
        np.testing.assert_allclose(values.detach().numpy(), np.array([r[0] for r in expected]) / denominators,
                                   rtol=2e-12, atol=2e-12)
        np.testing.assert_allclose(gradient.detach().numpy(), np.array([r[1] for r in expected]) / denominators[:, None] / 4,
                                   rtol=2e-11, atol=2e-11)

    def test_finite_difference_and_independent_angle_periodicity(self):
        value = self.reward.raw_costs(self.theta, self.indices).sum()
        gradient, = torch.autograd.grad(value, self.theta)
        x = self.theta.detach().clone()
        for row, site in [(0, 0), (1, 2), (2, 5), (3, 3)]:
            plus, minus = x.clone(), x.clone()
            plus[row, site] += 1e-6
            minus[row, site] -= 1e-6
            finite = (self.reward.raw_costs(plus, self.indices).sum()
                      - self.reward.raw_costs(minus, self.indices).sum()) / 2e-6
            self.assertAlmostEqual(float(finite), float(gradient[row, site]), delta=2e-8)
        shifted = x + 2 * np.pi * torch.tensor([[1, 0, -2, 3, 0, -1]], dtype=torch.float64)
        shifted.requires_grad_(True)
        other = self.reward.raw_costs(shifted, self.indices)
        other_gradient, = torch.autograd.grad(other.sum(), shifted)
        np.testing.assert_allclose(other.detach(), self.reward.raw_costs(x, self.indices).detach(), rtol=2e-12, atol=2e-12)
        np.testing.assert_allclose(other_gradient.detach(), gradient.detach(), rtol=2e-11, atol=2e-12)

    def test_fixed_denominator_floor_and_repeated_index_independence(self):
        field = np.array([0., 1e-14, .7])
        reward = CachedPatchReward([a.real.copy() for a in self.complex_operators],
                                   self.geometry, self.target, field, floor=1e-12)
        x = self.theta.detach()
        raw, normalized = reward.raw_costs(x, self.indices), reward(x, self.indices)
        expected = raw / torch.tensor(np.maximum(field[self.indices], 1e-12))
        torch.testing.assert_close(normalized, expected, rtol=1e-12, atol=1e-12)
        repeated = torch.tensor([2, 2], dtype=torch.long)
        same_theta = x[:1].repeat(2, 1).requires_grad_(True)
        outputs = reward(same_theta, repeated)
        one_gradient, = torch.autograd.grad(outputs[0], same_theta)
        torch.testing.assert_close(outputs[0], outputs[1])
        torch.testing.assert_close(one_gradient[1], torch.zeros(6, dtype=torch.float64))
        self.assertFalse(any(parameter.requires_grad for parameter in reward.parameters()))

    def test_physics_gradient_reaches_model_parameters(self):
        from warmstart.patch_nn.model import ReflectionChainNN
        torch.manual_seed(94)
        model = ReflectionChainNN(input_bounds={"hx": [.2, 1.], "hz_sites": [.1, .3]},
                                  width=32, depth=5).double()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.normal_(mean=0., std=.08)
        features = torch.tensor([[.6, .11, .18, .25, .12, .28, .2],
                                 [.8, .22, .14, .19, .26, .16, .11]], dtype=torch.float64)
        loss = self.reward(model(features), torch.tensor([0, 1])).mean()
        loss.backward()
        parameters = [(p, p.grad.detach().clone()) for p in model.parameters() if p.grad is not None]
        self.assertTrue(parameters)
        self.assertTrue(all(torch.isfinite(g).all() for _, g in parameters))
        self.assertGreater(float(model.encoder.weight.grad.abs().max()), 1e-10)
        parameter, gradient = max(parameters, key=lambda pair: float(pair[1].abs().max()))
        flat_index = int(gradient.abs().argmax())
        self.assertGreater(float(gradient.reshape(-1)[flat_index].abs()), 1e-10)
        original = float(parameter.detach().reshape(-1)[flat_index])
        values = []
        with torch.no_grad():
            for delta in [1e-6, -1e-6]:
                parameter.reshape(-1)[flat_index] = original + delta
                values.append(float(self.reward(model(features), torch.tensor([0, 1])).mean()))
            parameter.reshape(-1)[flat_index] = original
        self.assertAlmostEqual((values[0] - values[1]) / 2e-6,
                               float(gradient.reshape(-1)[flat_index]), delta=2e-6)

    def test_small_real_sampler_matches_frozen_objective_with_separate_thermal_target(self):
        from warmstart.krylov_patch.backend import DynamicsEvaluator, thermal_targets
        hx, hz = .6, [.11, .19, .29]
        dynamics = DynamicsEvaluator(hx, hz, .75, buffer=0, tau=4.)
        target = thermal_targets(hx, hz, .75, buffer=2).target
        reference = ProductAngleObjective(dynamics, target)
        field_angles = np.arctan2(hx, hz)
        field_reward = reference.value(field_angles)
        geometry = [dict(interval=g["interval"], indices=g["indices"].tolist())
                    for g in dynamics.operator_groups]
        operators = [g["operators"].real[None].copy() for g in dynamics.operator_groups]
        reward = CachedPatchReward(operators, geometry, target[None], [field_reward])
        angles = torch.tensor([[.4, .7, 1.1]], dtype=torch.float64, requires_grad=True)
        value = reward(angles, torch.tensor([0]))
        gradient, = torch.autograd.grad(value.sum(), angles)
        expected_value, expected_gradient = reference.value_and_grad(angles.detach().numpy()[0])
        self.assertAlmostEqual(float(value.detach()[0]), expected_value / field_reward, delta=2e-12)
        np.testing.assert_allclose(gradient.detach().numpy()[0], expected_gradient / field_reward,
                                   atol=2e-11, rtol=2e-11)


if __name__ == "__main__":
    unittest.main()
