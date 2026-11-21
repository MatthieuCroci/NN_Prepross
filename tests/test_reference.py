"""Independent physical and differentiation checks, run with unittest."""

import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.linalg import expm

from warm_start import build_problem, product_density, trace_distance


class PhysicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.problem = build_problem(n=3, hx=0.7, hz=0.2, beta=1.0)
        cls.angles = np.array([[0.4, 0.1], [1.2, -0.3], [0.8, 0.9]])
        cls.rho = product_density(cls.angles)

    def test_product_preparation(self):
        assert_allclose(np.trace(self.rho), 1, atol=1e-14)
        assert_allclose(self.rho @ self.rho, self.rho, atol=1e-14)
        zero = product_density(np.zeros((3, 2)))
        expected = np.zeros((8, 8))
        expected[0, 0] = 1
        assert_allclose(zero, expected)
        plus = product_density(np.tile([np.pi / 2, 0.0], (3, 1)))
        assert_allclose(plus, np.ones((8, 8)) / 8, atol=1e-14)

    def test_generator_against_direct_matrix_action(self):
        p = self.problem
        rng = np.random.default_rng(13)
        matrix = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
        action = -1j * (p.coherent @ matrix - matrix @ p.coherent)
        for jump in p.jumps:
            square = jump.conj().T @ jump
            action += jump @ matrix @ jump.conj().T - (square @ matrix + matrix @ square) / 2
        assert_allclose((p.liouvillian @ matrix.reshape(-1)).reshape(8, 8), action, atol=1e-13)

    def test_sampler_across_representative_instances(self):
        for n, hx, hz, beta in [(1, .7, .2, 1), (2, .2, 0, .5),
                                (3, .7, .2, 1), (3, 1.2, .4, 3)]:
            with self.subTest(n=n, hx=hx, hz=hz, beta=beta):
                p = build_problem(n=n, hx=hx, hz=hz, beta=beta)
                d = 2 ** n
                sigma = expm(-beta * p.hamiltonian)
                sigma /= np.trace(sigma)
                assert_allclose(p.gibbs, sigma, atol=2e-13)
                assert_allclose(p.liouvillian @ np.diag(p.gibbs_eigenvalues).reshape(-1), 0, atol=1e-12)
                assert_allclose(np.eye(d).reshape(-1) @ p.liouvillian, 0, atol=1e-12)
                self.assertEqual(p.diagnostics["zero_modes_at_tolerance"], 1)
                self.assertLess(p.diagnostics["parent_hermiticity_relative_error"], 1e-10)
                self.assertGreater(p.gap, 0)

    def test_channel_complete_positivity(self):
        p = build_problem(n=2)
        d = 4
        channel = expm(0.7 * p.liouvillian)
        # C-order E_ab,ij -> Choi_ia,jb, independently of spectral evolution.
        choi = channel.reshape(d, d, d, d).transpose(2, 0, 3, 1).reshape(d*d, d*d)
        assert_allclose(choi, choi.conj().T, atol=1e-13)
        self.assertGreater(np.linalg.eigvalsh(choi).min(), -1e-12)
        output_trace = np.einsum("iaja->ij", choi.reshape(d, d, d, d))
        assert_allclose(output_trace, np.eye(d), atol=1e-12)

    def test_evolution_and_spectral_loss_against_direct_exponential(self):
        p = self.problem
        energy_rho = p.energy_vectors.conj().T @ self.rho @ p.energy_vectors
        for time in [0, .3, 1.0 / p.gap]:
            with self.subTest(time=time):
                evolved_e = (expm(time * p.liouvillian) @ energy_rho.reshape(-1)).reshape(8, 8)
                direct = p.energy_vectors @ evolved_e @ p.energy_vectors.conj().T
                assert_allclose(p.evolve(self.rho, time), direct, atol=2e-12)
                residual = (evolved_e - np.diag(p.gibbs_eigenvalues)) / p.scale
                expected = np.linalg.norm(residual) ** 2
                self.assertAlmostEqual(p.spectral_loss(self.rho, [time]), expected, delta=2e-11)
                self.assertLessEqual(trace_distance(direct, p.gibbs), .5 * np.sqrt(expected) + 1e-12)
                self.assertGreater(np.linalg.eigvalsh(direct).min(), -1e-12)

    def test_stationary_state_and_hitting_time(self):
        p = self.problem
        self.assertLess(p.spectral_loss(p.gibbs, [0, 1]), 1e-25)
        self.assertEqual(p.hitting_time(p.gibbs), 0)
        epsilon = .01
        time = p.hitting_time(self.rho, epsilon)
        self.assertAlmostEqual(trace_distance(p.evolve(self.rho, time), p.gibbs), epsilon, places=10)
        distances = [trace_distance(p.evolve(self.rho, t), p.gibbs) for t in np.linspace(0, time, 10)]
        self.assertTrue(np.all(np.diff(distances) <= 1e-12))

    def test_loss_is_invariant_under_degenerate_mode_basis(self):
        # Exactly degenerate local Pauli relaxation at H=0, beta>0.
        p = build_problem(n=1, hx=0, hz=0, beta=1)
        rho = product_density([[.7, -.2]])
        self.assertLess(np.ptp(p.decay_rates[1:]), 1e-14)
        before = p.spectral_loss(rho, [.2, 1])
        rng = np.random.default_rng(9)
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
        p.modes[:, 1:] = p.modes[:, 1:] @ rotation
        self.assertAlmostEqual(before, p.spectral_loss(rho, [.2, 1]), places=13)

    def test_invalid_input_is_rejected(self):
        for arguments in [dict(beta=0), dict(n=0), dict(hx=np.nan), dict(beta=100)]:
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                build_problem(**arguments)
        with self.assertRaises(ValueError):
            self.problem.spectral_loss(self.rho, [-1])
        with self.assertRaises(ValueError):
            self.problem.spectral_loss(self.rho, [1], weights=[0])
        with self.assertRaises(ValueError):
            self.problem.spectral_loss(2 * self.problem.gibbs, [1])


class DifferentiationTests(unittest.TestCase):
    def test_torch_loss_matches_reference_and_gradient(self):
        import torch
        from torch_objective import SpectralObjective, product_density as torch_density

        p = build_problem(n=3, hx=.7, hz=.2, beta=1)
        angles = torch.tensor([[.4, .1], [1.2, -.3], [.8, .9]], dtype=torch.float64, requires_grad=True)
        objective = SpectralObjective(p, [.2, 1.3], weights=[1, 2])
        rho = product_density(angles.detach().numpy())
        assert_allclose(torch_density(angles).detach().numpy(), rho, atol=1e-14)
        self.assertAlmostEqual(objective(angles).item(), p.spectral_loss(rho, [.2, 1.3], [1, 2]), places=11)
        self.assertTrue(torch.autograd.gradcheck(objective, (angles,), eps=1e-6, atol=1e-5, rtol=1e-4))
        loss = objective(angles)
        gradient, = torch.autograd.grad(loss, angles)
        trial = angles.detach() - 1e-5 * gradient
        self.assertLess(objective(trial).item(), loss.item())


if __name__ == "__main__":
    unittest.main()
