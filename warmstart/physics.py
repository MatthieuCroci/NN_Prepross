"""Small-system reference physics for learned product-state initialization.

All superoperators use C-order (row-major) vectorization in the energy basis.
The generator acts on states, not observables. J=1 fixes the energy unit.
Dense calculations here are reference tools, not a scalable quantum algorithm.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq


PAULI = {
    "x": np.array([[0, 1], [1, 0]], dtype=complex),
    "y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "z": np.diag([1.0, -1.0]).astype(complex),
}


def site_operator(axis, site, n):
    result = np.ones((1, 1), dtype=complex)
    for i in range(n):
        result = np.kron(result, PAULI[axis] if i == site else np.eye(2))
    return result


def product_density(angles):
    """Angles have shape (n, 2), with each row (theta, phi)."""
    angles = np.asarray(angles, dtype=float)
    if angles.ndim != 2 or angles.shape[1] != 2 or len(angles) == 0:
        raise ValueError("angles must have shape (n, 2), n >= 1")
    if not np.isfinite(angles).all():
        raise ValueError("angles must be finite")
    psi = np.ones(1, dtype=complex)
    for theta, phi in angles:
        local = np.array([
            np.cos(theta / 2) * np.exp(-0.5j * phi),
            np.sin(theta / 2) * np.exp(0.5j * phi),
        ])
        psi = np.kron(psi, local)
    return np.outer(psi, psi.conj())


def trace_distance(rho, sigma):
    delta = np.asarray(rho) - np.asarray(sigma)
    if not np.allclose(delta, delta.conj().T, atol=1e-10, rtol=1e-10):
        raise ValueError("trace_distance expects Hermitian matrices")
    return float(np.abs(np.linalg.eigvalsh((delta + delta.conj().T) / 2)).sum() / 2)


def horizon_weights(times, weights=None):
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or not len(times) or not np.isfinite(times).all() or (times < 0).any():
        raise ValueError("times must be a nonempty finite nonnegative vector")
    weights = np.ones_like(times) if weights is None else np.asarray(weights, dtype=float)
    if (weights.shape != times.shape or not np.isfinite(weights).all()
            or (weights < 0).any() or weights.sum() <= 0):
        raise ValueError("weights must match times, be nonnegative, and have positive sum")
    return times, weights / weights.sum()


@dataclass
class SpectralProblem:
    n: int
    hx: float
    hz: float
    beta: float
    hamiltonian: np.ndarray
    energy_vectors: np.ndarray
    gibbs_eigenvalues: np.ndarray
    jumps: np.ndarray
    coherent: np.ndarray
    liouvillian: np.ndarray
    parent: np.ndarray
    decay_rates: np.ndarray
    modes: np.ndarray
    diagnostics: dict

    @property
    def gibbs(self):
        return (self.energy_vectors * self.gibbs_eigenvalues) @ self.energy_vectors.conj().T

    @property
    def gap(self):
        return float(self.decay_rates[1])

    @property
    def scale(self):
        """Entrywise scale implementing S(X)=sigma^(1/4) X sigma^(1/4)."""
        quarter = self.gibbs_eigenvalues ** 0.25
        return np.outer(quarter, quarter)

    def transformed_residual(self, rho):
        rho = np.asarray(rho, dtype=complex)
        if rho.shape != self.hamiltonian.shape:
            raise ValueError("rho has wrong dimension")
        if (not np.isfinite(rho).all()
                or not np.allclose(rho, rho.conj().T, atol=1e-10, rtol=0)
                or abs(np.trace(rho) - 1) > 1e-10
                or np.linalg.eigvalsh(rho).min() < -1e-10):
            raise ValueError("rho must be a normalized positive Hermitian density matrix")
        energy_rho = self.energy_vectors.conj().T @ rho @ self.energy_vectors
        return (energy_rho - np.diag(self.gibbs_eigenvalues)) / self.scale

    def coefficients(self, rho):
        return self.modes.conj().T @ self.transformed_residual(rho).reshape(-1)

    def spectral_loss(self, rho, times, weights=None):
        times, weights = horizon_weights(times, weights)
        spectral_weights = weights @ np.exp(-2 * np.outer(times, self.decay_rates))
        spectral_weights[0] = 0.0
        return float(spectral_weights @ np.abs(self.coefficients(rho)) ** 2)

    def evolve(self, rho, time):
        if not np.isfinite(time) or time < 0:
            raise ValueError("time must be finite and nonnegative")
        coefficients = self.coefficients(rho)
        transformed = (self.modes @ (np.exp(-time * self.decay_rates) * coefficients)).reshape(
            self.hamiltonian.shape
        )
        energy_rho = np.diag(self.gibbs_eigenvalues) + self.scale * transformed
        return self.energy_vectors @ energy_rho @ self.energy_vectors.conj().T

    def hitting_time(self, rho, epsilon=1e-2):
        if not 0 < epsilon < 1:
            raise ValueError("epsilon must be between zero and one")
        def residual(time):
            return trace_distance(self.evolve(rho, time), self.gibbs) - epsilon
        if residual(0.0) <= 0:
            return 0.0
        upper = 1.0 / self.gap
        for _ in range(40):
            if residual(upper) <= 0:
                return float(brentq(residual, 0.0, upper, xtol=1e-10, rtol=1e-10))
            upper *= 2
        raise RuntimeError("Could not bracket the trace-distance hitting time")


def build_problem(n=3, hx=0.7, hz=0.2, beta=1.0):
    """Build and check the proposed Gaussian KMS sampler at one instance.

    Numerical uniqueness/positivity checks apply to this instance only. They
    do not certify a whole parameter domain. Very ill-conditioned Gibbs states
    are deliberately rejected; double precision cannot support every beta.
    """
    if not isinstance(n, int) or not 1 <= n <= 5:
        raise ValueError("This dense reference supports integer n from 1 to 5")
    if not np.isfinite([hx, hz, beta]).all() or beta <= 0:
        raise ValueError("Finite fields and beta > 0 are required")
    d = 2 ** n
    local = {(a, i): site_operator(a, i, n) for a in PAULI for i in range(n)}
    hamiltonian = np.zeros((d, d), dtype=complex)
    for i in range(n):
        hamiltonian -= hx * local["x", i] + hz * local["z", i]
        if i + 1 < n:
            hamiltonian -= local["z", i] @ local["z", i + 1]
    energies, vectors = np.linalg.eigh(hamiltonian)
    probabilities = np.exp(-beta * (energies - energies[0]))
    probabilities /= probabilities.sum()
    if probabilities.min() < 1e-14:
        raise ValueError("Gibbs state too ill-conditioned for this double-precision reference")

    frequency = beta * (energies[:, None] - energies[None, :])
    filtered = np.exp(-(frequency + 1) ** 2 / 8 + 1 / 8)
    proposals = [local[a, i] / np.sqrt(3 * n) for i in range(n) for a in PAULI]
    jumps = np.array([filtered * (vectors.conj().T @ a @ vectors) for a in proposals])
    r = sum((jump.conj().T @ jump for jump in jumps)) / 2
    coherent = 1j * np.tanh(frequency / 4) * r
    identity = np.eye(d)
    generator = -1j * (np.kron(coherent, identity) - np.kron(identity, coherent.T))
    for jump in jumps:
        square = jump.conj().T @ jump
        generator += np.kron(jump, jump.conj())
        generator -= (np.kron(square, identity) + np.kron(identity, square.T)) / 2

    scale = np.outer(probabilities ** 0.25, probabilities ** 0.25).reshape(-1)
    raw_parent = -generator * scale[None, :] / scale[:, None]
    parent_norm = max(1.0, float(np.linalg.norm(raw_parent)))
    hermitian_error = float(np.linalg.norm(raw_parent - raw_parent.conj().T) / parent_norm)
    stationarity_error = float(np.linalg.norm(generator @ np.diag(probabilities).reshape(-1)))
    trace_error = float(np.linalg.norm(identity.reshape(-1) @ generator))
    if max(hermitian_error, stationarity_error, trace_error) > 1e-9:
        raise ArithmeticError("Sampler failed stationarity, trace-preservation, or KMS check")
    # Symmetrize only after checking the unsymmetrized transform.
    parent = (raw_parent + raw_parent.conj().T) / 2
    rates, modes = np.linalg.eigh(parent)
    tolerance = 1e-10 * max(1.0, float(np.max(np.abs(rates))))
    if abs(rates[0]) > tolerance or rates[1] <= tolerance:
        raise ArithmeticError("Expected exactly one numerically resolved zero mode")
    zero_vector = np.diag(np.sqrt(probabilities)).reshape(-1)
    zero_residual = float(np.linalg.norm(parent @ zero_vector))
    kernel_alignment_error = float(np.linalg.norm(zero_vector - modes[:, 0] * np.vdot(modes[:, 0], zero_vector)))
    gap_relative_error = float(max(np.linalg.norm(raw_parent - raw_parent.conj().T) / 2,
                                   zero_residual, abs(rates[0])) / rates[1])
    if gap_relative_error > 1e-6 or kernel_alignment_error > 1e-6:
        raise ArithmeticError("Numerical construction error is too large relative to the gap")
    rates[0] = 0.0  # Remove only the checked roundoff-sized stationary eigenvalue.
    diagnostics = {
        "stationarity_error": stationarity_error,
        "trace_preservation_error": trace_error,
        "parent_hermiticity_relative_error": hermitian_error,
        "parent_zero_mode_error": zero_residual,
        "kernel_alignment_error": kernel_alignment_error,
        "construction_error_relative_to_gap": gap_relative_error,
        "gibbs_min_eigenvalue": float(probabilities.min()),
        "gap": float(rates[1]),
        "zero_modes_at_tolerance": int(np.count_nonzero(np.abs(rates) <= tolerance)),
        "spectral_tolerance": tolerance,
    }
    return SpectralProblem(n, hx, hz, beta, hamiltonian, vectors, probabilities,
                           jumps, coherent, generator, parent, rates, modes, diagnostics)
