"""Differentiable product-state controls for a precomputed KMS spectrum.

The spectral data are constants: this module never differentiates through an
eigensolver.  Arrays use the energy basis and C-order (row-major) vectorization.
Move the module to a device with ``objective.to(device)``; calculations use
float64 angles and complex128 matrices.
"""

from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np
import torch
from torch import nn


class _SpectralProblemLike(Protocol):
    n: int
    energy_vectors: np.ndarray
    gibbs_eigenvalues: np.ndarray
    decay_rates: np.ndarray
    modes: np.ndarray


def _constant(value: object, dtype: torch.dtype, name: str) -> torch.Tensor:
    """Copy NumPy data, including read-only arrays, into a constant tensor."""
    array = np.array(value, copy=True)
    if dtype == torch.float64 and np.iscomplexobj(array):
        raise ValueError(f"{name} must be real")
    tensor = torch.as_tensor(array, dtype=dtype)
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{name} must contain only finite values")
    return tensor


def _validate_angles(angles: torch.Tensor) -> None:
    if not isinstance(angles, torch.Tensor):
        raise TypeError("angles must be a torch.Tensor")
    if not angles.is_floating_point():
        raise TypeError("angles must have a real floating-point dtype")
    if angles.ndim != 2 or angles.shape[1] != 2 or angles.shape[0] < 1:
        raise ValueError("angles must have shape (n, 2), with n >= 1")
    if not bool(torch.isfinite(angles).all()):
        raise ValueError("angles must contain only finite values")


def product_density(angles: torch.Tensor) -> torch.Tensor:
    """Return the pure product density matrix for ``angles[i] = (theta, phi)``.

    Each local ket is ``Rz(phi) Ry(theta) |0>``.  The first qubit is the
    leftmost Kronecker factor.  Real floating-point inputs are promoted to
    float64 without detaching their gradients; the result is complex128 on
    the input device.
    """
    _validate_angles(angles)
    angles = angles.to(dtype=torch.float64)
    theta, phi = angles.unbind(dim=1)
    local_kets = torch.stack(
        (
            torch.cos(theta / 2) * torch.exp(-0.5j * phi),
            torch.sin(theta / 2) * torch.exp(0.5j * phi),
        ),
        dim=1,
    )
    ket = torch.ones(1, dtype=torch.complex128, device=angles.device)
    for local_ket in local_kets:
        ket = (ket[:, None] * local_ket[None, :]).reshape(-1)
    return ket[:, None] * ket.conj()[None, :]


class SpectralObjective(nn.Module):
    """Weighted average of squared KMS distances at fixed evolution times.

    ``problem`` supplies a validated KMS spectral problem with a unique
    stationary mode first.  Its columns ``modes[:, k]`` are Hilbert--Schmidt
    orthonormal eigenmodes in the energy basis, flattened in C order; their
    decay rates are sorted increasingly.  This class checks dimensions and
    scalar domains, but does not independently certify detailed balance or
    eigenvector correctness.

    For ``x = sigma**(-1/4) (rho - sigma) sigma**(-1/4)``, the objective is
    ``sum_j weights[j] sum_{k>0} exp(-2*decay_rates[k]*times[j]) |c_k|**2``,
    where ``c = modes.conj().T @ vec(x)`` and the weights sum to one.
    Default weights average the horizons uniformly.  Explicit nonnegative
    weights are normalized by their positive total.
    The spectral weights are precomputed; forward calls only differentiate
    the product-state preparation.  This smooth objective is a proxy for
    trace-distance relaxation time, not that relaxation time itself.
    """

    def __init__(
        self,
        problem: _SpectralProblemLike,
        times: float | Sequence[float] | np.ndarray,
        weights: Sequence[float] | np.ndarray | None = None,
    ) -> None:
        super().__init__()
        if isinstance(problem.n, (bool, np.bool_)) or not isinstance(
            problem.n, (int, np.integer)
        ) or problem.n < 1:
            raise ValueError("problem.n must be a positive integer")
        self.n = int(problem.n)
        dimension = 2**self.n
        vectors = _constant(problem.energy_vectors, torch.complex128, "energy_vectors")
        gibbs = _constant(problem.gibbs_eigenvalues, torch.float64, "gibbs_eigenvalues")
        rates = _constant(problem.decay_rates, torch.float64, "decay_rates")
        modes = _constant(problem.modes, torch.complex128, "modes")
        expected_shapes = (
            (vectors, (dimension, dimension), "energy_vectors"),
            (gibbs, (dimension,), "gibbs_eigenvalues"),
            (rates, (dimension**2,), "decay_rates"),
            (modes, (dimension**2, dimension**2), "modes"),
        )
        for tensor, shape, name in expected_shapes:
            if tuple(tensor.shape) != shape:
                raise ValueError(f"{name} must have shape {shape}")
        if not bool((gibbs > 0).all()) or not bool(
            torch.isclose(gibbs.sum(), torch.tensor(1.0, dtype=torch.float64), atol=1e-12, rtol=1e-10)
        ):
            raise ValueError("gibbs_eigenvalues must be strictly positive and sum to one")
        zero_tolerance = 64 * torch.finfo(torch.float64).eps * max(
            1.0, float(rates.abs().max())
        )
        if abs(float(rates[0])) > zero_tolerance:
            raise ValueError("the first decay rate must be the zero stationary mode")
        if not bool((rates[1:] > 0).all()):
            raise ValueError("all nonstationary decay rates must be positive")
        if bool((rates[1:] < rates[:-1] - zero_tolerance).any()):
            raise ValueError("decay_rates must be sorted increasingly")
        rates[0] = 0.0

        horizons = _constant(times, torch.float64, "times")
        if horizons.ndim == 0:
            horizons = horizons.unsqueeze(0)
        if horizons.ndim != 1 or horizons.numel() == 0 or bool((horizons < 0).any()):
            raise ValueError("times must be a nonempty one-dimensional sequence of nonnegative values")
        if weights is None:
            horizon_weights = torch.full_like(horizons, 1.0 / horizons.numel())
        else:
            horizon_weights = _constant(weights, torch.float64, "weights")
            if horizon_weights.shape != horizons.shape:
                raise ValueError("weights must have the same shape as times")
            if bool((horizon_weights < 0).any()):
                raise ValueError("weights must be nonnegative")
            weight_sum = horizon_weights.sum()
            if not bool(torch.isfinite(weight_sum)) or float(weight_sum) <= 0:
                raise ValueError("weights must have a finite, positive total")
            horizon_weights = horizon_weights / weight_sum
        spectral_weights = (
            horizon_weights[:, None] * torch.exp(-2 * horizons[:, None] * rates[None, :])
        ).sum(dim=0)
        spectral_weights[0] = 0.0
        inverse_quarters = gibbs.pow(-0.25)

        self.register_buffer("energy_vectors", vectors)
        self.register_buffer("gibbs_eigenvalues", gibbs)
        self.register_buffer("decay_rates", rates)
        self.register_buffer("modes", modes)
        self.register_buffer("times", horizons)
        self.register_buffer("weights", horizon_weights)
        self.register_buffer("spectral_weights", spectral_weights)
        self.register_buffer(
            "inverse_quarter_product", inverse_quarters[:, None] * inverse_quarters[None, :]
        )
        self.register_buffer("stationary_image", torch.diag(gibbs.sqrt()).to(torch.complex128))

    def coefficients(self, angles: torch.Tensor) -> torch.Tensor:
        """Return all mode coefficients, including the numerical zero-mode residual."""
        _validate_angles(angles)
        if angles.shape[0] != self.n:
            raise ValueError(f"angles must have shape ({self.n}, 2)")
        if angles.device != self.energy_vectors.device:
            raise ValueError("angles and the objective buffers must be on the same device")
        rho = product_density(angles)
        energy_rho = self.energy_vectors.conj().T @ rho @ self.energy_vectors
        transformed = energy_rho * self.inverse_quarter_product - self.stationary_image
        return self.modes.conj().T @ transformed.reshape(-1)

    def forward(self, angles: torch.Tensor) -> torch.Tensor:
        """Return a real scalar loss with gradients with respect to the angles."""
        coefficients = self.coefficients(angles)
        squared_moduli = coefficients.real.square() + coefficients.imag.square()
        return torch.sum(self.spectral_weights * squared_moduli)
