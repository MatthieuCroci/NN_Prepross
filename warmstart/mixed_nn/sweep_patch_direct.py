"""Physical adjoint evolution for patches whose KMS weight is ill-conditioned."""

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import expm

from ..krylov_patch.backend import _energy_jump_data


_QUADRATURE = (leggauss(12), leggauss(24))


class DirectPatch:
    """Open-chain Gaussian KMS patch with no inverse Gibbs weighting."""

    def __init__(self, hx, fields, beta, J, max_sites):
        _, vectors, probabilities, _, coherent, jumps, square = _energy_jump_data(
            hx, fields, beta, J, max_sites,
        )
        self.energy_vectors = vectors
        self.gibbs_eigenvalues = probabilities
        self.jumps = jumps
        self.drift = -coherent.imag - square / 2
        self.dim = len(probabilities)
        identity = np.eye(self.dim)
        equilibrium = np.diag(probabilities)
        rhs = self.drift.T @ equilibrium
        rhs = rhs + rhs.T
        for jump in jumps:
            rhs += jump @ equilibrium @ jump.T
        if max(np.linalg.norm(self.adjoint(identity)), np.linalg.norm(rhs)) > 1e-9:
            raise ArithmeticError("Direct patch failed the unitality or Gibbs stationarity check")

    def adjoint(self, observable):
        """Apply L* to a real symmetric observable in the energy basis."""
        left = self.drift @ observable
        result = left + left.T
        for jump in self.jumps:
            result += (jump.T @ observable) @ jump
        return (result + result.T) * 0.5


def _projected_columns(projected, times):
    return np.column_stack([expm(t * projected)[:, 0] for t in times])


def _residual_estimates(projected, last_time, norm, terminal, recurrence_defect):
    estimates = []
    for nodes, weights in _QUADRATURE:
        columns = _projected_columns(projected, (nodes + 1) * (last_time / 2))
        # The operator norm of a Hermitian defect is at most its Frobenius
        # norm. The exact adjoint semigroup is unital and contracts the
        # operator norm, so no inverse Gibbs weight enters this integral.
        integrand = terminal * np.abs(columns[-1])
        integrand += recurrence_defect * np.linalg.norm(columns, axis=0)
        estimates.append(float(norm * (last_time / 2) * (weights @ integrand)))
    return max(estimates), abs(estimates[1] - estimates[0])


def direct_projection(problem, observable, times, *, tolerance=2e-9, max_basis=100):
    """Reuse unweighted Arnoldi for all requested times.

    Accept the finite-precision residual integral estimate and check its
    quadrature under refinement, as well as testing consecutive projection
    sizes. The estimates cover evolution within the chosen patch.
    """
    d = problem.dim
    initial = np.ascontiguousarray(observable.real).reshape(-1)
    norm = float(np.linalg.norm(initial))
    cap = min(max_basis, len(initial))
    basis = np.empty((len(initial), cap), order="F")
    projection = np.zeros((cap, cap))
    basis[:, 0] = initial / norm
    previous = None
    defect_squared = 0.
    last_residual = last_difference = np.inf
    for column in range(cap):
        size = column + 1
        active = basis[:, :size]
        action = problem.adjoint(basis[:, column].reshape(d, d)).reshape(-1)
        remainder = action.copy()
        for _ in range(2):
            correction = active.T @ remainder
            projection[:size, column] += correction
            remainder -= active @ correction
        terminal = float(np.linalg.norm(remainder))
        defect = action - active @ projection[:size, column] - remainder
        defect_squared += float(defect @ defect)
        breakdown = terminal <= 64 * np.finfo(float).eps * max(1., np.linalg.norm(action))
        if breakdown or size == cap or (size >= 8 and size % 4 == 0):
            projected = projection[:size, :size]
            coefficients = norm * _projected_columns(projected, times)
            if previous is not None:
                padded = np.pad(previous, ((0, size - len(previous)), (0, 0)))
                last_difference = float(np.max(np.linalg.norm(coefficients - padded, axis=0)))
            if breakdown or last_difference <= tolerance:
                last_residual, quadrature_difference = _residual_estimates(
                    projected, times[-1], norm, terminal, np.sqrt(defect_squared),
                )
                if last_residual + quadrature_difference <= tolerance:
                    return active, coefficients, {
                        "iterations": size,
                        "error_estimate": last_residual + quadrature_difference,
                        "projection_change": last_difference if previous is not None else 0.,
                        "quadrature_change": quadrature_difference,
                    }
            previous = coefficients
        if breakdown:
            break
        if size < cap:
            projection[size, column] = terminal
            basis[:, size] = remainder / terminal
    raise ArithmeticError(
        f"Direct adjoint evolution did not converge within {size} vectors "
        f"(residual estimate {last_residual:.3g}, projected change {last_difference:.3g})"
    )
