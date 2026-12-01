"""Finite-volume Gaussian Chen–Kastoryano–Gilyén dynamics on a free Ising grid.

Uses the simulator submodule's Pauli embeddings and GibbsState reference. Its
finite-jump KMS generator is a different dynamics. Here the exact Gaussian
integral in arXiv:2311.09207, Eqs. (66)–(70), retains all cross-frequency
terms, with sigma_E = sigma_gamma = omega_gamma = 1/beta. The X,Y,Z proposals
are scaled by 1/sqrt(3) per site. This fixes the model-time convention.

For H real and zero longitudinal field, real symmetric operators form a closed
subspace. Global spin flip splits it into two invariant subspaces. We retain
both, including the odd component of the all-up start. KMS detailed balance
then permits an orthogonal eigendecomposition after a Gibbs similarity change.
The generator is never truncated in time, frequency, or decay modes.
"""

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq
from scipy.special import roots_hermitenorm

_SIMULATOR = Path(__file__).resolve().parents[2] / 'gibbs_state_prep'
if str(_SIMULATOR) not in sys.path:
    sys.path.insert(0, str(_SIMULATOR))
from gibbs_state_prep.exact.gibbs_state import GibbsState
from gibbs_state_prep.helpers.hamiltonian_builders import X, Y, Z, local_pauli_ops


def grid_edges(rows, cols):
    """Row-major sites, visiting each right neighbor then each down neighbor."""
    edges = []
    for i in range(rows * cols):
        if i % cols + 1 < cols:
            edges.append((i, i + 1))
        if i // cols + 1 < rows:
            edges.append((i, i + cols))
    return edges


def _frequency_weight(first, second):
    """Analytic CKG integral for dimensionless frequencies beta*(E_out-E_in)."""
    return np.exp(-((first + second + 2.0) ** 2) / 16.0 - (first - second) ** 2 / 8.0) / np.sqrt(2.0)


@dataclass
class _Sector:
    i: np.ndarray
    j: np.ndarray
    packed_scale: np.ndarray
    gibbs_scale: np.ndarray
    rates: np.ndarray
    vectors: np.ndarray


class SquareCKG:
    def __init__(self, rows, cols, bonds, fields, beta):
        if rows < 1 or cols < 1 or rows * cols > 6:
            raise ValueError('This dense small-volume solver supports one to six spins.')
        self.n, self.beta = rows * cols, float(beta)
        self.dim = 2 ** self.n
        edges = grid_edges(rows, cols)
        fields, bonds = np.asarray(fields, dtype=float), np.asarray(bonds, dtype=float)
        if fields.shape != (self.n,) or bonds.shape != (len(edges),) or self.beta <= 0:
            raise ValueError('Expected one field per site, one bond per edge and positive beta.')
        if not (np.all(np.isfinite(fields)) and np.all(np.isfinite(bonds)) and np.isfinite(self.beta)):
            raise ValueError('Hamiltonian coefficients and beta must be finite.')
        paulis = local_pauli_ops(self.n, (X, Y, Z))
        hamiltonian = sum(-g * p.real for g, p in zip(fields, paulis[::3]))
        for (i, j), coupling in zip(edges, bonds):
            hamiltonian -= coupling * np.diag(np.diag(paulis[3*i+2]).real * np.diag(paulis[3*j+2]).real)
        self.hamiltonian = hamiltonian
        self.gibbs = GibbsState(hamiltonian, self.beta).prepare().real

        # Computational-basis complements are paired by X^{otimes n}.
        half = self.dim // 2
        half_id = np.eye(half)
        energies, rotations = [], []
        for sign in (1, -1):
            basis = np.vstack([half_id, sign * half_id[::-1]]) / np.sqrt(2)
            vals, vecs = eigh(basis.T @ hamiltonian @ basis)
            energies.append(vals)
            rotations.append(basis @ vecs)
        self._basis = np.column_stack(rotations)
        self._energy = np.concatenate(energies)
        thermal = np.exp(-self.beta * (self._energy - self._energy.min()))
        self._p = thermal / thermal.sum()
        if np.any(self._p == 0):
            raise FloatingPointError('A Gibbs weight underflowed in the KMS transformation.')
        self._frequencies = self.beta * (self._energy[:, None] - self._energy)
        # Y is imaginary. Dropping its common phase leaves every bilinear gain invariant.
        real_jumps = [p.imag if k % 3 == 1 else p.real for k, p in enumerate(paulis)]
        self._jumps = np.ascontiguousarray(self._basis.T @ np.array(real_jumps) @ self._basis / np.sqrt(3))
        self._drift = self._make_drift()
        ii, jj = np.triu_indices(self.dim)
        parity_even = (ii < half) == (jj < half)
        self._sectors = []
        self.diagnostics = {}
        for name, mask in [('even', parity_even), ('odd', ~parity_even)]:
            block, defects = self._make_sector(ii[mask], jj[mask], name == 'even')
            self._sectors.append(block)
            self.diagnostics.update({f'{name}_{key}': value for key, value in defects.items()})
        eye = np.eye(self.dim)
        self.diagnostics['gibbs_stationarity_fro'] = float(np.linalg.norm(self.derivative(self.gibbs)))
        self.diagnostics['trace_preservation_fro'] = float(np.linalg.norm(self.derivative(eye, adjoint=True)))
        if max(self.diagnostics.values()) > 1e-8:
            raise ArithmeticError(f'Exact CKG validation failed: {self.diagnostics}')

    def _make_drift(self):
        # S=sum integral gamma*A(omega)^dagger*A(omega), required by trace preservation.
        s = np.zeros_like(self.hamiltonian)
        for i in range(self.dim):
            f = self._frequencies[i]
            s += (self._jumps[:, i].T @ self._jumps[:, i]) * _frequency_weight(f[:, None], f)
        # Drift is -S/2 - iB. Eq. (70) gives B_ij = i*tanh(beta*(Ei-Ej)/4)*S_ij/2.
        return (-0.5 + 0.5*np.tanh(self._frequencies / 4)) * s

    def _make_sector(self, i, j, even):
        scale = np.where(i == j, 1.0, np.sqrt(2.0))
        w = self._p[i] ** 0.25 * self._p[j] ** 0.25
        size = len(i)
        generator = np.empty((size, size))
        off_diag = i != j
        for row, (a, b) in enumerate(zip(i, j)):
            gain = (self._jumps[:, a].T @ self._jumps[:, b]) * _frequency_weight(
                self._frequencies[a, :, None], self._frequencies[b])
            # Adding V*rho + rho*V^T to each output (a,b) coefficient.
            gain[:, b] += self._drift[a]
            gain[a, :] += self._drift[b]
            packed = gain[i, j] + off_diag * gain[j, i]
            generator[row] = packed * scale[row] / scale * w / w[row]
        detailed_balance = float(np.max(np.abs(generator - generator.T)))
        if detailed_balance > 1e-8:
            raise ArithmeticError(f'CKG detailed balance failed by {detailed_balance}.')
        eigenvalues, vectors = eigh(0.5 * (generator + generator.T), driver='evd', overwrite_a=True)
        defects = {'detailed_balance_max': detailed_balance,
                   'positive_eigenvalue': float(max(0.0, eigenvalues[-1]))}
        if even:
            defects['stationary_eigenvalue_error'] = float(abs(eigenvalues[-1]))
            eigenvalues[-1] = 0.0
        return _Sector(i, j, scale, w, eigenvalues, vectors), defects

    def _coordinates(self, matrix, adjoint=False):
        matrix = np.asarray(matrix)
        if matrix.shape != (self.dim, self.dim) or np.any(~np.isfinite(matrix)):
            raise ValueError('Expected a finite square matrix matching the Hamiltonian.')
        if np.max(np.abs(matrix.imag)) > 1e-9 or np.max(np.abs(matrix - matrix.T)) > 1e-9:
            raise ValueError('This solver supports only real symmetric operators.')
        energy_matrix = self._basis.T @ matrix.real @ self._basis
        coordinates = []
        for sector in self._sectors:
            packed = energy_matrix[sector.i, sector.j] * sector.packed_scale
            packed = packed * sector.gibbs_scale if adjoint else packed / sector.gibbs_scale
            coordinates.append(sector.vectors.T @ packed)
        return tuple(coordinates)

    def _matrix(self, coords, t, adjoint=False, derivative=False):
        if not np.isfinite(t) or t < 0:
            raise ValueError('Elapsed time must be finite and nonnegative.')
        matrix = np.zeros((self.dim, self.dim))
        for sector, coef in zip(self._sectors, coords):
            factors = sector.rates if derivative else np.exp(t * sector.rates)
            packed = sector.vectors @ (factors * coef) / sector.packed_scale
            packed = packed / sector.gibbs_scale if adjoint else packed * sector.gibbs_scale
            matrix[sector.i, sector.j] = matrix[sector.j, sector.i] = packed
        result = self._basis @ matrix @ self._basis.T
        return (result + result.T) / 2

    def coefficients(self, rho):
        return self._coordinates(rho)

    def state(self, coefficients, t):
        return self._matrix(coefficients, t)

    def propagate(self, rho, t):
        return self.state(self.coefficients(rho), t)

    def adjoint(self, observable, t):
        return self._matrix(self._coordinates(observable, adjoint=True), t, adjoint=True)

    def derivative(self, matrix, adjoint=False):
        return self._matrix(self._coordinates(matrix, adjoint), 0.0, adjoint, derivative=True)

    def distance(self, coefficients, t):
        return float(np.sum(np.abs(np.linalg.eigvalsh(self.state(coefficients, t) - self.gibbs))) / 2)

    def crossing(self, rho, epsilon=0.01):
        """First trace-distance threshold crossing; exact CPTP evolution is contractive."""
        if not 0 < epsilon < 1:
            raise ValueError('Trace-distance tolerance must be in (0, 1).')
        c = self.coefficients(rho)
        def residual(t):
            return self.distance(c, t) - epsilon
        if residual(0) <= 0:
            return 0.0
        right = 1.0
        for _ in range(50):
            if residual(right) <= 0:
                return float(brentq(residual, 0, right, xtol=1e-8))
            right *= 2
        raise ArithmeticError('No crossing in the numerically supported interval.')

    def quadrature_check(self, order=96):
        """Independent continuous-frequency quadrature on a random real full state."""
        rng = np.random.default_rng(4130)
        phi = rng.normal(size=self.dim)
        phi /= np.linalg.norm(phi)
        rho = np.outer(phi, phi)
        physical = self._basis @ rho @ self._basis.T
        nodes, weights = roots_hermitenorm(order)
        gain = np.zeros_like(rho)
        loss = np.zeros_like(rho)
        for node, weight in zip(nodes, weights / np.sqrt(2*np.pi)):
            filtered = self._jumps * np.exp(-((self._frequencies - (node - 1)) ** 2) / 4)
            gain += weight * np.sum(filtered @ rho @ filtered.transpose(0, 2, 1), axis=0)
            loss += weight * np.sum(filtered.transpose(0, 2, 1) @ filtered, axis=0)
        drift = (-0.5 + 0.5*np.tanh(self._frequencies/4)) * loss
        direct = self._basis @ (gain + drift @ rho + rho @ drift.T) @ self._basis.T
        return float(np.linalg.norm(direct - self.derivative(physical)))
