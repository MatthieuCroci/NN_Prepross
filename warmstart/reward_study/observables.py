"""Exact reusable Heisenberg observables for the four-qubit reference study.

This backend stores full dense operators and uses an already-computed complete
KMS spectrum. It is an exact small-system oracle up to floating-point error,
not an implementation of a scalable MPO, patch, or trajectory approximation.
The generator acts on states in C-order vectorization in the energy basis.
"""

from __future__ import annotations

import time

import numpy as np

from ..physics import PAULI, SpectralProblem, site_operator


class ObservableEvaluator:
    """Precompute exp(t L†)O for single-site and adjacent-pair Pauli operators.

    For n=4, there are M=3*n+9*(n-1)=39 observables. Indices 0:3*n
    contain X,Y,Z for sites 0,1,... in that order. The remaining indices
    contain XX,XY,XZ,YX,YY,YZ,ZX,ZY,ZZ for pairs (0,1),(1,2),(2,3).
    ``observable_names`` uses zero-based site labels, e.g. ``X[0]Z[1]``.

    Public arrays are ``operators[T,M,d,d]``, ``base_operators[M,d,d]``,
    ``derivative_operators[M,d,d]`` (at t=0), ``target[M]`` and
    ``target_blocks[n-1,4,4]``. Expectations are real float64 arrays.
    ``precompute_seconds`` excludes construction of the supplied problem.
    """

    def __init__(self, problem: SpectralProblem, times) -> None:
        started = time.perf_counter()
        if problem.n != 4:
            raise ValueError("This full-state reward oracle is restricted to n=4")
        self.n = problem.n
        self.d = 2 ** self.n
        self.problem = problem
        times = np.asarray(times)
        if (times.ndim != 1 or not len(times) or times.dtype.kind not in "fiu"
                or not np.isfinite(times).all() or np.any(times < 0)):
            raise ValueError("times must be a nonempty finite nonnegative real vector")
        self.times = np.array(times, dtype=np.float64, copy=True)
        self._vectors = self._constant(problem.energy_vectors, (self.d, self.d), "energy_vectors", complex)
        self._probabilities = self._constant(problem.gibbs_eigenvalues, (self.d,), "gibbs_eigenvalues", float)
        self._modes = self._constant(problem.modes, (self.d ** 2, self.d ** 2), "modes", complex)
        self._rates = self._constant(problem.decay_rates, (self.d ** 2,), "decay_rates", float)
        if (np.any(self._probabilities <= 0)
                or not np.isclose(self._probabilities.sum(), 1., rtol=0, atol=1e-10)):
            raise ValueError("Gibbs probabilities must be positive and sum to one")
        if np.any(self._rates < 0):
            raise ValueError("The checked decay rates must be nonnegative")
        self._scale = np.outer(self._probabilities ** 0.25, self._probabilities ** 0.25)
        axes = ("x", "y", "z")
        local = {(axis, site): site_operator(axis, site, self.n)
                 for site in range(self.n) for axis in axes}
        operators, names = [], []
        for site in range(self.n):
            for axis in axes:
                operators.append(local[axis, site])
                names.append(f"{axis.upper()}[{site}]")
        for site in range(self.n - 1):
            for left_axis in axes:
                for right_axis in axes:
                    operators.append(local[left_axis, site] @ local[right_axis, site + 1])
                    names.append(f"{left_axis.upper()}[{site}]{right_axis.upper()}[{site + 1}]")
        self.base_operators = np.asarray(operators, dtype=np.complex128)
        self.observable_names = tuple(names)
        self.observable_count = len(names)
        self.single_indices = np.arange(3 * self.n).reshape(self.n, 3)
        self.pair_indices = np.arange(3 * self.n, self.observable_count).reshape(self.n - 1, 3, 3)
        unitary = self._vectors
        self._energy_observables = unitary.conj().T @ self.base_operators @ unitary
        columns = self._energy_observables.reshape(self.observable_count, -1).T
        scale = self._scale.reshape(-1)
        # L=-S V diag(lambda) V† S^-1, hence
        # exp(t L†)=S^-1 V diag(exp(-lambda*t)) V† S.
        coefficients = self._modes.conj().T @ (scale[:, None] * columns)
        evolved = []
        for elapsed in self.times:
            energy_columns = (self._modes @ (np.exp(-elapsed * self._rates)[:, None] * coefficients)) / scale[:, None]
            energy_operators = energy_columns.T.reshape(self.observable_count, self.d, self.d)
            evolved.append(unitary @ energy_operators @ unitary.conj().T)
        self.operators = np.asarray(evolved, dtype=np.complex128)
        derivative_columns = (self._modes @ (-self._rates[:, None] * coefficients)) / scale[:, None]
        self.derivative_operators = unitary @ derivative_columns.T.reshape(
            self.observable_count, self.d, self.d) @ unitary.conj().T
        self.max_operator_hermiticity_error = max(
            self._hermiticity_error(self.operators), self._hermiticity_error(self.derivative_operators))
        if self.max_operator_hermiticity_error > 1e-8:
            raise ArithmeticError("Heisenberg operators failed the Hermiticity check")
        # Remove checked roundoff skew only, not an unchecked physical error.
        self.operators = (self.operators + self.operators.conj().swapaxes(-1, -2)) / 2
        self.derivative_operators = (self.derivative_operators
                                     + self.derivative_operators.conj().swapaxes(-1, -2)) / 2
        self.target = self._real(np.einsum("mii,i->m", self._energy_observables,
                                           self._probabilities), "Gibbs expectations")
        self._block_basis = np.zeros((self.n - 1, self.observable_count, 4, 4), dtype=complex)
        identity = np.eye(2)
        for site in range(self.n - 1):
            for left_index, left_axis in enumerate(axes):
                self._block_basis[site, self.single_indices[site, left_index]] = np.kron(PAULI[left_axis], identity) / 4
                self._block_basis[site, self.single_indices[site + 1, left_index]] = np.kron(identity, PAULI[left_axis]) / 4
                for right_index, right_axis in enumerate(axes):
                    self._block_basis[site, self.pair_indices[site, left_index, right_index]] = np.kron(
                        PAULI[left_axis], PAULI[right_axis]) / 4
        self.target_blocks = self._blocks(self.target)
        for array in (self.times, self.base_operators, self.operators, self.derivative_operators,
                      self.target, self.target_blocks, self.single_indices, self.pair_indices):
            if not np.isfinite(array).all():
                raise ArithmeticError("Nonfinite precomputed observable data")
            array.flags.writeable = False
        self.precompute_seconds = time.perf_counter() - started

    @staticmethod
    def _constant(value, shape, name, dtype):
        if dtype is float and np.iscomplexobj(value):
            raise ValueError(f"{name} must be real")
        array = np.array(value, dtype=dtype, copy=True)
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f"{name} must have finite entries and shape {shape}")
        return array

    @staticmethod
    def _hermiticity_error(operators):
        return float(np.max(np.linalg.norm(operators - operators.conj().swapaxes(-1, -2), axis=(-2, -1))))

    @staticmethod
    def _real(values, name):
        if not np.isfinite(values).all():
            raise ArithmeticError(f"{name} are nonfinite")
        if np.max(np.abs(np.imag(values))) > 1e-9:
            raise ArithmeticError(f"{name} have a nonnegligible imaginary part")
        return np.asarray(np.real(values), dtype=np.float64)

    def _densities(self, rhos):
        values = np.asarray(rhos, dtype=np.complex128)
        if values.ndim != 3 or values.shape[1:] != (self.d, self.d) or not len(values):
            raise ValueError(f"rhos must have nonempty shape (B, {self.d}, {self.d})")
        if not np.isfinite(values).all():
            raise ValueError("Density matrices must be finite")
        if (np.max(np.abs(values - values.conj().swapaxes(-1, -2))) > 1e-10
                or np.max(np.abs(np.trace(values, axis1=-2, axis2=-1) - 1)) > 1e-10
                or np.min(np.linalg.eigvalsh(values)) < -1e-10):
            raise ValueError("Density matrices must be normalized, Hermitian, and positive")
        return values

    def _density(self, rho):
        values = np.asarray(rho, dtype=np.complex128)
        if values.shape != (self.d, self.d):
            raise ValueError(f"rho must have shape ({self.d}, {self.d})")
        return self._densities(values[None])[0]

    def expectations(self, rho) -> np.ndarray:
        """Return [T,M] expectations by contracting cached Heisenberg operators."""
        rho = self._density(rho)
        return self._real(np.einsum("tmij,ji->tm", self.operators, rho, optimize=True), "Expectations")

    def expectations_batch(self, rhos) -> np.ndarray:
        """Return [B,T,M] expectations for a batch of physical density matrices."""
        rhos = self._densities(rhos)
        return self._real(np.einsum("tmij,bji->btm", self.operators, rhos, optimize=True), "Expectations")

    def derivative_expectations(self, rho) -> np.ndarray:
        """Return the initial d<O_j>/dt, shape [M], for stationarity diagnostics."""
        rho = self._density(rho)
        return self._real(np.einsum("mij,ji->m", self.derivative_operators, rho, optimize=True), "Initial derivatives")

    def derivative_expectations_batch(self, rhos) -> np.ndarray:
        """Return initial d<O_j>/dt, shape [B,M], for a batch of states."""
        rhos = self._densities(rhos)
        return self._real(np.einsum("mij,bji->bm", self.derivative_operators, rhos, optimize=True), "Initial derivatives")

    def _blocks(self, expectations):
        return np.eye(4) / 4 + np.einsum("...m,pmij->...pij", expectations, self._block_basis, optimize=True)

    def block_distances(self, expectations) -> np.ndarray:
        """Return exact adjacent-pair trace distances to Gibbs marginals.

        Inputs have shape [...,T,M], as returned by either expectations method;
        outputs have shape [...,T,n-1]. These are local trace distances and do
        not certify global convergence. Input features must come from physical
        states; this method does not certify arbitrary supplied feature vectors.
        """
        values = np.asarray(expectations)
        if (values.ndim < 2 or values.shape[-2:] != (len(self.times), self.observable_count)
                or values.dtype.kind not in "fiu" or not np.isfinite(values).all()
                or not values.size):
            raise ValueError("expectations must be finite real arrays with final dimensions (T, M)")
        delta = self._blocks(values) - self.target_blocks
        return np.abs(np.linalg.eigvalsh(delta)).sum(axis=-1) / 2

    def direct_expectations(self, rho) -> np.ndarray:
        """Baseline: evolve each candidate state, then measure all observables.

        Uses the same cached KMS spectrum but computes Schrödinger evolution
        per candidate, with its coefficients calculated once for all times.
        This is a cost/identity comparison, not an independent expm reference.
        """
        rho = self._density(rho)
        energy_rho = self._vectors.conj().T @ rho @ self._vectors
        residual = (energy_rho - np.diag(self._probabilities)) / self._scale
        coefficients = self._modes.conj().T @ residual.reshape(-1)
        weighted = np.exp(-self.times[:, None] * self._rates[None, :]) * coefficients[None, :]
        transformed = (self._modes @ weighted.T).T.reshape(len(self.times), self.d, self.d)
        evolved_energy = np.diag(self._probabilities) + self._scale * transformed
        # The energy-basis observables avoid an unnecessary basis change for
        # every evolved state, making this a fair direct-evolution baseline.
        return self._real(np.einsum("mij,tji->tm", self._energy_observables,
                                    evolved_energy, optimize=True), "Direct expectations")
