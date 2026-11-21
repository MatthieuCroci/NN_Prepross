"""Checked exact-generator spectral analysis and trace-distance trajectories.

Only the Hilbert-space Hamiltonian and jump matrices are dense. The KMS
parent operator is used through matrix-vector products in its two real
Hermitian sectors. Time evolution reuses the full-chain Lanczos evaluator.
"""

from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.sparse.linalg import LinearOperator, eigsh

from ..krylov_patch.backend import MatrixFreeProblem, build_problem
from .global_threshold_curves import StateProjection, TIMES as PROJECTION_TIMES, distances


@dataclass(frozen=True)
class ModeSector:
    rates: np.ndarray
    residuals: np.ndarray
    vectors: np.ndarray
    groups: tuple[tuple[int, ...], ...]

    def coefficients(self, weighted_residual):
        """Signed coordinates in the chosen orthonormal Hermitian eigenbasis."""
        weighted_residual = np.asarray(weighted_residual)
        if weighted_residual.shape != self.vectors.shape[1:]:
            raise ValueError("Weighted residual does not match the eigenoperator dimensions")
        coefficients = np.einsum("kij,ij->k", self.vectors.conj(), weighted_residual)
        if np.max(np.abs(coefficients.imag)) > 1e-9:
            raise ArithmeticError("A Hermitian initial state must have real spectral coordinates")
        return coefficients.real


def _clone_check(problem):
    clone = Path(__file__).resolve().parents[2] / "gibbs_state_prep"
    if str(clone) not in sys.path:
        sys.path.insert(0, str(clone))
    from gibbs_state_prep.algorithm.preparation import (
        CoherentTermBuilder,
        IntegrationGrid,
        JumpOperatorBuilder,
    )
    from gibbs_state_prep.helpers.hamiltonian_builders import X, Y, Z, local_pauli_ops

    vectors = problem.energy_vectors
    energies = np.einsum("ij,ij->j", vectors, problem.hamiltonian @ vectors)
    dim = len(energies)
    args = dict(
        hamiltonian=np.diag(energies),
        eigenvalues=energies,
        eigenvectors=np.eye(dim),
        beta=problem.beta,
        grid=IntegrationGrid(t_max=1.0, n_t=16),  # Exact builders need no quadrature.
        operator_norm=max(float(np.max(np.abs(energies))), np.finfo(float).eps),
    )
    bare = local_pauli_ops(problem.n, (X, Y, Z))
    energy_proposals = [vectors.T @ operator @ vectors / np.sqrt(3.0) for operator in bare]
    jumps = np.asarray(JumpOperatorBuilder(
        **args, q_filter="gaussian", sigma_jump=2.0/problem.beta, S=1.0,
    ).build_exact(energy_proposals))
    coherent = CoherentTermBuilder(**args).build_exact(jumps)
    errors = {
        "clone_max_jump_entry_error": float(np.max(np.abs(jumps - problem.jumps))),
        "clone_max_coherent_entry_error": float(np.max(np.abs(coherent - problem.coherent))),
    }
    if max(errors.values()) > 1e-10:
        raise ArithmeticError(f"Exact generator differs from the cloned repo: {errors}")
    return errors


def _sectors(problem, parity, count, tolerance):
    d = len(problem.scale)
    ij = np.triu_indices(d, k=1)
    diagonal = np.diag_indices(d)
    off_diagonal = len(ij[0])
    even = parity == 1
    dimension = off_diagonal + (d if even else 0)
    root_two = np.sqrt(2.0)

    # Frobenius-isometric packing. Multiplying the odd unpacked matrix by i
    # makes it Hermitian, but real linearity lets us omit i during matvecs.
    def unpack(packed):
        matrix = np.zeros((d,d))
        matrix[ij] = packed[:off_diagonal] / root_two
        matrix = matrix + parity * matrix.T
        if even:
            matrix[diagonal] = packed[off_diagonal:]
        return matrix

    def apply(packed):
        image = problem.parent_action(unpack(packed))
        off = (image + parity * image.T)[ij] / root_two
        return np.concatenate((off, image[diagonal])) if even else off

    operator = LinearOperator((dimension,dimension), matvec=apply, dtype=float)
    stationary_count = int(even)
    requested = count + stationary_count
    if requested + 1 >= dimension:
        raise ValueError("Too many requested low eigenpairs for this sector")
    rng = np.random.default_rng(1965 + parity)
    # Probe one mode past the cutoff and expand if a cluster straddles it.
    k = requested + 1
    while True:
        values, vectors = eigsh(operator, k=k, which="SA", tol=1e-11,
                                v0=rng.normal(size=dimension), ncv=min(dimension, max(25, 3*k+1)))
        order = np.argsort(values)
        values, vectors = values[order], vectors[:,order]
        end = requested
        while end < len(values) and values[end] - values[end-1] <= tolerance:
            end += 1
        if end < len(values):
            break
        k = min(dimension-1, k+4)
        if k == len(values):
            raise ArithmeticError("Unresolved eigenvalue cluster at sector cutoff")

    unpacked = np.asarray([unpack(v) for v in vectors.T[:end]])
    residuals = np.asarray([np.linalg.norm(problem.parent_action(mode) - rate*mode)
                            for mode, rate in zip(unpacked, values[:end])])
    orthogonality = np.max(np.abs(vectors[:,:end].T @ vectors[:,:end] - np.eye(end)))
    if np.max(residuals) > 1e-8 or orthogonality > 1e-8 or np.min(values) < -1e-8:
        raise ArithmeticError("Low KMS eigenpairs failed residual, orthogonality or positivity checks")
    if even:
        zero_mode = np.diag(np.sqrt(problem.gibbs_eigenvalues))
        if abs(values[0]) > 1e-8 or abs(np.vdot(zero_mode, unpacked[0])) < 1-1e-8:
            raise ArithmeticError("The first even mode must be the stationary Gibbs mode")
    rates = values[stationary_count:end]
    if np.min(rates) <= 1e-12:
        raise ArithmeticError("Unexpected additional stationary modes in the Ising experiment")
    modes = unpacked[stationary_count:]
    if not even:
        modes = 1j*modes
    groups = np.split(np.arange(len(rates)), np.flatnonzero(np.diff(rates) > tolerance) + 1)
    return ModeSector(rates, residuals[stationary_count:end], modes,
                      tuple(tuple(int(index) for index in group) for group in groups))


@dataclass(frozen=True)
class ExactDynamics:
    problem: MatrixFreeProblem
    target: np.ndarray
    diagnostics: dict

    def energy_state(self, rho):
        """Convert a computational-basis density matrix for this Hamiltonian."""
        matrix = np.asarray(rho)
        if (matrix.shape != self.target.shape or not np.isfinite(matrix).all()
                or np.max(np.abs(matrix - matrix.conj().T)) > 1e-10
                or abs(np.trace(matrix) - 1) > 1e-10):
            raise ValueError("Supply a finite, normalized Hermitian computational-basis density matrix")
        vectors = self.problem.energy_vectors
        matrix = vectors.T @ matrix @ vectors
        return (matrix + matrix.conj().T) / 2

    def weighted_residual(self, rho):
        return (self.energy_state(rho) - self.target) / self.problem.scale

    def slow_modes(self, count=4, cluster_tolerance=1e-8):
        if isinstance(count, bool) or not isinstance(count, Integral) or count < 1:
            raise ValueError("count must be a positive integer")
        if not np.isfinite(cluster_tolerance) or cluster_tolerance <= 0:
            raise ValueError("cluster_tolerance must be finite and positive")
        return {name: _sectors(self.problem, sign, count, cluster_tolerance)
                for name, sign in (("even", 1), ("odd", -1))}

    def trajectory(self, rho, times, thresholds=(.01,.001), check_replay=False):
        """Global trace-distance curve with continuous threshold interpolation."""
        times = np.asarray(times, dtype=float)
        if (times.ndim != 1 or times.size < 2 or times[0] != 0
                or not np.all(np.isfinite(times)) or not np.all(np.diff(times) > 0)
                or times[-1] > PROJECTION_TIMES[-1]):
            raise ValueError("Times must increase from zero to at most the checked Krylov horizon (60)")
        thresholds = tuple(float(value) for value in thresholds)
        if any(not (0 < value < 1) for value in thresholds):
            raise ValueError("Trace-distance thresholds must be in (0, 1)")
        initial = self.energy_state(rho)
        if np.linalg.eigvalsh(initial)[0] < -1e-10:
            raise ValueError("Initial density matrix must be positive")
        if np.array_equal(initial, self.target):
            return {"distances": np.zeros(len(times)), "hitting_times": dict.fromkeys(thresholds, 0.),
                    "diagnostics": {"stationary_input": True}}
        projection = StateProjection(self.problem, initial)
        diag = dict(projection.diagnostic)
        diag.update(trace_error=0., hermiticity_error=0., minimum_density_eigenvalue=1.)
        curve = []
        for start in range(0, len(times), 12):
            states = projection.states(times[start:start+12])
            skew = states - states.conj().swapaxes(-1,-2)
            trace = np.trace(states, axis1=-2, axis2=-1)
            smallest = np.linalg.eigvalsh(states).min()
            diag["trace_error"] = max(diag["trace_error"], float(np.max(np.abs(trace-1))))
            diag["hermiticity_error"] = max(diag["hermiticity_error"], float(np.max(np.abs(skew))))
            diag["minimum_density_eigenvalue"] = min(diag["minimum_density_eigenvalue"], float(smallest))
            curve.extend(distances(states, self.target))
        curve = np.asarray(curve)
        diag["maximum_distance_increase"] = max(0., float(np.max(np.diff(curve))))
        if max(diag["trace_error"], diag["hermiticity_error"],
               -diag["minimum_density_eigenvalue"], diag["maximum_distance_increase"]) > 1e-7:
            raise ArithmeticError(f"Full-state trajectory failed physical checks: {diag}")

        def distance_at(t):
            return float(distances(projection.states([t]), self.target)[0])

        crossings = {}
        for threshold in thresholds:
            below = np.flatnonzero(curve <= threshold)
            if not below.size:
                crossings[threshold] = None
            elif below[0] == 0:
                crossings[threshold] = 0.
            else:
                upper = below[0]
                crossings[threshold] = float(brentq(lambda t: distance_at(t) - threshold,
                                                     times[upper-1], times[upper], xtol=1e-10))

        if check_replay:
            endpoint = min(float(times[-1]), 4.)
            audit_times = sorted({endpoint/4, endpoint/2, endpoint,
                                  *(t for t in crossings.values() if t is not None and 0 < t <= endpoint)})
            diag.update(self._replay(initial, projection, audit_times))
        return {"distances": curve, "hitting_times": crossings, "diagnostics": diag}

    def _replay(self, initial, projection, times):
        # DOP853 replays the physical GKLS equation with exact complex jump
        # phases, independently of the KMS similarity or Lanczos recurrence.
        jumps, coherent = self.problem.jumps, self.problem.coherent
        adjoints = jumps.conj().swapaxes(-1,-2)
        rate = np.sum(adjoints @ jumps, axis=0)

        def derivative(_, flat):
            rho = flat.reshape(initial.shape)
            out = -1j*(coherent @ rho - rho @ coherent)
            out += np.sum(jumps @ rho @ adjoints, axis=0) - (rate @ rho + rho @ rate)/2
            return ((out + out.conj().T)/2).reshape(-1)

        solved = solve_ivp(derivative, (0, times[-1]), initial.astype(complex).reshape(-1),
                           t_eval=times, method="DOP853", rtol=2e-12, atol=2e-14)
        if not solved.success:
            raise ArithmeticError(f"Independent GKLS replay failed: {solved.message}")
        replay = solved.y.T.reshape(-1,*initial.shape)
        error = float(np.max(np.abs(replay - projection.states(times))))
        if error > 1e-8:
            raise ArithmeticError(f"Independent GKLS replay error {error:g}")
        return dict(replay_max_entry_error=error, replay_times=list(times), replay_rhs_calls=solved.nfev)


def build_exact_dynamics(hx, hz_sites, beta=.75, J=1.):
    """Construct an exact Ising Gaussian KMS generator, checked against the clone."""
    if not np.isfinite(beta) or beta <= 0:
        raise ValueError("The Gaussian KMS filter requires positive finite beta")
    problem = build_problem(hx, hz_sites, beta=beta, J=J)
    return ExactDynamics(problem, np.diag(problem.gibbs_eigenvalues),
                         {**problem.diagnostics, **_clone_check(problem)})
