"""Matrix-free Gaussian-KMS patch dynamics, using actual Lanczos projection.

Only Hilbert-space matrices are built; no Liouvillian matrix or complete
Liouvillian spectrum is formed. Per-site proposals are Pauli/sqrt(3), and tau
uses the corresponding per-site clock. A physical observable is evolved as
S^-1 exp(-tau A) S O, where A(X)=-L(SX)/S and S_ij=(p_i p_j)^1/4.

The residual estimate includes inverse KMS weighting and finite-recurrence
defects. It is a floating-point implementation of an analytic a posteriori
bound, not an interval-arithmetic certificate. Spatial patch error is separate
and is NOT bounded by the Krylov error estimate.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from numbers import Integral
import time

import numpy as np
from scipy.linalg import expm

from ..patch_study.backend import (AXES, RATE_NORMALIZATION, _parameters, _real_array,
                                   _specification, default_observable_specs, patch_interval)


DEFAULT_KRYLOV_OPTIONS = {"atol": 1e-9, "rtol": 1e-9, "max_basis": 80,
                          "min_basis": 4, "check_every": 2}


def _hamiltonian(hx, hz, J):
    n, d = len(hz), 2 ** len(hz)
    states = np.arange(d, dtype=np.int64)
    signs = np.asarray([1. - 2. * ((states >> (n - site - 1)) & 1) for site in range(n)])
    diagonal = -np.asarray(hz) @ signs
    if n > 1:
        diagonal -= J * np.sum(signs[:-1] * signs[1:], axis=0)
    hamiltonian = np.diag(diagonal)
    for site in range(n):
        hamiltonian[states, states ^ (1 << (n - site - 1))] -= hx
    return hamiltonian


def _pauli_permutation(spec, n):
    """Return O|k> = phase*signs[k]|permutation[k]> without a dense O."""
    states = np.arange(2 ** n, dtype=np.int64)
    permutation, signs, y_count = states.copy(), np.ones(2 ** n), 0
    for site, axis in spec:
        mask = 1 << (n - site - 1)
        if axis in ("x", "y"):
            permutation ^= mask
        if axis in ("y", "z"):
            signs *= 1. - 2. * ((states & mask) != 0)
        y_count += axis == "y"
    return permutation, signs, 1j ** y_count


def _pauli_energy(spec, n, vectors):
    permutation, signs, phase = _pauli_permutation(spec, n)
    return phase * (vectors.T @ ((signs[:, None] * vectors)[permutation]))


def _thermal_data(hx, hz, beta, J, max_sites, *, minimum_probability=1e-14):
    if len(hz) > max_sites:
        raise ValueError(f"Patch has {len(hz)} sites; maximum is {max_sites}")
    hamiltonian = _hamiltonian(hx, hz, J)
    energies, vectors = np.linalg.eigh(hamiltonian)
    probabilities = np.exp(-beta * (energies - energies[0]))
    probabilities /= probabilities.sum()
    if probabilities.min() < minimum_probability:
        raise ArithmeticError("Gibbs state is too ill-conditioned for double precision")
    return hamiltonian, energies, vectors, probabilities


@dataclass
class MatrixFreeProblem:
    n: int
    hx: float
    hz: np.ndarray
    beta: float
    J: float
    hamiltonian: np.ndarray
    energy_vectors: np.ndarray
    gibbs_eigenvalues: np.ndarray
    jumps: np.ndarray
    coherent: np.ndarray
    scale: np.ndarray
    action_jumps: np.ndarray
    action_coherent: np.ndarray
    action_square: np.ndarray
    diagnostics: dict

    def liouvillian_action(self, matrices):
        """Apply L in the energy basis to shape (...,d,d), with no supermatrix."""
        values = np.asarray(matrices)
        d = 2 ** self.n
        if values.shape[-2:] != (d, d) or not np.isfinite(values).all():
            raise ValueError(f"Input must have finite final dimensions ({d},{d})")
        # Each jump was only rephased by 1 or -i to make its real entries
        # explicit. Such phases leave every Lindblad dissipator invariant.
        result = self.action_coherent @ values - values @ self.action_coherent
        result -= (self.action_square @ values + values @ self.action_square) / 2
        for jump in self.action_jumps:
            result += jump @ values @ jump.T
        return result

    def parent_action(self, matrices):
        """Apply the Hermitian KMS parent A(X)=-L(SX)/S to (...,d,d)."""
        return -self.liouvillian_action(self.scale * np.asarray(matrices)) / self.scale


def _problem_bytes(problem):
    return sum(value.nbytes for value in vars(problem).values() if isinstance(value, np.ndarray))


def _energy_jump_data(hx, hz, beta, J, max_sites, *, minimum_probability=0.):
    """Build the energy-basis Gaussian jumps without a KMS similarity transform."""
    hamiltonian, energies, vectors, probabilities = _thermal_data(
        hx, hz, beta, J, max_sites, minimum_probability=minimum_probability,
    )
    n = len(hz)
    frequency = beta * (energies[:, None] - energies[None, :])
    filtered = np.exp(-(frequency + 1) ** 2 / 8 + 1 / 8)
    jumps = np.asarray([filtered * _pauli_energy(((site, axis),), n, vectors) / np.sqrt(3.)
                        for site in range(n) for axis in AXES])
    square = sum(jump.conj().T @ jump for jump in jumps)
    coherent = .5j * np.tanh(frequency / 4) * square
    # The real Ising family has a real Hamiltonian basis; X/Z jumps are real,
    # Y jumps are purely imaginary. Check exact zeros before exploiting this.
    real_jumps = []
    for jump in jumps:
        if not np.any(jump.imag):
            real_jumps.append(jump.real)
        elif not np.any(jump.real):
            real_jumps.append(jump.imag)
        else:
            raise ArithmeticError("Unexpected complex phase structure in real Ising sampler")
    if np.any(square.imag) or np.any(coherent.real):
        raise ArithmeticError("Unexpected complex damping or coherent action")
    return (hamiltonian, vectors, probabilities, jumps, coherent,
            np.ascontiguousarray(real_jumps), np.ascontiguousarray(square.real))


def build_problem(hx, hz_sites, beta=.75, J=1., max_sites=8):
    """Build only dense d×d Hamiltonian/jumps; max_sites is bounded by eight."""
    started = time.perf_counter()
    hx, hz, beta, J = _parameters(hx, hz_sites, beta, J)
    if isinstance(max_sites, bool) or not isinstance(max_sites, Integral) or not 1 <= max_sites <= 8:
        raise ValueError("max_sites must be an integer from one to eight")
    hamiltonian, vectors, probabilities, jumps, coherent, action_jumps, action_square = _energy_jump_data(
        hx, hz, beta, J, max_sites, minimum_probability=1e-14,
    )
    n, d = len(hz), len(probabilities)
    scale = np.outer(probabilities ** .25, probabilities ** .25)
    problem = MatrixFreeProblem(n, hx, hz, beta, J, hamiltonian, vectors, probabilities,
                              jumps, coherent, scale, action_jumps,
                              np.ascontiguousarray(coherent.imag), action_square, {})
    stationary = np.diag(probabilities)
    stationarity_error = float(np.linalg.norm(problem.liouvillian_action(stationary)))
    coherent_error = float(np.linalg.norm(coherent - coherent.conj().T))
    zero_error = float(np.linalg.norm(problem.parent_action(np.diag(np.sqrt(probabilities)))))
    rng = np.random.default_rng(8721)
    u, v = rng.normal(size=(2, d, d))
    au, av = problem.parent_action(u), problem.parent_action(v)
    hermiticity_error = float(abs(np.vdot(u, av) - np.vdot(au, v)) /
                              max(1., np.linalg.norm(u) * np.linalg.norm(av), np.linalg.norm(au) * np.linalg.norm(v)))
    trace_error = float(abs(np.trace(problem.liouvillian_action(u))) / max(1., np.linalg.norm(u)))
    if max(stationarity_error, coherent_error, zero_error, hermiticity_error, trace_error) > 1e-9:
        raise ArithmeticError("Matrix-free KMS/stationarity/Hermiticity/trace check failed")
    problem.diagnostics = {"sampler": "gaussian_kms_v1", "rate_normalization": RATE_NORMALIZATION,
                           "matrix_free": True, "full_liouvillian_constructed": False,
                           "stationarity_error": stationarity_error, "parent_zero_mode_error": zero_error,
                           "parent_random_bilinear_hermiticity_error": hermiticity_error,
                           "trace_preservation_error": trace_error, "coherent_hermiticity_error": coherent_error,
                           "gibbs_min_eigenvalue": float(probabilities.min()), "J": J,
                           "retained_array_bytes": _problem_bytes(problem),
                           "build_seconds": time.perf_counter() - started}
    return problem


class KrylovConvergenceError(ArithmeticError):
    """A requested physical operator tolerance was not resolved within the cap."""


def _options(options):
    values = dict(DEFAULT_KRYLOV_OPTIONS)
    if options is not None:
        if not isinstance(options, dict) or set(options) - set(values):
            raise ValueError("Unknown Krylov options")
        values.update(options)
    for name in ("atol", "rtol"):
        if not np.isfinite(values[name]) or values[name] < 0:
            raise ValueError("Krylov tolerances must be finite and nonnegative")
    if values["atol"] + values["rtol"] <= 0:
        raise ValueError("At least one Krylov tolerance must be positive")
    for name in ("max_basis", "min_basis", "check_every"):
        if isinstance(values[name], bool) or not isinstance(values[name], Integral) or values[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    return values


def lanczos_evolve(problem, observable_energy, tau, options=None):
    """Evolve one Hermitian observable by reorthogonalized Lanczos projection.

    Returns the energy-basis operator and a JSON-compatible diagnostic record.
    The residual integral is evaluated through a small augmented Metzler
    exponential, avoiding cancellation in a signed spectral sum. The bound
    relies on the positive Hermitian KMS parent of the constructed sampler.
    """
    started = time.perf_counter()
    options = _options(options)
    if not np.isfinite(tau) or tau < 0:
        raise ValueError("tau must be a finite nonnegative scalar")
    observable = np.asarray(observable_energy, dtype=np.complex128)
    d = 2 ** problem.n
    if observable.shape != (d, d) or not np.isfinite(observable).all():
        raise ValueError("Observable shape or values are invalid")
    if np.linalg.norm(observable - observable.conj().T) > 1e-9:
        raise ValueError("Observable must be Hermitian")
    weighted = problem.scale * observable
    phase = 1.
    if not np.any(weighted.imag):
        weighted = weighted.real
    elif not np.any(weighted.real):
        weighted, phase = weighted.imag, 1j
    vector = weighted.reshape(-1)
    initial_norm = float(np.linalg.norm(vector))
    physical_tolerance = float(options["atol"] + options["rtol"] * np.linalg.norm(observable))
    if tau == 0 or initial_norm == 0:
        return observable.copy(), {"iterations": 0, "action_count": 0, "converged": True,
                                   "physical_error_bound_estimate": 0., "successive_difference": 0.,
                                   "physical_tolerance": physical_tolerance, "krylov_seconds": time.perf_counter() - started,
                                   "basis_array_bytes": 0, "recurrence_defect_frobenius": 0.}
    cap = min(int(options["max_basis"]), d * d)
    basis = np.empty((d * d, cap), dtype=vector.dtype)
    basis[:, 0] = vector / initial_norm
    alphas, betas = [], []
    correction_squared = 0.
    previous, last_difference, last_bound = None, None, np.inf
    inverse_scale = 1. / float(np.min(problem.scale))
    checks = []
    for index in range(cap):
        q = basis[:, index]
        action = problem.parent_action(q.reshape(d, d)).reshape(-1)
        work = action.copy()
        if index:
            work -= betas[index - 1] * basis[:, index - 1]
        alpha_complex = np.vdot(q, work)
        if abs(np.imag(alpha_complex)) > 1e-10 * max(1., np.linalg.norm(action)):
            raise ArithmeticError("Lanczos detected a non-Hermitian parent action")
        alpha = float(np.real(alpha_complex))
        work -= alpha * q
        correction = np.zeros_like(work)
        active = basis[:, :index + 1]
        for _ in range(2):
            removed = active @ (active.conj().T @ work)
            work -= removed
            correction += removed
        correction_squared += float(np.vdot(correction, correction).real)
        beta = float(np.linalg.norm(work))
        alphas.append(alpha)
        size = index + 1
        breakdown = beta <= 64 * np.finfo(float).eps * max(1., np.linalg.norm(action))
        check = breakdown or size == cap or (size >= options["min_basis"] and size % options["check_every"] == 0)
        if check:
            projected = np.diag(alphas)
            if size > 1:
                projected += np.diag(betas, 1) + np.diag(betas, -1)
            eigvalues = np.linalg.eigvalsh(projected)
            minimum = float(eigvalues[0])
            if minimum < -1e-9 * max(1., float(np.max(np.abs(eigvalues)))):
                raise ArithmeticError("Lanczos projection contradicts positivity of the KMS parent")
            signs = (-1.) ** np.arange(size)
            metzler = -(signs[:, None] * projected * signs[None, :])
            augmented = np.zeros((size + 1, size + 1))
            augmented[:size, :size] = metzler
            augmented[0, size] = 1.
            small_exp = expm(tau * augmented)
            integral = float(small_exp[size - 1, size])
            if integral < -1e-14:
                raise ArithmeticError("Negative Lanczos residual integral")
            integral = max(0., integral)
            projected_column = signs * small_exp[:size, 0]
            result = phase * (initial_norm * (active @ projected_column)).reshape(d, d) / problem.scale
            recurrence_defect = np.sqrt(correction_squared)
            last_bound = float(initial_norm * inverse_scale * (
                beta * integral + recurrence_defect * tau * np.exp(tau * max(0., -minimum))))
            last_difference = None if previous is None else float(np.linalg.norm(result - previous))
            checks.append({"basis_size": size, "physical_error_bound_estimate": last_bound,
                           "successive_difference": last_difference})
            difference_ok = breakdown or (last_difference is not None and last_difference <= physical_tolerance)
            if last_bound <= physical_tolerance and difference_ok:
                error = float(np.linalg.norm(result - result.conj().T))
                if error > max(1e-8, 4 * physical_tolerance):
                    raise ArithmeticError("Lanczos evolved operator failed Hermiticity check")
                return (result + result.conj().T) / 2, {
                    "iterations": size, "action_count": size, "converged": True,
                    "physical_error_bound_estimate": last_bound,
                    "successive_difference": last_difference, "physical_tolerance": physical_tolerance,
                    "residual_integral": integral, "terminal_beta": beta,
                    "recurrence_defect_frobenius": float(recurrence_defect),
                    "projected_min_eigenvalue": minimum, "exact_breakdown_within_roundoff": bool(breakdown),
                    "operator_hermiticity_error": error, "checks": checks,
                    "basis_array_bytes": basis.nbytes, "krylov_seconds": time.perf_counter() - started,
                }
            previous = result
        if breakdown:
            break
        if size < cap:
            betas.append(beta)
            basis[:, size] = work / beta
    raise KrylovConvergenceError(f"Lanczos cap/breakdown at {size} vectors: physical error estimate "
                                 f"{last_bound:.3g}, successive difference {last_difference}, target {physical_tolerance:.3g}")


def _layout(n, buffer, specs, max_sites):
    raw = default_observable_specs(n) if specs is None else tuple(specs)
    parsed = tuple(_specification(spec, n) for spec in raw)
    if not parsed or len(set(parsed)) != len(parsed):
        raise ValueError("Observable specifications must be nonempty and distinct")
    intervals = tuple(patch_interval(n, [site for site, _ in spec], buffer) for spec in parsed)
    grouped = defaultdict(list)
    for index, interval in enumerate(intervals):
        grouped[interval].append(index)
    if max(end - start + 1 for start, end in grouped) > max_sites:
        raise ValueError(f"Requested patch exceeds maximum of {max_sites} sites")
    return parsed, intervals, grouped


def _observable(spec, start, n):
    permutation, signs, phase = _pauli_permutation(tuple((site - start, axis) for site, axis in spec), n)
    result = np.zeros((2 ** n, 2 ** n), dtype=np.complex128)
    result[permutation, np.arange(2 ** n)] = phase * signs
    return result


def _geometry(n, intervals):
    unique = sorted(set(intervals))
    sizes = [end - start + 1 for start, end in unique]
    return {"patch_sizes": sizes, "max_patch_size": max(sizes), "unique_interval_count": len(unique),
            "max_patch_fraction_of_chain": max(sizes) / n,
            "full_chain_observable_fraction": sum(interval == (0, n - 1) for interval in intervals) / len(intervals)}


class DynamicsEvaluator:
    """Precompute local evolved operators; retain no spectra or problem cache."""
    def __init__(self, hx, hz_sites, beta=.75, buffer=1, tau=4., specs=None, J=1.,
                 problem_factory=None, krylov_options=None):
        started = time.perf_counter()
        self.hx, self.hz_sites, self.beta, self.J = _parameters(hx, hz_sites, beta, J)
        self.n, self.buffer, self.tau = len(self.hz_sites), buffer, float(tau)
        if not np.isfinite(self.tau) or self.tau < 0:
            raise ValueError("tau must be finite and nonnegative")
        self.krylov_options = _options(krylov_options)
        self.specs, self.observable_intervals, grouped = _layout(self.n, buffer, specs, 8)
        self.observable_count = len(self.specs)
        self.observable_names = tuple("".join(f"{a.upper()}[{s}]" for s, a in spec) for spec in self.specs)
        self.intervals = tuple(sorted(grouped))
        self.target = np.empty(self.observable_count)
        self.operator_groups, self.interval_diagnostics, self.krylov_diagnostics = [], [], []
        self.build_seconds = self.standalone_build_seconds = self.precompute_seconds = 0.
        for start, end in self.intervals:
            acquisition = time.perf_counter()
            problem = (build_problem(self.hx, self.hz_sites[start:end + 1], self.beta, self.J)
                       if problem_factory is None else problem_factory(start, end))
            acquired = time.perf_counter() - acquisition
            if (not isinstance(problem, MatrixFreeProblem) or problem.n != end - start + 1
                    or problem.hx != self.hx or problem.beta != self.beta or problem.J != self.J
                    or not np.array_equal(problem.hz, self.hz_sites[start:end + 1])
                    or problem.diagnostics.get("rate_normalization") != RATE_NORMALIZATION):
                raise ValueError("problem_factory returned a mismatched matrix-free problem")
            self.build_seconds += acquired
            self.standalone_build_seconds += problem.diagnostics["build_seconds"]
            preparation = time.perf_counter()
            indices = np.asarray(grouped[start, end], dtype=np.int64)
            operators = []
            for index in indices:
                local_spec = tuple((site - start, axis) for site, axis in self.specs[index])
                energy = _pauli_energy(local_spec, problem.n, problem.energy_vectors)
                self.target[index] = float(np.real(np.diag(energy) @ problem.gibbs_eigenvalues))
                evolved, diagnostic = lanczos_evolve(problem, energy, self.tau, self.krylov_options)
                operators.append(problem.energy_vectors @ evolved @ problem.energy_vectors.T)
                self.krylov_diagnostics.append({"observable_index": int(index), "interval": [start, end], **diagnostic})
            operators = np.asarray(operators)
            operators.flags.writeable = False
            indices.flags.writeable = False
            self.operator_groups.append({"interval": (start, end), "indices": indices, "operators": operators})
            elapsed = time.perf_counter() - preparation
            self.precompute_seconds += elapsed
            self.interval_diagnostics.append({"interval": [start, end], "sites": problem.n,
                "standalone_build_seconds": problem.diagnostics["build_seconds"],
                "incremental_acquisition_seconds": acquired, "precompute_seconds": elapsed,
                "problem_array_bytes": _problem_bytes(problem), "physics": dict(problem.diagnostics)})
            del problem
        self.operator_groups = tuple(self.operator_groups)
        self.target.flags.writeable = self.hz_sites.flags.writeable = False
        self.query_seconds = self.last_query_seconds = 0.
        self.query_calls = self.queried_states = 0
        self.construction_seconds = time.perf_counter() - started

    def expectations_batch(self, theta, phases=None):
        started = time.perf_counter()
        theta = _real_array(theta, "theta")
        if theta.ndim != 2 or theta.shape[1] != self.n or not len(theta):
            raise ValueError(f"theta must have nonempty shape (B,{self.n})")
        phases = np.zeros_like(theta) if phases is None else _real_array(phases, "phases")
        if phases.shape != theta.shape:
            raise ValueError("phases must have the same shape as theta")
        result = np.empty((len(theta), self.observable_count))
        for group in self.operator_groups:
            ket = np.ones((len(theta), 1), dtype=np.complex128)
            for site in range(group["interval"][0], group["interval"][1] + 1):
                local = np.stack([np.cos(theta[:, site] / 2) * np.exp(-.5j * phases[:, site]),
                                  np.sin(theta[:, site] / 2) * np.exp(.5j * phases[:, site])], axis=1)
                ket = (ket[:, :, None] * local[:, None, :]).reshape(len(theta), -1)
            values = np.einsum("bi,mij,bj->bm", ket.conj(), group["operators"], ket, optimize=True)
            if not np.isfinite(values).all() or np.max(np.abs(values.imag)) > 1e-9:
                raise ArithmeticError("Nonfinite or complex expectation")
            result[:, group["indices"]] = values.real
        self.last_query_seconds = time.perf_counter() - started
        self.query_seconds += self.last_query_seconds
        self.query_calls += 1
        self.queried_states += len(theta)
        return result

    def expectations(self, theta, phases=None):
        theta = _real_array(theta, "theta")
        if theta.shape != (self.n,):
            raise ValueError("theta has wrong shape")
        if phases is not None:
            phases = _real_array(phases, "phases")
            if phases.shape != theta.shape:
                raise ValueError("phases has wrong shape")
        return self.expectations_batch(theta[None], None if phases is None else phases[None])[0]

    def diagnostics(self):
        operators = sum(group["operators"].nbytes for group in self.operator_groups)
        return {"n": self.n, "buffer": self.buffer, "tau": self.tau, "beta": self.beta,
            "rate_normalization": RATE_NORMALIZATION, "matrix_free": True,
            "full_liouvillian_constructed": False, "observable_count": self.observable_count,
            **_geometry(self.n, self.observable_intervals),
            "standalone_build_seconds": self.standalone_build_seconds,
            "incremental_build_acquisition_seconds": self.build_seconds,
            "precompute_seconds": self.precompute_seconds,
            "krylov_seconds": sum(row["krylov_seconds"] for row in self.krylov_diagnostics),
            "construction_seconds": self.construction_seconds,
            "query_seconds": self.query_seconds, "last_query_seconds": self.last_query_seconds,
            "query_calls": self.query_calls, "queried_states": self.queried_states,
            "operator_array_bytes": operators, "retained_array_bytes": operators + self.target.nbytes + self.hz_sites.nbytes
                + sum(group["indices"].nbytes for group in self.operator_groups),
            "largest_problem_array_bytes": max(row["problem_array_bytes"] for row in self.interval_diagnostics),
            "max_lanczos_basis_bytes": max(row["basis_array_bytes"] for row in self.krylov_diagnostics),
            "max_krylov_iterations": max(row["iterations"] for row in self.krylov_diagnostics),
            "max_physical_error_bound_estimate": max(row["physical_error_bound_estimate"] for row in self.krylov_diagnostics),
            "all_krylov_converged": all(row["converged"] for row in self.krylov_diagnostics),
            "krylov_options": dict(self.krylov_options), "krylov": self.krylov_diagnostics,
            "intervals": self.interval_diagnostics,
            "memory_note": "Array payloads only; excludes peak temporary workspace and caller-owned cache",
            "bound_note": "Floating-point analytic residual estimate including inverse KMS scaling; not an interval certificate or spatial-patch bound"}


@dataclass
class ThermalTargets:
    target: np.ndarray
    specs: tuple
    observable_intervals: tuple
    metadata: dict

    def diagnostics(self):
        return dict(self.metadata)


def thermal_targets(hx, hz_sites, beta=.75, buffer=3, specs=None, J=1., max_sites=10):
    """Independent static Gibbs references; only thermal patches are constructed."""
    started = time.perf_counter()
    hx, hz, beta, J = _parameters(hx, hz_sites, beta, J)
    if isinstance(max_sites, bool) or not isinstance(max_sites, Integral) or not 1 <= max_sites <= 10:
        raise ValueError("Thermal max_sites must be an integer from one to ten")
    parsed, intervals, grouped = _layout(len(hz), buffer, specs, max_sites)
    target, rows = np.empty(len(parsed)), []
    for start, end in sorted(grouped):
        before = time.perf_counter()
        hamiltonian, energies, vectors, probabilities = _thermal_data(hx, hz[start:end + 1], beta, J, max_sites)
        for index in grouped[start, end]:
            # Tr(O sigma) via eigenvectors; never build a global-chain Gibbs state.
            local_spec = tuple((site - start, axis) for site, axis in parsed[index])
            permutation, signs, phase = _pauli_permutation(local_spec, end - start + 1)
            diagonal = phase * np.einsum("ij,ij->j", vectors, (signs[:, None] * vectors)[permutation])
            value = diagonal @ probabilities
            if abs(value.imag) > 1e-9 or not np.isfinite(value):
                raise ArithmeticError("Invalid thermal expectation")
            target[index] = value.real
        rows.append({"interval": [start, end], "sites": end - start + 1,
                     "build_and_target_seconds": time.perf_counter() - before,
                     "gibbs_min_eigenvalue": float(probabilities.min()),
                     "hamiltonian_array_bytes": hamiltonian.nbytes,
                     "eigenvectors_array_bytes": vectors.nbytes})
    target.flags.writeable = False
    return ThermalTargets(target, parsed, intervals, {
        "n": len(hz), "buffer": buffer, "beta": beta, "thermal_only": True,
        "observable_count": len(parsed), **_geometry(len(hz), intervals),
        "build_seconds": sum(row["build_and_target_seconds"] for row in rows),
        "construction_seconds": time.perf_counter() - started,
        "retained_array_bytes": target.nbytes, "intervals": rows,
        "full_liouvillian_constructed": False,
        "largest_hamiltonian_array_bytes": max(row["hamiltonian_array_bytes"] for row in rows)})
