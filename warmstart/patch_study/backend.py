"""Dense, bounded-size Heisenberg patches for product-state reward evaluation.

The Ising Hamiltonian is -J sum Z_i Z_(i+1) - hx sum X_i - sum hz_i Z_i.
Every site uses the three proposals Pauli/sqrt(3), independent of chain or
patch length. Thus this generator is n times the earlier globally normalized
n-site generator, and its time tau equals the earlier time t/n.

The full-system reference is supported only up to six sites. In patch mode
the global chain can be longer: neither its Hamiltonian nor its density matrix
is constructed. Every patch has open boundaries and its OWN Gibbs target.
These are approximations to global dynamics and targets, without a supplied
error certificate. Exact-target substitution is an external diagnostic only.
"""

from __future__ import annotations

import time
from collections import defaultdict
from numbers import Integral

import numpy as np

from ..physics import PAULI, SpectralProblem, site_operator


AXES = ("x", "y", "z")
MAX_DENSE_SITES = 6
RATE_NORMALIZATION = "per_site_xyz_over_sqrt3"


def _real_array(value, name):
    raw = np.asarray(value)
    if raw.dtype.kind not in "fiu" or not np.isfinite(raw).all():
        raise ValueError(f"{name} must contain finite real numbers")
    return np.asarray(raw, dtype=np.float64)


def _parameters(hx, hz_sites, beta, J):
    scalars = _real_array([hx, beta, J], "hx, beta, J")
    if scalars.shape != (3,) or beta <= 0:
        raise ValueError("hx and J must be finite scalars, and beta must be positive")
    hz = _real_array(hz_sites, "hz_sites")
    if hz.ndim != 1 or not len(hz):
        raise ValueError("hz_sites must be a nonempty finite real vector")
    return float(hx), hz.copy(), float(beta), float(J)


def _array_bytes(problem):
    """Bytes of distinct retained ndarray fields, excluding temporary workspace."""
    return sum(value.nbytes for value in vars(problem).values() if isinstance(value, np.ndarray))


def build_problem(hx, hz_sites, beta=.75, J=1.) -> SpectralProblem:
    """Build a checked 1..6-site Gaussian KMS reference at a fixed rate per site.

    Diagnostics include elapsed construction time and retained array bytes;
    these exclude eigensolver workspace and are not a peak-RSS measurement.
    The returned object is compatible with the existing spectral physics API.
    """
    started = time.perf_counter()
    hx, hz, beta, J = _parameters(hx, hz_sites, beta, J)
    n = len(hz)
    if not 1 <= n <= MAX_DENSE_SITES:
        raise ValueError(f"The dense builder requires 1..{MAX_DENSE_SITES} sites")
    d = 2 ** n
    local = {(axis, site): site_operator(axis, site, n) for site in range(n) for axis in AXES}
    hamiltonian = np.zeros((d, d), dtype=np.complex128)
    for site in range(n):
        hamiltonian -= hx * local["x", site] + hz[site] * local["z", site]
        if site + 1 < n:
            hamiltonian -= J * (local["z", site] @ local["z", site + 1])
    energies, vectors = np.linalg.eigh(hamiltonian)
    probabilities = np.exp(-beta * (energies - energies[0]))
    probabilities /= probabilities.sum()
    if probabilities.min() < 1e-14:
        raise ArithmeticError("Gibbs state is too ill-conditioned for this dense reference")
    frequency = beta * (energies[:, None] - energies[None, :])
    filtered = np.exp(-(frequency + 1) ** 2 / 8 + 1 / 8)
    jumps = np.asarray([filtered * (vectors.conj().T @ local[axis, site] @ vectors) / np.sqrt(3.)
                        for site in range(n) for axis in AXES])
    r = sum(jump.conj().T @ jump for jump in jumps) / 2
    coherent = 1j * np.tanh(frequency / 4) * r
    identity = np.eye(d)
    generator = -1j * (np.kron(coherent, identity) - np.kron(identity, coherent.T))
    for jump in jumps:
        square = jump.conj().T @ jump
        generator += np.kron(jump, jump.conj())
        generator -= (np.kron(square, identity) + np.kron(identity, square.T)) / 2
    scale = np.outer(probabilities ** .25, probabilities ** .25).reshape(-1)
    raw_parent = -generator * scale[None, :] / scale[:, None]
    parent_norm = max(1., float(np.linalg.norm(raw_parent)))
    skew_norm = float(np.linalg.norm(raw_parent - raw_parent.conj().T))
    hermitian_error = skew_norm / parent_norm
    stationarity_error = float(np.linalg.norm(generator @ np.diag(probabilities).reshape(-1)))
    trace_error = float(np.linalg.norm(identity.reshape(-1) @ generator))
    if max(hermitian_error, stationarity_error, trace_error) > 1e-9:
        raise ArithmeticError("KMS, stationarity, or trace preservation check failed")
    # For this real Ising family the parent is exactly real. Exploit this only
    # when the stored imaginary entries are all zero, with no tolerance drop.
    real_parent = not np.any(raw_parent.imag)
    if real_parent:
        raw_parent = raw_parent.real.copy()
    parent = (raw_parent + raw_parent.conj().T) / 2
    rates, modes = np.linalg.eigh(parent)
    tolerance = 1e-10 * max(1., float(np.max(np.abs(rates))))
    zero_count = int(np.count_nonzero(np.abs(rates) <= tolerance))
    if abs(rates[0]) > tolerance or rates[1] <= tolerance or zero_count != 1:
        raise ArithmeticError("A unique resolved zero mode was not found")
    zero_vector = np.diag(np.sqrt(probabilities)).reshape(-1)
    zero_residual = float(np.linalg.norm(parent @ zero_vector))
    alignment_error = float(np.linalg.norm(zero_vector - modes[:, 0] * np.vdot(modes[:, 0], zero_vector)))
    relative_error = float(max(skew_norm / 2, zero_residual, abs(rates[0])) / rates[1])
    if relative_error > 1e-6 or alignment_error > 1e-6:
        raise ArithmeticError("Construction error is too large relative to the gap")
    rates[0] = 0.
    diagnostics = {
        "sampler": "gaussian_kms_v1", "rate_normalization": RATE_NORMALIZATION,
        "J": J, "stationarity_error": stationarity_error, "trace_preservation_error": trace_error,
        "parent_hermiticity_relative_error": hermitian_error,
        "parent_zero_mode_error": zero_residual, "kernel_alignment_error": alignment_error,
        "construction_error_relative_to_gap": relative_error,
        "gibbs_min_eigenvalue": float(probabilities.min()), "gap": float(rates[1]),
        "zero_modes_at_tolerance": zero_count, "spectral_tolerance": tolerance,
        "exactly_real_parent": real_parent,
    }
    problem = SpectralProblem(n, hx, hz, beta, hamiltonian, vectors, probabilities,
                              jumps, coherent, generator, parent, rates, modes, diagnostics)
    diagnostics["retained_array_bytes"] = _array_bytes(problem)
    diagnostics["build_seconds"] = time.perf_counter() - started
    return problem


def patch_interval(n, support, buffer):
    """Inclusive clipped interval containing support and b sites on each side.

    ``buffer=None`` requests the full chain. No matrices are allocated here.
    """
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
        raise ValueError("n must be a positive integer")
    support = tuple(support)
    if (not support or any(isinstance(site, bool) or not isinstance(site, Integral)
                           or not 0 <= site < n for site in support)):
        raise ValueError("support must contain valid integer site indices")
    if buffer is None:
        return (0, int(n) - 1)
    if isinstance(buffer, bool) or not isinstance(buffer, Integral) or buffer < 0:
        raise ValueError("buffer must be a nonnegative integer or None")
    return max(0, min(support) - int(buffer)), min(int(n) - 1, max(support) + int(buffer))


def default_observable_specs(n):
    """Singles X,Y,Z then adjacent pairs XX,XY,...,ZZ, in chain order."""
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
        raise ValueError("n must be a positive integer")
    singles = [((site, axis),) for site in range(n) for axis in AXES]
    pairs = [((site, left), (site + 1, right)) for site in range(n - 1)
             for left in AXES for right in AXES]
    return tuple(singles + pairs)


def _specification(spec, n):
    if (isinstance(spec, (tuple, list)) and len(spec) == 2
            and isinstance(spec[0], Integral) and isinstance(spec[1], str)):
        spec = (spec,)
    if not isinstance(spec, (tuple, list)) or not 1 <= len(spec) <= 2:
        raise ValueError("Each observable must be one or two (site, axis) factors")
    factors = []
    for factor in spec:
        if not isinstance(factor, (tuple, list)) or len(factor) != 2:
            raise ValueError("Observable factors must have form (site, axis)")
        site, axis = factor
        if (isinstance(site, bool) or not isinstance(site, Integral) or not 0 <= site < n
                or not isinstance(axis, str) or axis.lower() not in AXES):
            raise ValueError("Observable factors need a valid integer site and X/Y/Z axis")
        factors.append((int(site), axis.lower()))
    if len({site for site, _ in factors}) != len(factors):
        raise ValueError("Observable factors must act on distinct sites")
    return tuple(sorted(factors))


def _expectation_real(values, name):
    if not np.isfinite(values).all() or np.max(np.abs(np.imag(values))) > 1e-9:
        raise ArithmeticError(f"{name} must be finite with negligible imaginary part")
    return np.asarray(np.real(values), dtype=np.float64)


class PatchObservableEvaluator:
    """Cache exact local Heisenberg operators and contract local product kets.

    ``specs`` contains one- or two-site Pauli products, e.g. ``(2,'y')`` or
    ``((2,'x'),(3,'z'))``. The default contains all single-site and adjacent-pair
    Pauli products. Outputs have shape [B,M], with no singleton time dimension.

    A caller may supply ``problem_factory(start,end)`` for inclusive global
    intervals, to share expensive spectral builds between several buffers and
    the exact reference. This evaluator retains no problem or factory reference.
    An external cache's memory is reported separately from retained operators.

    Different observables can use different patches. Their assembled moments
    and Gibbs targets need not be marginals of one common physical state; they
    are used as scalar features, not as a positive density-matrix reconstruction.
    """

    def __init__(self, hx, hz_sites, beta=.75, buffer=None, tau=4., specs=None, J=1.,
                 problem_factory=None):
        construction_started = time.perf_counter()
        self.hx, self.hz_sites, self.beta, self.J = _parameters(hx, hz_sites, beta, J)
        self.n = len(self.hz_sites)
        tau_array = _real_array(tau, "tau")
        if tau_array.shape != () or tau_array < 0:
            raise ValueError("tau must be a finite nonnegative scalar")
        self.tau = float(tau_array)
        self.buffer = buffer
        raw_specs = default_observable_specs(self.n) if specs is None else tuple(specs)
        if not raw_specs:
            raise ValueError("At least one observable is required")
        self.specs = tuple(_specification(spec, self.n) for spec in raw_specs)
        if len(set(self.specs)) != len(self.specs):
            raise ValueError("Observable specifications must be distinct")
        self.observable_count = len(self.specs)
        self.observable_names = tuple("".join(f"{axis.upper()}[{site}]" for site, axis in spec)
                                      for spec in self.specs)
        self.observable_intervals = tuple(patch_interval(self.n, [site for site, _ in spec], buffer)
                                          for spec in self.specs)
        grouped = defaultdict(list)
        for index, interval in enumerate(self.observable_intervals):
            grouped[interval].append(index)
        self.intervals = tuple(sorted(grouped))
        self.max_patch_size = max(end - start + 1 for start, end in self.intervals)
        if self.max_patch_size > MAX_DENSE_SITES:
            raise ValueError(f"A requested patch has {self.max_patch_size} sites; dense maximum is {MAX_DENSE_SITES}")
        if problem_factory is not None and not callable(problem_factory):
            raise ValueError("problem_factory must be callable")
        self.target = np.empty(self.observable_count, dtype=np.float64)
        groups, interval_diagnostics = [], []
        self.build_seconds = 0.
        self.precompute_seconds = 0.
        self.standalone_build_seconds = 0.
        self.max_operator_hermiticity_error = 0.
        for start, end in self.intervals:
            acquired = time.perf_counter()
            problem = (build_problem(self.hx, self.hz_sites[start:end + 1], self.beta, self.J)
                       if problem_factory is None else problem_factory(start, end))
            acquisition_seconds = time.perf_counter() - acquired
            self._validate_problem(problem, start, end)
            self.build_seconds += acquisition_seconds
            standalone = float(problem.diagnostics["build_seconds"])
            self.standalone_build_seconds += standalone
            precompute_started = time.perf_counter()
            indices = np.asarray(grouped[start, end], dtype=np.int64)
            d = 2 ** problem.n
            operators = []
            for index in indices:
                observable = np.eye(d, dtype=np.complex128)
                for site, axis in self.specs[index]:
                    observable = observable @ site_operator(axis, site - start, problem.n)
                operators.append(observable)
            base = np.asarray(operators)
            unitary = problem.energy_vectors
            energy_observables = unitary.conj().T @ base @ unitary
            self.target[indices] = _expectation_real(
                np.einsum("mii,i->m", energy_observables, problem.gibbs_eigenvalues), "Patch Gibbs targets")
            columns = energy_observables.reshape(len(indices), -1).T
            scale = problem.scale.reshape(-1)
            # L=-S V Lambda V† S^-1, so exp(tau L†)=S^-1 V exp(-tau Lambda) V† S.
            coefficients = problem.modes.conj().T @ (scale[:, None] * columns)
            energy_columns = (problem.modes @ (np.exp(-self.tau * problem.decay_rates)[:, None]
                                               * coefficients)) / scale[:, None]
            evolved = unitary @ energy_columns.T.reshape(len(indices), d, d) @ unitary.conj().T
            hermiticity_error = float(np.max(np.linalg.norm(
                evolved - evolved.conj().swapaxes(-1, -2), axis=(-2, -1))))
            if not np.isfinite(evolved).all() or hermiticity_error > 1e-8:
                raise ArithmeticError("Evolved patch observables failed Hermiticity/finite checks")
            evolved = (evolved + evolved.conj().swapaxes(-1, -2)) / 2
            self.max_operator_hermiticity_error = max(self.max_operator_hermiticity_error, hermiticity_error)
            precompute_seconds = time.perf_counter() - precompute_started
            self.precompute_seconds += precompute_seconds
            evolved.flags.writeable = False
            indices.flags.writeable = False
            groups.append({"interval": (start, end), "indices": indices, "operators": evolved})
            interval_diagnostics.append({
                "interval": [start, end], "sites": problem.n, "observable_count": len(indices),
                "standalone_build_seconds": standalone, "incremental_acquisition_seconds": acquisition_seconds,
                "precompute_seconds": precompute_seconds, "problem_array_bytes": _array_bytes(problem),
                "operator_array_bytes": evolved.nbytes, "physics": dict(problem.diagnostics),
            })
            # Only the caller's optional cache can retain this dense spectrum.
            del problem
        self.operator_groups = tuple(groups)
        self.interval_diagnostics = tuple(interval_diagnostics)
        self.target.flags.writeable = False
        self.hz_sites.flags.writeable = False
        self.query_seconds = 0.
        self.query_calls = 0
        self.queried_states = 0
        self.last_query_seconds = 0.
        self.construction_seconds = time.perf_counter() - construction_started

    def _validate_problem(self, problem, start, end):
        if (not isinstance(problem, SpectralProblem) or problem.n != end - start + 1
                or problem.hx != self.hx or problem.beta != self.beta
                or not np.array_equal(np.asarray(problem.hz), self.hz_sites[start:end + 1])
                or problem.diagnostics.get("rate_normalization") != RATE_NORMALIZATION
                or problem.diagnostics.get("J") != self.J
                or not np.isfinite(problem.diagnostics.get("build_seconds", np.nan))):
            raise ValueError("problem_factory returned a mismatched problem or rate normalization")

    def _angles(self, theta, phases):
        theta = _real_array(theta, "theta")
        if theta.ndim != 2 or theta.shape[1] != self.n or not len(theta):
            raise ValueError(f"theta must have nonempty shape (B, {self.n})")
        phases = np.zeros_like(theta) if phases is None else _real_array(phases, "phases")
        if phases.shape != theta.shape:
            raise ValueError("phases must have the same shape as theta")
        return theta, phases

    def expectations_batch(self, theta, phases=None):
        """Return [B,M] expectations, allocating kets only on each local patch."""
        started = time.perf_counter()
        theta, phases = self._angles(theta, phases)
        result = np.empty((len(theta), self.observable_count), dtype=np.float64)
        for group in self.operator_groups:
            start, end = group["interval"]
            ket = np.ones((len(theta), 1), dtype=np.complex128)
            for site in range(start, end + 1):
                local = np.stack([np.cos(theta[:, site] / 2) * np.exp(-.5j * phases[:, site]),
                                  np.sin(theta[:, site] / 2) * np.exp(.5j * phases[:, site])], axis=1)
                ket = (ket[:, :, None] * local[:, None, :]).reshape(len(theta), -1)
            values = np.einsum("bi,mij,bj->bm", ket.conj(), group["operators"], ket, optimize=True)
            result[:, group["indices"]] = _expectation_real(values, "Patch expectations")
        self.last_query_seconds = time.perf_counter() - started
        self.query_seconds += self.last_query_seconds
        self.query_calls += 1
        self.queried_states += len(theta)
        return result

    def expectations(self, theta, phases=None):
        """Return [M] expectations for one product state with n angles."""
        theta = _real_array(theta, "theta")
        if theta.shape != (self.n,):
            raise ValueError(f"theta must have shape ({self.n},)")
        if phases is not None:
            phases = _real_array(phases, "phases")
            if phases.shape != theta.shape:
                raise ValueError("phases must have the same shape as theta")
        return self.expectations_batch(theta[None], None if phases is None else phases[None])[0]

    def reward_batch(self, theta, phases=None, target=None):
        """Return a COST TO MINIMIZE: mean local-moment squared error.

        An RL reward would be the negative of this cost. The optional target
        substitution is an external diagnostic, not part of the patch oracle.
        """
        reference = self.target if target is None else _real_array(target, "target")
        if reference.shape != (self.observable_count,):
            raise ValueError(f"target must have shape ({self.observable_count},)")
        return np.mean((self.expectations_batch(theta, phases) - reference) ** 2, axis=1)

    def diagnostics(self):
        """Return JSON-compatible resource measurements; array bytes are not RSS."""
        sizes = [end - start + 1 for start, end in self.intervals]
        full_observables = sum(interval == (0, self.n - 1) for interval in self.observable_intervals)
        operator_bytes = sum(group["operators"].nbytes for group in self.operator_groups)
        retained_bytes = operator_bytes + self.target.nbytes + self.hz_sites.nbytes
        retained_bytes += sum(group["indices"].nbytes for group in self.operator_groups)
        return {
            "n": self.n, "buffer": self.buffer, "tau": self.tau, "beta": self.beta,
            "rate_normalization": RATE_NORMALIZATION, "observable_count": self.observable_count,
            "unique_interval_count": len(self.intervals), "patch_sizes": sizes,
            "max_patch_size": self.max_patch_size,
            "max_patch_fraction_of_chain": self.max_patch_size / self.n,
            "full_chain_interval_fraction": sum(size == self.n for size in sizes) / len(sizes),
            "full_chain_observable_fraction": full_observables / self.observable_count,
            "standalone_build_seconds": self.standalone_build_seconds,
            "incremental_build_acquisition_seconds": self.build_seconds,
            "precompute_seconds": self.precompute_seconds,
            "construction_seconds": self.construction_seconds,
            "query_seconds": self.query_seconds, "query_calls": self.query_calls,
            "queried_states": self.queried_states, "last_query_seconds": self.last_query_seconds,
            "operator_array_bytes": operator_bytes, "retained_array_bytes": retained_bytes,
            "required_problem_array_bytes_sum": sum(row["problem_array_bytes"] for row in self.interval_diagnostics),
            "largest_problem_array_bytes": max(row["problem_array_bytes"] for row in self.interval_diagnostics),
            "memory_note": "Array payloads only; temporary workspace and external cache are not retained evaluator arrays",
            "max_operator_hermiticity_error": self.max_operator_hermiticity_error,
            "intervals": list(self.interval_diagnostics),
        }
