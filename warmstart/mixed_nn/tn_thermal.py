"""Independent Gibbs moments from the clone's imaginary-time TEBD solver."""

from collections.abc import Sequence

import numpy as np

from gibbs_state_prep.algorithm.preparation_one_ancilla_tebd import PreparationOneAncillaTEBD
from gibbs_state_prep.algorithm.preparation_quimb import _from_arrays, _site_array
from gibbs_state_prep.helpers.tensor_network_tools import (
    PAULI_MATRICES,
    X,
    Z,
    JumpOperator,
    LocalTerm,
    tfim_local_terms,
)


PauliSpec = Sequence[tuple[int, str]]


def ising_terms(hx: float, hz_sites: Sequence[float], J: float = 1.0) -> list[LocalTerm]:
    """Represent H = -J sum ZZ - hx sum X - sum_i hz_i Z_i on an open chain."""
    hz = np.asarray(hz_sites, dtype=float)
    if hz.ndim != 1 or hz.size < 2 or not np.isfinite(hz).all():
        raise ValueError("hz_sites must contain at least two finite fields")
    if not np.isfinite([hx, J]).all():
        raise ValueError("hx and J must be finite")

    terms = tfim_local_terms(len(hz), J=-J, hx=-hx)
    terms.extend(LocalTerm((i,), Z, coefficient=-field, label=f"hzZ_{i}") for i, field in enumerate(hz))
    return terms


def pauli_observables(specs: Sequence[PauliSpec]) -> dict[str, LocalTerm]:
    """Convert ordered supports such as ((2, 'X'), (3, 'Z')) to local operators."""
    observables = {}
    for spec in specs:
        if not spec:
            raise ValueError("a Pauli observable must act on at least one site")
        sites, letters = zip(*spec)
        if len(set(sites)) != len(sites):
            raise ValueError(f"a Pauli observable repeats a site in {spec!r}")
        letters = tuple(letter.upper() for letter in letters)
        matrix = PAULI_MATRICES[letters[0]]
        for letter in letters[1:]:
            matrix = np.kron(matrix, PAULI_MATRICES[letter])
        label = "".join(f"{letter}{site}" for site, letter in zip(sites, letters))
        observables[label] = LocalTerm(sites, matrix, label=label)
    if len(observables) != len(specs):
        raise ValueError("specs must contain distinct observables")
    return observables


def _thermal_state(
    hx: float,
    hz_sites: Sequence[float],
    *,
    beta: float,
    J: float,
    steps: int,
    max_bond: int,
    cutoff: float,
):
    if steps < 1 or not np.isfinite(beta) or beta <= 0.0:
        raise ValueError("steps and beta must be positive")
    terms = ising_terms(hx, hz_sites, J)
    simulator = PreparationOneAncillaTEBD(
        terms,
        beta=beta,
        # The constructor expects a coupling even though the thermal helper does not use it.
        coupling_operators=[JumpOperator((0,), X)],
        n_system_qubits=len(hz_sites),
    )
    state = simulator.imaginary_time_gibbs_mps(
        dt=beta / (2 * steps), max_bond=max_bond, cutoff=cutoff,
    )
    return state, simulator


def thermal_density_mps(
    hx: float,
    hz_sites: Sequence[float],
    *,
    beta: float = 0.75,
    J: float = 1.0,
    steps: int = 24,
    max_bond: int = 48,
    cutoff: float = 1e-11,
):
    """Return a trace-normalized Gibbs density MPS with per-site column-major order.

    Each physical leg has dimension four and stores the ket bit fastest.
    The clone evolves I / 2**n via dρ/dτ = −{H, ρ} to τ = β / 2 with
    second-order TEBD. The reference is independent of the KMS jumps.
    """
    state, _ = _thermal_state(
        hx, hz_sites, beta=beta, J=J, steps=steps, max_bond=max_bond, cutoff=cutoff,
    )
    return state


def real_pauli_density_mps(state, max_bond: int, cutoff: float):
    """Return a trace-normalized vec_F MPS whose Pauli-coordinate tensors are real.

    A Hermitian operator has real Pauli coefficients even if its individual
    MPS tensors are complex. Double the virtual bonds to take the real part
    of the full coefficients, then compress in real arithmetic.
    """
    from .tn_local_generator import PAULI_BASIS

    if state.cyclic or max_bond < 1 or not np.isfinite(cutoff) or cutoff < 0:
        raise ValueError("Expected an open density MPS, positive max_bond, and finite nonnegative cutoff")

    arrays = []
    for site in range(state.L):
        coefficients = _site_array(state, site, operator=False) @ PAULI_BASIS.conj()
        left, right, physical = coefficients.shape
        block = np.empty((2 * left, 2 * right, physical))
        block[:left, :right] = block[left:, right:] = coefficients.real
        block[:left, right:] = coefficients.imag
        block[left:, :right] = -coefficients.imag
        if site == 0:
            block = block[:1]
        if site == state.L - 1:
            block = block[:, :1]
        arrays.append(block)

    real_mps = _from_arrays(arrays, operator=False)
    real_mps.compress(max_bond=max_bond, cutoff=cutoff, cutoff_mode="rsum2")
    arrays = [_site_array(real_mps, site, operator=False) for site in range(state.L)]
    trace = np.ones(1)
    for array in arrays:
        trace = trace @ (np.sqrt(2) * array[..., 0])
    if not np.isfinite(trace[0]) or abs(trace[0]) < 1e-14:
        raise FloatingPointError("Compressed density MPS has invalid trace")

    arrays[0] = arrays[0] / trace[0]
    return _from_arrays([array @ PAULI_BASIS.T for array in arrays], operator=False)


def thermal_reference(
    hx: float,
    hz_sites: Sequence[float],
    specs: Sequence[PauliSpec],
    *,
    beta: float = 0.75,
    J: float = 1.0,
    steps: int = 24,
    max_bond: int = 48,
    cutoff: float = 1e-11,
) -> np.ndarray:
    """Compute local moments in Tr[O exp(-βH)] / Z without constructing H densely."""
    observables = pauli_observables(specs)
    state, simulator = _thermal_state(
        hx, hz_sites, beta=beta, J=J, steps=steps, max_bond=max_bond, cutoff=cutoff,
    )
    moments = np.array(list(simulator.expectation_values(state, observables).values()))
    if not np.isfinite(moments).all() or np.any(np.abs(moments.imag) > 1e-8):
        raise FloatingPointError("imaginary-time TEBD produced invalid Pauli moments")
    return moments.real
