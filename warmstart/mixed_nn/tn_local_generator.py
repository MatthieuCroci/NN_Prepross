"""Full-chain density-MPS evolution with finite-support KMS generators.

Filtering and the coherent correction use the clone's exact local builders.
Only the support of the generator is truncated. All gates act on the same
chain state. The full Gibbs state need not be invariant at finite support.
"""

from collections.abc import Sequence

import numpy as np
from scipy.linalg import expm, svd

from gibbs_state_prep.algorithm.preparation import CoherentTermBuilder, IntegrationGrid, JumpOperatorBuilder
from gibbs_state_prep.algorithm.preparation_one_ancilla_tebd import _quimb_gate_from_super
from gibbs_state_prep.algorithm.preparation_quimb import _site_array
from gibbs_state_prep.helpers.hamiltonian_builders import I, X, Y, Z, local_pauli_ops

from .tn_thermal import ising_terms


PAULI_BASIS = np.column_stack([a.flatten(order="F") for a in (I, X, Y, Z)]) / np.sqrt(2)


def _local_jump_data(hx, fields, J, beta, site, q_filter, sigma_jump, S, eta):
    n = len(fields)
    dim = 2**n
    hamiltonian = np.zeros((dim, dim), dtype=complex)
    for term in ising_terms(hx, fields, J):
        left = np.eye(2**term.sites[0])
        right = np.eye(2**(n - 1 - term.sites[-1]))
        hamiltonian += np.kron(np.kron(left, term.as_matrix()), right)
    values, vectors = np.linalg.eigh(hamiltonian)
    config = {
        "hamiltonian": hamiltonian,
        "eigenvalues": values,
        "eigenvectors": vectors,
        "beta": beta,
        # Exact builders use only the eigensystem, not a time quadrature.
        "grid": IntegrationGrid(t_max=1.0, n_t=1024),
        "operator_norm": max(float(np.max(np.abs(values))), np.finfo(float).eps),
    }
    proposals = local_pauli_ops(n, (X / np.sqrt(3), Y / np.sqrt(3), Z / np.sqrt(3)))
    jumps = JumpOperatorBuilder(
        **config, q_filter=q_filter, sigma_jump=sigma_jump, S=S, eta=eta,
    ).build_exact(proposals[3 * site : 3 * site + 3])
    coherent = CoherentTermBuilder(**config).build_exact(jumps)
    return jumps, coherent


def _local_generator(hx, fields, J, beta, site, q_filter, sigma_jump, S, eta):
    jumps, coherent = _local_jump_data(hx, fields, J, beta, site, q_filter, sigma_jump, S, eta)
    eye = np.eye(len(coherent), dtype=complex)
    generator = -1j * (np.kron(eye, coherent) - np.kron(coherent.T, eye))
    for jump in jumps:
        product = jump.conj().T @ jump
        generator += np.kron(jump.conj(), jump)
        generator -= 0.5 * (np.kron(eye, product) + np.kron(product.T, eye))
    return generator


def _write_site(mps, site, array):
    """Install a padded (left, right, physical) array while keeping quimb's topology."""
    inds = []
    if site:
        inds.append(mps.bond(site - 1, site))
    else:
        array = array[0]
    if site < mps.L - 1:
        inds.append(mps.bond(site, site + 1))
    else:
        array = array[:, 0]
    mps[site].modify(data=array, inds=(*inds, mps.site_ind(site)), left_inds=None)


def _change_basis(mps, transform, *, prefer_real=False):
    arrays = [_site_array(mps, site, operator=False) @ transform.T for site in range(mps.L)]
    if prefer_real and all(np.allclose(array.imag, 0, rtol=0, atol=1e-13 * np.max(np.abs(array)))
                           for array in arrays):
        arrays = [array.real.copy() for array in arrays]
    for site, array in enumerate(arrays):
        _write_site(mps, site, array)


def _split(matrix, max_bond, cutoff):
    try:
        left, values, right = svd(matrix, full_matrices=False, check_finite=False)
    except np.linalg.LinAlgError:
        # Divide-and-conquer can fail to converge on nearly rank-deficient blocks.
        left, values, right = svd(matrix, full_matrices=False, lapack_driver="gesvd")
    lost_weight = np.cumsum(values[::-1] ** 2)
    discard = np.searchsorted(lost_weight, cutoff * lost_weight[-1], side="right")
    rank = max(1, min(max_bond, values.size - discard))
    return left[:, :rank], values[:rank], right[:rank]


def _apply_window(mps, start, stop, gate, info, forward, max_bond, cutoff):
    # Mixed canonical form makes the local SVD truncation a full-state
    # Hilbert-Schmidt truncation across each internal bond of this window.
    mps.canonicalize_((start, stop - 1), info=info)
    block = _site_array(mps, start, operator=False).transpose(0, 2, 1)
    for site in range(start + 1, stop):
        array = _site_array(mps, site, operator=False).transpose(0, 2, 1)
        left, physical, bond = block.shape
        right = array.shape[-1]
        block = (block.reshape(left * physical, bond) @ array.reshape(bond, 4 * right))
        block = block.reshape(left, 4 * physical, right)
    left, physical, right = block.shape
    columns = block.transpose(1, 0, 2).reshape(physical, left * right)
    block = gate(columns) if callable(gate) else gate @ columns
    block = block.reshape(physical, left, right).transpose(1, 0, 2)

    if forward:
        for site in range(start, stop - 1):
            left, physical, right = block.shape
            u, s, v = _split(block.reshape(4 * left, physical // 4 * right), max_bond, cutoff)
            rank = s.size
            _write_site(mps, site, u.reshape(left, 4, rank).transpose(0, 2, 1))
            block = (s[:, None] * v).reshape(rank, physical // 4, right)
        _write_site(mps, stop - 1, block.transpose(0, 2, 1))
        info["cur_orthog"] = (stop - 1, stop - 1)
    else:
        for site in range(stop - 1, start, -1):
            left, physical, right = block.shape
            u, s, v = _split(block.reshape(left * (physical // 4), 4 * right), max_bond, cutoff)
            rank = s.size
            _write_site(mps, site, v.reshape(rank, 4, right).transpose(0, 2, 1))
            block = (u * s).reshape(left, physical // 4, rank)
        _write_site(mps, start, block.transpose(0, 2, 1))
        info["cur_orthog"] = (start, start)


class LocalKMS:
    """Second-order symmetric sweep for a localized Gaussian KMS generator.

    Density MPS site basis is vec_F(rho_i), the clone's one-ancilla convention.
    Each center site contributes one generator, computed with that site's XYZ
    proposals and an open-chain window. The window is clipped at the physical
    boundaries. Even widths put the extra site to the right.

    Internally the sweep uses normalized Pauli coordinates. Hermitian product
    inputs have real coefficients, so subsequent SVD truncation preserves
    Hermiticity, although it may still perturb positivity or trace.
    """

    def __init__(
        self, hx: float, hz_sites: Sequence[float], *, J: float = 1.0,
        beta: float = 0.75, width: int = 3, dt: float = 0.2, max_bond: int = 20,
        cutoff: float = 1e-9, q_filter: str = "gaussian", sigma_jump: float | None = None,
        S: float | None = None, eta: float = 0.0,
    ):
        hz = np.asarray(hz_sites, dtype=float)
        if hz.ndim != 1 or hz.size < 2 or not np.isfinite(hz).all():
            raise ValueError("Supply at least two finite longitudinal fields")
        if width not in (3, 4, 5) or max_bond < 1 or cutoff < 0 or dt <= 0 or beta <= 0:
            raise ValueError("Use width 3, 4, or 5, positive max_bond, dt and beta, and cutoff >= 0")
        if not np.isfinite([hx, J, beta, dt, cutoff]).all():
            raise ValueError("Hamiltonian and integration parameters must be finite")
        self.n = hz.size
        self.dt = float(dt)
        self.max_bond = max_bond
        self.cutoff = cutoff
        self.width = width
        sigma_jump = 2.0 / beta if sigma_jump is None else sigma_jump
        if S is None and q_filter == "gaussian":
            S = 1.0  # Unbumped Gaussian ignores S.
        cache = {}
        basis_by_width = {1: PAULI_BASIS}
        for count in range(2, min(width, self.n) + 1):
            basis_by_width[count] = np.kron(basis_by_width[count - 1], PAULI_BASIS)
        windows = []
        for site in range(self.n):
            start = max(0, site - (width - 1) // 2)
            stop = min(self.n, site + width // 2 + 1)
            fields = tuple(hz[start:stop])
            key = (fields, site - start)
            if key not in cache:
                generator = _local_generator(hx, fields, J, beta, site - start, q_filter, sigma_jump, S, eta)
                gate = expm(0.5 * self.dt * generator)
                physical = 4**len(fields)
                gate = _quimb_gate_from_super(gate, len(fields)).reshape(physical, physical)
                basis = basis_by_width[len(fields)]
                gate = basis.conj().T @ gate @ basis
                if np.max(np.abs(gate.imag)) > 1e-12:
                    raise FloatingPointError("KMS gate failed to preserve Hermiticity in Pauli coordinates")
                cache[key] = np.ascontiguousarray(gate.real)
            windows.append((start, stop, cache[key]))
        start, stop, half = windows[-1]
        self._sweep = (
            [(a, b, gate, True) for a, b, gate in windows[:-1]]
            + [(start, stop, half @ half, True)]
            + [(a, b, gate, False) for a, b, gate in reversed(windows[:-1])]
        )

    def step(self, state):
        """Apply one step to a copy of a full-chain, open-boundary density MPS."""
        if state.L != self.n or state.cyclic:
            raise ValueError("State must be an open-chain MPS of matching length")
        state = state.copy()
        _change_basis(state, PAULI_BASIS.conj().T, prefer_real=True)
        info = {"cur_orthog": "calc"}
        for start, stop, gate, forward in self._sweep:
            _apply_window(state, start, stop, gate, info, forward, self.max_bond, self.cutoff)
        _change_basis(state, PAULI_BASIS)
        return state
