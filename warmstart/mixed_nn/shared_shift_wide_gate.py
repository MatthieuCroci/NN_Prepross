"""Matrix-free exponential actions for the wide-window adjoint KMS sweep."""

import math

import numpy as np

from .tn_local_generator import PAULI_BASIS, _local_jump_data


def _tensor_basis(columns, width, transform):
    """Apply the product of a single-site basis change to all columns."""
    result = columns.reshape((4,) * width + (-1,))
    for site in range(width):
        moved = np.moveaxis(result, site, -1)
        result = np.moveaxis(moved @ transform.T, -1, site)
    return result


def _real_operator(array):
    if np.max(np.abs(array.imag)) > 1e-13:
        raise FloatingPointError("The Ising KMS operator lost its expected real phase")
    return np.ascontiguousarray(array.real)


def _taylor_degree(radius, tolerance):
    degree = 0
    bound = math.exp(radius) * radius
    while bound > tolerance:
        degree += 1
        bound *= radius / (degree + 1)
    return degree


class AdjointKMSGate:
    """Exponential action without a matrix on Liouville space."""

    def __init__(self, width, jumps, coherent, duration):
        # Real Ising H and real frequency filtering imply that only the
        # Y proposal is imaginary. Its phase cancels in the dissipator.
        self.jumps = tuple(_real_operator(phase * jump)
                           for phase, jump in zip((1, -1j, 1), jumps, strict=True))
        products = sum(jump.T @ jump for jump in self.jumps)
        self.drift = _real_operator(1j * coherent) - 0.5 * products
        self.width = width
        self.dim = 2**width
        self.matrix_order = (2 * width, *range(1, 2 * width, 2), *range(0, 2 * width, 2))
        self.local_order = np.argsort(self.matrix_order)
        bound = 2 * np.linalg.norm(self.drift, ord=2)
        bound += sum(np.linalg.norm(jump, ord=2) ** 2 for jump in self.jumps)
        radius = duration * bound
        self.substeps = max(1, math.ceil(radius))
        self.step = duration / self.substeps
        # The remainder in the induced Hilbert-Schmidt norm is bounded by
        # exp(radius) * radius**(degree + 1) / (degree + 1)! before scaling.
        self.degree = _taylor_degree(radius / self.substeps, 1e-14 / self.substeps)

    def _generator(self, matrices, symmetry):
        # Each column is Hermitian: Re(O) is symmetric and Im(O) skew.
        # Thus A O + O A^T requires only one real matrix multiplication.
        drift_left = self.drift @ matrices
        result = drift_left + symmetry * drift_left.swapaxes(-1, -2)
        for jump in self.jumps:
            result += (jump.T @ matrices) @ jump
        return result

    def __call__(self, columns):
        basis_changed = _tensor_basis(columns, self.width, PAULI_BASIS)
        count = columns.shape[1]
        tensors = basis_changed.reshape((2, 2) * self.width + (count,))
        matrices = tensors.transpose(self.matrix_order)
        matrices = matrices.reshape(count, self.dim, self.dim)
        matrices = np.concatenate((matrices.real, matrices.imag))
        symmetry = np.ones((2 * count, 1, 1))
        symmetry[count:] = -1.
        for _ in range(self.substeps):
            term = matrices
            total = matrices.copy()
            for degree in range(1, self.degree + 1):
                term = (self.step / degree) * self._generator(term, symmetry)
                total += term
            matrices = total
        matrices = matrices[:count] + 1j * matrices[count:]
        tensor = matrices.reshape((count,) + (2,) * (2 * self.width))
        local = tensor.transpose(self.local_order).reshape(4**self.width, count)
        pauli = _tensor_basis(local, self.width, PAULI_BASIS.conj().T)
        if np.max(np.abs(pauli.imag)) > 1e-12 * max(1., np.max(np.abs(pauli.real))):
            raise FloatingPointError("The adjoint KMS gate lost Hermiticity")
        return np.ascontiguousarray(pauli.real.reshape(columns.shape))


def wide_adjoint_sweep(hx, hz_sites, *, beta, J, width, dt):
    """Build the adjoints of the same symmetric window sweep as LocalKMS."""
    n = len(hz_sites)
    cache = {}
    windows = []
    for site in range(n):
        start = max(0, site - (width - 1) // 2)
        stop = min(n, site + width // 2 + 1)
        fields = tuple(hz_sites[start:stop])
        offset = site - start
        duration = dt if site == n - 1 else dt / 2
        key = (fields, offset, duration)
        if key not in cache:
            jumps, coherent = _local_jump_data(
                hx, fields, J, beta, offset, "gaussian", 2 / beta, 1., 0.,
            )
            cache[key] = AdjointKMSGate(stop - start, jumps, coherent, duration)
        windows.append((start, stop, cache[key]))
    return ([(a, b, gate, True) for a, b, gate in windows[:-1]]
            + [(*windows[-1], False)]
            + [(a, b, gate, False) for a, b, gate in reversed(windows[:-1])])
