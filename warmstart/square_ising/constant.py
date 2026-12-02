"""Fit one pair of corrections shared by every Hamiltonian and every site."""
import numpy as np
from scipy.optimize import least_squares

from .network import _branch


def _coordinates(mf_xz):
    n = len(mf_xz)
    if not n:
        raise ValueError("A preparation needs at least one spin")
    bloch = _branch(mf_xz, n)
    radius = np.linalg.norm(bloch, axis=1, keepdims=True)
    inverse = 1 + radius**2 / 3
    np.divide(np.arctanh(np.minimum(radius, 1 - 1e-12)), radius,
              out=inverse, where=radius > 1e-8)
    return bloch * inverse


def _bloch(v):
    length = np.linalg.norm(v, axis=1, keepdims=True)
    factor = 1 - length**2 / 3
    np.divide(np.tanh(length), length, out=factor, where=length > 1e-8)
    return v * factor


def predict_constant(mf_xz, offset):
    """Apply the fitted two-component offset in the NN's radial Bloch chart."""
    offset = np.asarray(offset, dtype=float)
    if offset.shape != (2,) or not np.isfinite(offset).all():
        raise ValueError("Expected two finite correction components (X, Z)")
    return _bloch(_coordinates(mf_xz) + offset)


def fit_constant(training_cases):
    """Fit the offset to plus-branch teacher vectors with equal weight per case."""
    inputs, targets, weights = [], [], []
    for case in training_cases:
        n = len(case.mf_xz)
        inputs.append(_coordinates(case.mf_xz))
        targets.append(_branch(case.teacher_xz, n))
        weights.append(np.full((n, 1), 1 / np.sqrt(n)))
    if not inputs:
        raise ValueError("Provide at least one training Hamiltonian")
    inputs, targets, weights = map(np.concatenate, (inputs, targets, weights))

    def residual(offset):
        return ((_bloch(inputs + offset) - targets) * weights).ravel()

    result = least_squares(residual, np.zeros(2), ftol=1e-12, xtol=1e-12, gtol=1e-12)
    if not result.success:
        raise ArithmeticError(f"Constant correction fit failed: {result.message}")
    return result.x
