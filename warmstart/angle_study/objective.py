"""Analytic product-Ry gradients for a cached local-observable cost.

For a real product ket psi(theta), a cached Hermitian observable B obeys
f=psi.T Re(B) psi and d_k f=2 (d_k psi).T Re(B) psi. Using Re(B) is EXACT
for this restrictive real-Ry ansatz, including observables with imaginary
entries. It is not valid for arbitrary phase-bearing product states.

All angles are unrestricted radians. Neither wrapping nor optimizer scaling
is applied here. If an optimizer rescales the objective, it must multiply BOTH
the returned cost and gradient by that constant; reported physical costs stay
unscaled. Thermal targets are copied once and held fixed while differentiating.
"""

from __future__ import annotations

from numbers import Integral
import time

import numpy as np


def _real(value, name):
    values = np.asarray(value)
    if values.dtype.kind not in "fiu" or not np.isfinite(values).all():
        raise ValueError(f"{name} must contain finite real numbers")
    return np.asarray(values, dtype=np.float64)


def _local_product(local, derivatives):
    """Build one patch ket and optionally all its angle derivatives."""
    prefix = [np.ones(1, dtype=np.float64)]
    for amplitudes in local:
        prefix.append((prefix[-1][:, None] * amplitudes[None, :]).reshape(-1))
    if not derivatives:
        return prefix[-1], None
    count = len(local)
    suffix = [None] * (count + 1)
    suffix[count] = np.ones(1, dtype=np.float64)
    for site in range(count - 1, -1, -1):
        suffix[site] = (local[site, :, None] * suffix[site + 1][None, :]).reshape(-1)
    changes = np.empty((count, len(prefix[-1])), dtype=np.float64)
    for site in range(count):
        derivative = .5 * np.array([-local[site, 1], local[site, 0]])
        changes[site] = (prefix[site][:, None, None] * derivative[None, :, None]
                         * suffix[site + 1][None, None, :]).reshape(-1)
    return prefix[-1], changes


class ProductAngleObjective:
    """Mean squared feature error and exact independent-Ry angle derivatives.

    ``dynamics`` supplies ``n``, ``observable_count``, and ``operator_groups``
    from the frozen DynamicsEvaluator. Each group contains an inclusive
    interval, global observable indices, and cached Hermitian operators. Only
    their real parts are copied into this object; no simulator is called.

    ``target`` has shape (M,) and may come from a different thermal buffer.
    ``features_and_jacobian(theta)`` returns shapes (M,) and (M,n).
    ``value_and_grad(theta)`` returns the unscaled scalar cost and shape (n,).
    This object is stateful only through diagnostics counters, and is not meant
    to share those counters between concurrent threads.
    """

    def __init__(self, dynamics, target):
        started = time.perf_counter()
        n, count = getattr(dynamics, "n", None), getattr(dynamics, "observable_count", None)
        if (isinstance(n, bool) or not isinstance(n, Integral) or n < 1
                or isinstance(count, bool) or not isinstance(count, Integral) or count < 1):
            raise ValueError("dynamics must supply positive integer n and observable_count")
        self.n, self.observable_count = int(n), int(count)
        target = _real(target, "target")
        if target.shape != (self.observable_count,):
            raise ValueError(f"target must have shape ({self.observable_count},)")
        self.target = np.array(target, dtype=np.float64, copy=True)
        self.target.flags.writeable = False
        raw_groups = getattr(dynamics, "operator_groups", None)
        if not isinstance(raw_groups, (tuple, list)) or not raw_groups:
            raise ValueError("dynamics must supply nonempty operator_groups")
        groups, all_indices = [], []
        for raw in raw_groups:
            if not isinstance(raw, dict):
                raise ValueError("Each operator group must be a dictionary")
            interval = raw.get("interval")
            if (not isinstance(interval, (tuple, list)) or len(interval) != 2
                    or any(isinstance(site, bool) or not isinstance(site, Integral) for site in interval)
                    or not 0 <= interval[0] <= interval[1] < self.n):
                raise ValueError("Operator intervals must be valid inclusive integer site bounds")
            start, end = map(int, interval)
            indices = np.asarray(raw.get("indices"))
            if (indices.ndim != 1 or not len(indices) or indices.dtype.kind not in "iu"
                    or (indices < 0).any() or (indices >= self.observable_count).any()):
                raise ValueError("Each operator group needs valid integer observable indices")
            operators = np.asarray(raw.get("operators"))
            d = 2 ** (end - start + 1)
            if (operators.shape != (len(indices), d, d) or operators.dtype.kind not in "fciu"
                    or not np.isfinite(operators).all()):
                raise ValueError("Cached operator dimensions or values are invalid")
            if np.max(np.abs(operators - operators.conj().swapaxes(-1, -2))) > 1e-9:
                raise ValueError("Cached operators must be Hermitian")
            # For real psi both the imaginary skew part and its derivative
            # vanish identically. This conversion is not a physical truncation.
            real_operators = np.array(operators.real, dtype=np.float64, order="C", copy=True)
            # Remove only checked roundoff antisymmetry, so 2*dpsi.T B psi
            # differentiates exactly the real quadratic form stored here.
            real_operators = (real_operators + real_operators.swapaxes(-1, -2)) / 2
            real_operators = np.ascontiguousarray(real_operators)
            indices = np.array(indices, dtype=np.int64, copy=True)
            real_operators.flags.writeable = indices.flags.writeable = False
            groups.append({"interval": (start, end), "indices": indices, "operators": real_operators})
            all_indices.extend(indices.tolist())
        if sorted(all_indices) != list(range(self.observable_count)):
            raise ValueError("Operator indices must cover every observable exactly once")
        self.operator_groups = tuple(groups)
        self.observable_names = tuple(getattr(dynamics, "observable_names", ()))
        self.specs = tuple(getattr(dynamics, "specs", ()))
        self.feature_evaluations = 0
        self.jacobian_evaluations = 0
        self.value_calls = 0
        self.value_and_grad_calls = 0
        self.evaluation_seconds = 0.
        self.feature_only_seconds = 0.
        self.feature_jacobian_seconds = 0.
        self.last_evaluation_seconds = 0.
        self.construction_seconds = time.perf_counter() - started

    def _angles(self, theta):
        theta = _real(theta, "theta")
        if theta.shape != (self.n,):
            raise ValueError(f"theta must have shape ({self.n},)")
        return theta

    def _evaluate(self, theta, with_jacobian):
        started = time.perf_counter()
        theta = self._angles(theta)
        local = np.column_stack((np.cos(theta / 2), np.sin(theta / 2)))
        features = np.empty(self.observable_count, dtype=np.float64)
        jacobian = np.zeros((self.observable_count, self.n), dtype=np.float64) if with_jacobian else None
        for group in self.operator_groups:
            start, end = group["interval"]
            ket, derivatives = _local_product(local[start:end + 1], with_jacobian)
            operators, indices = group["operators"], group["indices"]
            # Reuse each B*psi for both the expectation and all local derivatives.
            applied = (operators.reshape(-1, len(ket)) @ ket).reshape(len(indices), len(ket))
            features[indices] = applied @ ket
            if with_jacobian:
                jacobian[np.ix_(indices, np.arange(start, end + 1))] = 2 * (applied @ derivatives.T)
        if not np.isfinite(features).all() or (with_jacobian and not np.isfinite(jacobian).all()):
            raise ArithmeticError("Nonfinite observable feature or analytic Jacobian")
        self.feature_evaluations += 1
        self.jacobian_evaluations += int(with_jacobian)
        self.last_evaluation_seconds = time.perf_counter() - started
        self.evaluation_seconds += self.last_evaluation_seconds
        if with_jacobian:
            self.feature_jacobian_seconds += self.last_evaluation_seconds
        else:
            self.feature_only_seconds += self.last_evaluation_seconds
        return features, jacobian

    def features(self, theta):
        """Return shape (M,) features without calculating their derivatives."""
        return self._evaluate(theta, False)[0]

    def features_and_jacobian(self, theta):
        """Return features (M,) and their analytic Jacobian (M,n)."""
        return self._evaluate(theta, True)

    def value(self, theta):
        """Return the unscaled physical cost, without gradient computation."""
        features = self.features(theta)
        residual = features - self.target
        value = float(np.dot(residual, residual) / self.observable_count)
        if not np.isfinite(value):
            raise ArithmeticError("Nonfinite mean squared feature error")
        self.value_calls += 1
        return value

    def value_and_grad(self, theta):
        """Return unscaled mean squared feature error and its exact gradient."""
        features, jacobian = self.features_and_jacobian(theta)
        residual = features - self.target
        value = float(np.dot(residual, residual) / self.observable_count)
        gradient = (2. / self.observable_count) * (residual @ jacobian)
        if not np.isfinite(value) or not np.isfinite(gradient).all():
            raise ArithmeticError("Nonfinite objective value or gradient")
        self.value_and_grad_calls += 1
        return value, gradient

    def diagnostics(self):
        """Return counters and owned array bytes, excluding the original cache."""
        operators = sum(group["operators"].nbytes for group in self.operator_groups)
        return {
            "n": self.n, "observable_count": self.observable_count, "ansatz": "independent_real_Ry_product",
            "cost": "unscaled_mean_squared_observable_residual", "target_held_constant": True,
            "angles_wrapped": False, "optimizer_scale_applied": False,
            "real_operator_conversion": "exact_for_real_Ry_kets_and_their_derivatives",
            "feature_evaluations": self.feature_evaluations, "jacobian_evaluations": self.jacobian_evaluations,
            "feature_only_evaluations": self.feature_evaluations - self.jacobian_evaluations,
            "query_calls": self.feature_evaluations,
            "value_calls": self.value_calls, "value_and_grad_calls": self.value_and_grad_calls,
            "evaluation_seconds": self.evaluation_seconds, "last_evaluation_seconds": self.last_evaluation_seconds,
            "feature_only_seconds": self.feature_only_seconds, "feature_jacobian_seconds": self.feature_jacobian_seconds,
            "construction_seconds": self.construction_seconds,
            "real_operator_array_bytes": operators,
            "retained_array_bytes": operators + self.target.nbytes
                + sum(group["indices"].nbytes for group in self.operator_groups),
            "maximum_patch_sites": max(group["interval"][1] - group["interval"][0] + 1 for group in self.operator_groups),
            "largest_local_ket_dimension": max(group["operators"].shape[-1] for group in self.operator_groups),
            "full_chain_ket_required": any(group["interval"] == (0, self.n - 1) for group in self.operator_groups),
            "full_chain_ket_allocated": self.feature_evaluations > 0
                and any(group["interval"] == (0, self.n - 1) for group in self.operator_groups),
            "memory_note": "Owned real cache and index/target arrays only; excludes temporary Jacobian/ket arrays and caller's original complex cache",
            "timing_note": "Evaluation time includes local contractions and requested Jacobians, not physical precomputation or optimizer overhead",
        }
