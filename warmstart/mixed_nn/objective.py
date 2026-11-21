"""Stream exact cached real-Ry costs into first-order Torch autograd.

Operator arrays are readonly views owned by CaseStore. This module never
copies their payload into Torch or retains them for backward. For each forward
query it computes analytic NumPy angle derivatives and saves only [B,n]
derivatives. The resulting first derivative is exact for the cached objective;
higher-order derivatives through this bridge are deliberately unsupported.
"""
from __future__ import annotations

from numbers import Integral
import time

import numpy as np
import torch
from torch import nn
from torch.autograd.function import once_differentiable

from ..angle_study.objective import _local_product


class AnalyticPatchCase:
    """Lightweight views of one already-validated cached observable objective.

    Required fields: n, geometry, operators, target, field_reward. Geometry
    groups contain inclusive interval bounds and global observable indices.
    Operators must be readonly, C-contiguous float64 real symmetric arrays.
    The immutable dataset writer/loader validates finiteness and symmetry once;
    ``validate_operators=True`` repeats those scans for independent fixtures.
    Neither construction nor evaluation copies the operator payload.

    Real operators are exact for the real product-Ry ansatz. This is not a
    backend for phase-bearing product states or variable thermal targets.
    """

    def __init__(self, case, validate_operators=False):
        if not isinstance(case, dict):
            raise ValueError("case must be a metadata dictionary with readonly cached arrays")
        n = case.get("n")
        if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
            raise ValueError("case n must be a positive integer")
        self.n = int(n)
        self.identifier = str(case.get("id", ""))
        raw_target = np.asarray(case.get("target"))
        if (raw_target.dtype.kind not in "fiu" or raw_target.ndim != 1 or not len(raw_target)
                or not np.isfinite(raw_target).all()):
            raise ValueError("target must be a finite real nonempty vector")
        self.target = np.array(raw_target, dtype=np.float64, copy=True)
        self.target.flags.writeable = False
        self.observable_count = len(self.target)
        self.field_reward = float(case.get("field_reward", float("nan")))
        if not np.isfinite(self.field_reward) or self.field_reward < 0:
            raise ValueError("field_reward must be finite and nonnegative")
        geometry, operators = case.get("geometry"), case.get("operators")
        if (not isinstance(geometry, (tuple, list)) or not geometry
                or not isinstance(operators, (tuple, list)) or len(operators) != len(geometry)):
            raise ValueError("geometry and operators must be aligned nonempty sequences")
        groups, seen = [], []
        for entry, raw in zip(geometry, operators):
            interval = entry.get("interval")
            if (not isinstance(interval, (tuple, list)) or len(interval) != 2
                    or any(isinstance(x, bool) or not isinstance(x, Integral) for x in interval)
                    or not 0 <= interval[0] <= interval[1] < self.n):
                raise ValueError("Invalid inclusive cached-operator interval")
            start, end = map(int, interval)
            indices = np.asarray(entry.get("indices"))
            if (indices.ndim != 1 or not len(indices) or indices.dtype.kind not in "iu"
                    or indices.min() < 0 or indices.max() >= self.observable_count):
                raise ValueError("Invalid cached-operator observable indices")
            values = np.asarray(raw)
            d = 2 ** (end - start + 1)
            if (values.dtype != np.float64 or values.shape != (len(indices), d, d)
                    or not values.flags.c_contiguous or values.flags.writeable):
                raise ValueError("Operators must be readonly C-contiguous float64 arrays with declared shapes")
            if validate_operators and (not np.isfinite(values).all()
                                       or not np.allclose(values, values.swapaxes(-1, -2), rtol=1e-12, atol=1e-12)):
                raise ValueError("Cached real operators must be finite and symmetric")
            indices = np.array(indices, dtype=np.int64, copy=True)
            indices.flags.writeable = False
            groups.append({"interval": (start, end), "indices": indices, "operators": values})
            seen.extend(indices.tolist())
        if sorted(seen) != list(range(self.observable_count)):
            raise ValueError("Cached groups must cover each target observable exactly once")
        self.operator_groups = tuple(groups)

    def _evaluate(self, theta, with_jacobian):
        raw = np.asarray(theta)
        if raw.dtype.kind not in "fiu" or raw.shape != (self.n,) or not np.isfinite(raw).all():
            raise ValueError(f"theta must be a finite real vector of length {self.n}")
        theta = np.asarray(raw, dtype=np.float64)
        local = np.column_stack((np.cos(theta / 2), np.sin(theta / 2)))
        features = np.empty(self.observable_count, dtype=np.float64)
        jacobian = np.zeros((self.observable_count, self.n), dtype=np.float64) if with_jacobian else None
        for group in self.operator_groups:
            start, end = group["interval"]
            ket, derivatives = _local_product(local[start:end + 1], with_jacobian)
            indices, operators = group["indices"], group["operators"]
            applied = (operators.reshape(-1, len(ket)) @ ket).reshape(len(indices), len(ket))
            features[indices] = applied @ ket
            if with_jacobian:
                jacobian[np.ix_(indices, np.arange(start, end + 1))] = 2 * (applied @ derivatives.T)
        if not np.isfinite(features).all() or (with_jacobian and not np.isfinite(jacobian).all()):
            raise ArithmeticError("Nonfinite streamed cached features or derivatives")
        return features, jacobian

    def features(self, theta):
        return self._evaluate(theta, False)[0]

    def features_and_jacobian(self, theta):
        return self._evaluate(theta, True)

    def value(self, theta):
        residual = self.features(theta) - self.target
        result = float(residual @ residual / self.observable_count)
        if not np.isfinite(result):
            raise ArithmeticError("Nonfinite cached cost")
        return result

    def value_and_grad(self, theta):
        features, jacobian = self.features_and_jacobian(theta)
        residual = features - self.target
        value = float(residual @ residual / self.observable_count)
        gradient = (2 / self.observable_count) * (residual @ jacobian)
        if not np.isfinite(value) or not np.isfinite(gradient).all():
            raise ArithmeticError("Nonfinite cached cost or analytic angle gradient")
        return value, gradient

    def diagnostics(self):
        return {"n": self.n, "observables": self.observable_count,
                "operator_payload_bytes": sum(group["operators"].nbytes for group in self.operator_groups),
                "owned_operator_bytes": 0, "real_Ry_only": True, "target_held_constant": True,
                "operator_validation": "dataset_generation_or_first_load; optional_constructor_rescan"}


class _AnalyticBridge(torch.autograd.Function):
    @staticmethod
    def forward(ctx, theta, reward, identifiers, normalize):
        values, gradients = reward._evaluate(theta, identifiers, normalize, with_gradient=True)
        ctx.save_for_backward(torch.from_numpy(gradients))
        return torch.from_numpy(values)

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        (gradients,) = ctx.saved_tensors
        return upstream[:, None] * gradients, None, None, None


class StreamedPatchReward(nn.Module):
    """Return per-case Q/max(Qfield,floor), differentiating only angles.

    ``case_store.get_case(id)`` must provide an immutable validated case.
    All persistent operator caching belongs to that store. A forward batch
    contains one chain length; repeated or out-of-order IDs are supported.
    The CPU float64 bridge supports ordinary first-order optimizers, not Hessian
    or differentiable-optimizer calculations.
    """

    def __init__(self, case_store, floor=1e-12):
        super().__init__()
        if not callable(getattr(case_store, "get_case", None)):
            raise ValueError("case_store must provide get_case(id)")
        if not np.isfinite(floor) or floor <= 0:
            raise ValueError("floor must be finite and positive")
        self.case_store, self.floor = case_store, float(floor)
        self.value_gradient_examples = self.value_only_examples = self.calls = 0
        self.store_access_seconds = self.adapter_seconds = self.contraction_seconds = 0.
        self.maximum_saved_gradient_bytes = 0

    def _inputs(self, theta, identifiers):
        if (not isinstance(theta, torch.Tensor) or theta.device.type != "cpu" or theta.dtype != torch.float64
                or theta.ndim != 2 or not len(theta) or theta.shape[1] < 1 or not torch.isfinite(theta).all()):
            raise ValueError("theta must be a finite nonempty CPU float64 tensor [B,n]")
        if isinstance(identifiers, (str, bytes)):
            raise ValueError("identifiers must be a sequence aligned with the batch")
        identifiers = tuple(str(item) for item in identifiers)
        if len(identifiers) != len(theta) or any(not identifier for identifier in identifiers):
            raise ValueError("identifiers must be nonempty and aligned with the angle batch")
        return identifiers

    def _evaluate(self, theta, identifiers, normalize, with_gradient):
        angles = theta.detach().numpy()
        values = np.empty(len(angles), dtype=np.float64)
        gradients = np.empty(angles.shape, dtype=np.float64) if with_gradient else None
        for index, identifier in enumerate(identifiers):
            started = time.perf_counter()
            case = self.case_store.get_case(identifier)
            self.store_access_seconds += time.perf_counter() - started
            started = time.perf_counter()
            objective = AnalyticPatchCase(case)
            self.adapter_seconds += time.perf_counter() - started
            if objective.n != angles.shape[1]:
                raise ValueError("All IDs in an angle batch must have its chain length")
            started = time.perf_counter()
            if with_gradient:
                values[index], gradients[index] = objective.value_and_grad(angles[index])
            else:
                values[index] = objective.value(angles[index])
            if normalize:
                denominator = max(objective.field_reward, self.floor)
                values[index] /= denominator
                if with_gradient:
                    gradients[index] /= denominator
            self.contraction_seconds += time.perf_counter() - started
            # No mapped views survive this iteration through the autograd
            # context. The store controls eviction and owns the only LRU.
            del objective, case
        self.calls += 1
        if with_gradient:
            self.value_gradient_examples += len(angles)
            self.maximum_saved_gradient_bytes = max(self.maximum_saved_gradient_bytes, gradients.nbytes)
        else:
            self.value_only_examples += len(angles)
        return values, gradients

    def forward(self, theta, identifiers):
        identifiers = self._inputs(theta, identifiers)
        if torch.is_grad_enabled() and theta.requires_grad:
            return _AnalyticBridge.apply(theta, self, identifiers, True)
        return torch.from_numpy(self._evaluate(theta, identifiers, True, False)[0])

    def raw_costs(self, theta, identifiers):
        identifiers = self._inputs(theta, identifiers)
        if torch.is_grad_enabled() and theta.requires_grad:
            return _AnalyticBridge.apply(theta, self, identifiers, False)
        return torch.from_numpy(self._evaluate(theta, identifiers, False, False)[0])

    def diagnostics(self):
        return {"calls": self.calls, "value_gradient_examples": self.value_gradient_examples,
                "value_only_examples": self.value_only_examples, "store_access_seconds": self.store_access_seconds,
                "adapter_seconds": self.adapter_seconds, "contraction_seconds": self.contraction_seconds,
                "maximum_saved_gradient_bytes": self.maximum_saved_gradient_bytes, "owned_operator_bytes": 0,
                "normalization": "Q/max(Q_field,floor)", "floor": self.floor,
                "derivative_scope": "exact_cached_objective_first_order_angle_derivatives_only",
                "persistent_operator_cache_owner": "case_store", "real_Ry_only": True}
