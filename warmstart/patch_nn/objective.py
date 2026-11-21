"""Batched differentiable cached observable reward for real product-Ry states."""
from __future__ import annotations

from numbers import Integral

import numpy as np
import torch
from torch import nn


def _raw_tensor(value):
    # Python floating lists must first become NumPy float64; torch.as_tensor
    # alone would use its default float32 and irreversibly round constants.
    if not isinstance(value, torch.Tensor):
        value = np.asarray(value)
    if isinstance(value, np.ndarray) and not value.flags.writeable:
        value = value.copy()
    return torch.as_tensor(value, device="cpu")


def _constant(value):
    return _raw_tensor(value).to(dtype=torch.float64).detach()


class CachedPatchReward(nn.Module):
    """Return one normalized physical cost per predicted product state.

    Geometry is common to all N Hamiltonians; operator group g has shape
    [N,G_g,2^m,2^m]. ``target`` is [N,M] and ``field_reward`` is [N].
    ``forward(theta[B,n],indices[B])`` returns Q(theta)/max(Q_field,floor).
    ``raw_costs`` returns Q without normalization. All cached arrays are fixed;
    autograd differentiates only through product-state angles. Re(B) is exact
    for real Ry kets, not a valid replacement for arbitrary phase-bearing kets.
    """
    def __init__(self, operators, geometry, target, field_reward, floor=1e-12, n=None):
        super().__init__()
        if not np.isfinite(floor) or floor <= 0:
            raise ValueError("Normalization floor must be positive and finite")
        if not isinstance(operators, (tuple, list)) or not operators or len(operators) != len(geometry):
            raise ValueError("Operators and geometry must be aligned nonempty group lists")
        raw_target = _raw_tensor(target)
        raw_field = _raw_tensor(field_reward)
        if raw_target.is_complex() or raw_field.is_complex():
            raise ValueError("Targets and field rewards must be real")
        targets, field = _constant(target), _constant(field_reward)
        if (targets.ndim != 2 or not targets.numel() or field.shape != (targets.shape[0],)
                or not torch.isfinite(targets).all() or not torch.isfinite(field).all() or (field < 0).any()):
            raise ValueError("Targets[N,M] and field_reward[N] must be finite and aligned; rewards nonnegative")
        self.instance_count, self.observable_count = targets.shape
        self.floor = float(floor)
        self.register_buffer("target", targets)
        self.register_buffer("field_reward", field)
        self.geometry = []
        seen, max_site = [], -1
        for group_index, (values, entry) in enumerate(zip(operators, geometry)):
            interval = entry.get("interval")
            if (not isinstance(interval, (tuple, list)) or len(interval) != 2
                    or any(isinstance(x, bool) or not isinstance(x, Integral) for x in interval)
                    or interval[0] < 0 or interval[1] < interval[0]):
                raise ValueError("Geometry intervals must be valid inclusive integer site bounds")
            start, end = map(int, interval)
            max_site = max(max_site, end)
            raw_indices = np.asarray(entry.get("indices"))
            if (raw_indices.ndim != 1 or not len(raw_indices) or raw_indices.dtype.kind not in "iu"
                    or raw_indices.min() < 0 or raw_indices.max() >= self.observable_count):
                raise ValueError("Geometry indices must be valid integers")
            indices = torch.as_tensor(raw_indices.copy(), dtype=torch.long)
            raw = _raw_tensor(values)
            d = 2 ** (end - start + 1)
            if raw.shape != (self.instance_count, len(indices), d, d) or not torch.isfinite(raw).all():
                raise ValueError("Cached operator group has wrong dimensions or nonfinite entries")
            if not torch.allclose(raw, raw.conj().transpose(-1, -2), rtol=1e-10, atol=1e-10):
                raise ValueError("Cached observables must be Hermitian")
            if raw.is_complex():
                raw = raw.real.contiguous()
            tensor = _constant(raw)
            self.register_buffer(f"operators_{group_index}", tensor)
            self.register_buffer(f"indices_{group_index}", indices)
            self.geometry.append({"interval": (start, end), "indices": raw_indices.tolist()})
            seen.extend(raw_indices.tolist())
        if sorted(seen) != list(range(self.observable_count)):
            raise ValueError("Geometry must cover all observable indices exactly once")
        self.n = max_site + 1 if n is None else n
        if isinstance(self.n, bool) or not isinstance(self.n, Integral) or self.n < max_site + 1:
            raise ValueError("n must include all geometry sites")
        self.n = int(self.n)

    def _inputs(self, theta, indices):
        if (not isinstance(theta, torch.Tensor) or theta.ndim != 2 or theta.shape[1] != self.n
                or not len(theta) or theta.is_complex() or not torch.isfinite(theta).all()):
            raise ValueError(f"theta must be a nonempty finite real tensor (B,{self.n})")
        if theta.device != self.target.device:
            raise ValueError("Angles and cache must be on the same device")
        theta = theta.to(dtype=torch.float64)
        if indices is None:
            if len(theta) != self.instance_count:
                raise ValueError("Explicit instance indices are required for a subset batch")
            indices = torch.arange(self.instance_count, device=theta.device)
        else:
            indices = torch.as_tensor(indices, device=theta.device)
        if (indices.ndim != 1 or len(indices) != len(theta) or indices.dtype not in (torch.int64, torch.int32)
                or indices.min() < 0 or indices.max() >= self.instance_count):
            raise ValueError("indices must align with the batch and refer to cached instances")
        return theta, indices.to(dtype=torch.long)

    def features(self, theta, indices=None):
        theta, indices = self._inputs(theta, indices)
        local = torch.stack((torch.cos(theta / 2), torch.sin(theta / 2)), dim=-1)
        group_features, group_indices = [], []
        for group_index, entry in enumerate(self.geometry):
            start, end = entry["interval"]
            ket = torch.ones((len(theta), 1), dtype=torch.float64, device=theta.device)
            for site in range(start, end + 1):
                ket = (ket.unsqueeze(-1) * local[:, site].unsqueeze(1)).reshape(len(theta), -1)
            operators = getattr(self, f"operators_{group_index}").index_select(0, indices)
            applied = torch.matmul(operators, ket[:, None, :, None]).squeeze(-1)
            group_features.append((applied * ket[:, None, :]).sum(dim=-1))
            group_indices.append(getattr(self, f"indices_{group_index}"))
        values = torch.cat(group_features, dim=1)
        order = torch.argsort(torch.cat(group_indices))
        return values.index_select(1, order)

    def raw_costs(self, theta, indices=None):
        theta, indices = self._inputs(theta, indices)
        residual = self.features(theta, indices) - self.target.index_select(0, indices)
        return residual.square().mean(dim=1)

    def forward(self, theta, indices=None):
        theta, indices = self._inputs(theta, indices)
        return self.raw_costs(theta, indices) / self.field_reward.index_select(0, indices).clamp_min(self.floor)

    def diagnostics(self):
        return {"n": self.n, "instances": self.instance_count, "observables": self.observable_count,
                "normalization": "Q/max(Q_field,floor)", "floor": self.floor,
                "buffer_array_bytes": sum(value.numel() * value.element_size() for value in self.buffers()),
                "real_Ry_only": True, "cached_constants_require_grad": False}
