"""Cache a late signed mean-Z probe by adjoint tensor-network evolution."""

from pathlib import Path
import sys
from time import perf_counter

import numpy as np


def _mean_z_mps(n, from_arrays):
    """Rank-two MPS of coefficients in the unnormalized local Pauli basis."""
    block = np.zeros((2, 2, 4))
    block[0, 0, 0] = block[1, 1, 0] = 1.0
    block[0, 1, 3] = 1.0 / n
    arrays = [block.copy() for _ in range(n)]
    arrays[0] = arrays[0][:1]
    arrays[-1] = arrays[-1][:, 1:]
    return from_arrays(arrays, operator=False)


def _snapshot(state, site_array):
    arrays = tuple(np.array(site_array(state, i, operator=False), copy=True, order="C")
                   for i in range(state.L))
    if not all(np.isfinite(array).all() for array in arrays):
        raise FloatingPointError("Nonfinite adjoint mean-Z MPS")
    return arrays


class MagnetizationProbe:
    """Evaluate approximate <sum Z_i / n> for many starts after one evolution.

    The full-chain observable is an MPS, never a dense operator. Its evolution
    uses the adjoints of the fixed-width KMS gates in reverse order. This
    approximates the full KMS dynamics through generator support truncation,
    splitting, and MPS compression.
    """

    def __init__(self, hx, hz_sites, *, width=5, dt=0.25, bond=24, cutoff=1e-12,
                 times=(12., 16., 20., 24.), beta=0.75, J=1.):
        times = np.asarray(times, dtype=float)
        if (times.ndim != 1 or not len(times) or not np.isfinite(times).all()
                or times[0] < 0 or np.any(np.diff(times) <= 0)
                or not np.isfinite(dt) or dt <= 0):
            raise ValueError("Use increasing nonnegative times and a positive time step")
        steps = np.rint(times / dt).astype(int)
        if not np.allclose(steps * dt, times, rtol=0., atol=1e-12):
            raise ValueError("Every time must be an integer multiple of dt")

        clone = str(Path(__file__).resolve().parents[2] / "gibbs_state_prep")
        if clone not in sys.path:
            sys.path.insert(0, clone)
        from gibbs_state_prep.algorithm.preparation_quimb import _from_arrays, _site_array
        from .tn_local_generator import LocalKMS, _apply_window

        started = perf_counter()
        if width in (6, 7):
            from .shared_shift_wide_gate import wide_adjoint_sweep

            fields = np.asarray(hz_sites, dtype=float)
            if fields.ndim != 1 or fields.size < 2 or not np.isfinite(fields).all():
                raise ValueError("Supply at least two finite longitudinal fields")
            if (not np.isfinite([hx, J, beta, cutoff]).all() or beta <= 0
                    or cutoff < 0 or bond < 1):
                raise ValueError("Use finite Hamiltonian parameters, positive beta and bond, and cutoff >= 0")
            self.n = fields.size
            sweep = wide_adjoint_sweep(hx, fields, beta=beta, J=J, width=int(width), dt=dt)
        else:
            simulator = LocalKMS(hx, hz_sites, beta=beta, J=J, width=width, dt=dt,
                                 max_bond=bond, cutoff=cutoff)
            self.n = simulator.n
            # In normalized Pauli coordinates the adjoint gate is the transpose.
            # Our convention differs by the constant 2^(-n/2).
            sweep = [(start, stop, gate.T, not forward)
                     for start, stop, gate, forward in reversed(simulator._sweep)]
        built = perf_counter()
        self.times = times.copy()
        self.times.flags.writeable = False
        observable = _mean_z_mps(self.n, _from_arrays)
        by_step = set(steps)
        snapshots = []
        largest_bond = 1
        info = {"cur_orthog": "calc"}
        for step in range(steps[-1] + 1):
            if step:
                for start, stop, gate, forward in sweep:
                    _apply_window(observable, start, stop, gate, info, forward, bond, cutoff)
                largest_bond = max(largest_bond, int(observable.max_bond() or 1))
            if step in by_step:
                snapshots.append(_snapshot(observable, _site_array))
        self._snapshots = tuple(snapshots)
        now = perf_counter()
        self.diagnostics = {
            "width": int(width), "dt": float(dt), "bond_cap": int(bond),
            "cutoff": float(cutoff), "largest_observable_bond": largest_bond,
            "gate_build_seconds": built - started, "adjoint_evolution_seconds": now - built,
        }

    def _contract(self, bloch):
        values = []
        for snapshot in self._snapshots:
            boundary = np.ones((len(bloch), 1))
            for site, tensor in enumerate(snapshot):
                boundary = np.einsum("bi,ijk,bk->bj", boundary, tensor, bloch[:, site],
                                     optimize=True)
            values.append(boundary[:, 0])
        return np.asarray(values).T

    def values(self, theta):
        """Return (time,) for one Ry vector or (batch, time) for a batch."""
        angles = np.asarray(theta)
        batch = np.atleast_2d(angles)
        if (batch.ndim != 2 or not len(batch) or batch.shape[1] != self.n
                or batch.dtype.kind not in "fiu" or not np.isfinite(batch).all()):
            raise ValueError("Give finite real theta with shape (n,) or (batch,n)")
        bloch = np.zeros((len(batch), self.n, 4))
        bloch[:, :, 0] = 1.0
        bloch[:, :, 1] = np.sin(batch)
        bloch[:, :, 3] = np.cos(batch)
        values = self._contract(bloch)
        return values[0] if angles.ndim == 1 else values

    def mixed_values(self):
        """Return the probe at every time for the maximally mixed start."""
        bloch = np.zeros((1, self.n, 4))
        bloch[:, :, 0] = 1.0
        return self._contract(bloch)[0]
