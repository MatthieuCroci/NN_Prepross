"""Deterministic expectations of local observables under open-patch dynamics.

The CTMC generator is assembled only on the sites of each patch. Evolution is
in the backward picture so the propagated observables can be cached and
contracted with many different initial product distributions. Thermal targets
are exact chain marginals from the driver's transfer recursion.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from numbers import Integral

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import expm_multiply

from .driver import IsingChain, gaussian_flip_rate


@lru_cache(maxsize=12)
def _basis(width):
    masks = 1 << np.arange(width)
    state_ids = np.arange(1 << width)
    bits = ((state_ids[:, None] & masks) != 0).astype(np.int8)
    spins = 2 * bits - 1
    destinations = np.column_stack((state_ids[:, None] ^ masks, state_ids)).ravel()
    row_pointers = np.arange(len(state_ids) + 1) * (width + 1)
    return bits, spins, destinations, row_pointers


def _generator(couplings, fields, beta):
    """Return the row generator Q, for which exp(tQ) acts on observables."""
    width = len(fields)
    _, spins, destinations, row_pointers = _basis(width)
    local_fields = np.broadcast_to(fields, spins.shape).copy()
    local_fields[:, 1:] += couplings * spins[:, :-1]
    local_fields[:, :-1] += couplings * spins[:, 1:]
    rates = gaussian_flip_rate(2 * beta * spins * local_fields)
    diagonal = -rates.sum(axis=1)
    entries = np.column_stack((rates, diagonal)).ravel()
    size = len(spins)
    return csr_matrix((entries, destinations, row_pointers), shape=(size, size)), float(diagonal.sum())


@dataclass(frozen=True)
class _PatchGroup:
    sites: np.ndarray        # observable, site within its patch
    observables: np.ndarray  # observable index (singles first, then bonds)
    evolved: np.ndarray      # observable, patch configuration, time


@dataclass(frozen=True)
class PatchCache:
    n: int
    buffer: int
    times: np.ndarray
    thermal: np.ndarray
    _groups: tuple[_PatchGroup, ...]
    _equilibrium: np.ndarray

    def _evaluate(self, probabilities, with_gradient):
        p = np.asarray(probabilities, dtype=float)
        if p.shape != (self.n,) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise ValueError("Provide one probability in [0, 1] for each chain site")

        estimates = np.empty_like(self._equilibrium)
        gradient = np.zeros(self.n) if with_gradient else None
        for group in self._groups:
            p_local = p[group.sites]
            weights = np.ones((len(p_local), 1))
            history = []
            for prob in p_local.T:
                prob = prob[:, None]
                if with_gradient:
                    history.append((prob, weights))
                weights = np.concatenate((weights * (1 - prob), weights * prob), axis=1)
            values = np.einsum("ms,mst->mt", weights, group.evolved)
            estimates[:, group.observables] = values.T
            if gradient is not None:
                residual = values - self.thermal[group.observables, None]
                adjoint = np.einsum("mt,mst->ms", residual, group.evolved)
                for site, (prob, prev) in reversed(list(enumerate(history))):
                    down, up = np.split(adjoint, 2, axis=1)
                    contribution = np.einsum("ms,ms->m", up - down, prev)
                    gradient += np.bincount(group.sites[:, site], weights=contribution, minlength=self.n)
                    adjoint = (1 - prob) * down + prob * up

        if gradient is not None:
            gradient *= 2.0 / estimates.size
        return estimates, gradient

    def expectations(self, probabilities):
        """Return patch estimates with shape (time, 2*n - 1)."""
        return self._evaluate(probabilities, with_gradient=False)[0]

    def equilibrium_expectations(self):
        """Evolve exact chain-Gibbs marginals on the patches to diagnose boundary bias."""
        return self._equilibrium.copy()

    def losses(self, probabilities):
        """Mean squared deviation from the thermal target at each time."""
        return np.mean((self.expectations(probabilities) - self.thermal) ** 2, axis=1)

    def loss(self, probabilities):
        return float(np.mean(self.losses(probabilities)))

    def loss_and_gradient(self, probabilities):
        """Mean squared loss and its derivative with respect to up probabilities."""
        estimates, gradient = self._evaluate(probabilities, with_gradient=True)
        return float(np.mean((estimates - self.thermal) ** 2)), gradient


def build_cache(chain: IsingChain, buffer: int, times) -> PatchCache:
    """Cache evolved single-spin and adjacent-spin product observables.

    Observables evolve under open boundaries of each patch. The cut bonds are
    omitted from the patch generator. A single-spin patch has up to
    1 + 2*buffer sites and a bond patch up to 2 + 2*buffer sites.
    """
    if not isinstance(buffer, Integral) or isinstance(buffer, bool) or not 0 <= buffer <= 5:
        raise ValueError("buffer must be an integer from 0 to 5")
    if chain.n <= 2 + 2 * buffer:
        raise ValueError("Each patch must be smaller than the full chain")
    times = np.array(times, ndmin=1, dtype=float, copy=True)
    if (times.ndim != 1 or not len(times) or not np.isfinite(times).all()
            or times[0] < 0 or np.any(np.diff(times) <= 0)):
        raise ValueError("Use a nonempty sequence of increasing, nonnegative times")
    times.flags.writeable = False

    intervals = {}
    for support in (1, 2):
        for site in range(chain.n - support + 1):
            left = max(0, site - buffer)
            right = min(chain.n, site + support + buffer)
            index = site if support == 1 else chain.n + site
            intervals.setdefault((left, right), []).append((index, site - left, support))

    gibbs = chain.gibbs_reference()
    thermal = np.r_[gibbs.magnetization_sites, gibbs.bond_correlations]
    equilibrium = np.empty((len(times), len(thermal)))
    by_width = {}
    for (left, right), specifications in intervals.items():
        width = right - left
        bits, spins, _, _ = _basis(width)
        indices = [index for index, _, _ in specifications]
        values = np.column_stack([
            spins[:, site] if support == 1 else spins[:, site] * spins[:, site + 1]
            for _, site, support in specifications
        ]).astype(float)
        generator, trace = _generator(chain.couplings[left:right - 1], chain.fields[left:right], chain.beta)
        initial_up = (1 + gibbs.magnetization_sites[left]) / 2
        equilibrium_weights = np.where(bits[:, 0], initial_up, 1 - initial_up)
        for j in range(width - 1):
            equilibrium_weights *= gibbs.transition[left + j, bits[:, j], bits[:, j + 1]]
        evolved = []
        previous = 0.0
        for t_index, time in enumerate(times):
            duration = time - previous
            if duration > 0:
                values = expm_multiply(duration * generator, values, traceA=duration * trace)
            evolved.append(values)
            equilibrium[t_index, indices] = equilibrium_weights @ values
            previous = time
        by_width.setdefault(width, []).append((left, indices, np.stack(evolved, axis=-1)))

    groups = []
    for width, blocks in sorted(by_width.items()):
        sites = np.concatenate([np.tile(np.arange(left, left + width), (len(indices), 1))
                                for left, indices, _ in blocks])
        ids = np.concatenate([indices for _, indices, _ in blocks])
        values = np.concatenate([values.transpose(1, 0, 2) for _, _, values in blocks])
        groups.append(_PatchGroup(sites, ids, values))
    return PatchCache(chain.n, buffer, times, thermal, tuple(groups), equilibrium)
