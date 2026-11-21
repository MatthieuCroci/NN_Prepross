"""Open-chain classical Ising dynamics with Gaussian KMS spin-flip rates."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from third_party.CRNToolkit.crn_toolkit.network import ReactionNetwork
from third_party.CRNToolkit.crn_toolkit.ssa import direct_method


SPINS = np.array([-1, 1])
STARTS = ("up", "down", "random", "gibbs")


def _finite_vector(values, name):
    vector = np.array(values, dtype=float, copy=True)
    if vector.ndim != 1 or not np.isfinite(vector).all():
        raise ValueError(f"{name} must be a finite one-dimensional array")
    vector.flags.writeable = False
    return vector


def gaussian_flip_rate(beta_delta_energy):
    """Total X/Y flip rate for Pauli proposals normalized by 1/sqrt(3)."""
    x = np.asarray(beta_delta_energy, dtype=float)
    return (2 / 3) * np.exp(0.25 - ((x + 1) / 2) ** 2)


def _binary_probabilities(log_weights):
    weights = np.exp(log_weights - np.max(log_weights, axis=-1, keepdims=True))
    return weights / weights.sum(axis=-1, keepdims=True)


@dataclass(frozen=True)
class GibbsReference:
    """Thermal marginals and directed conditionals from transfer recursion."""

    first: np.ndarray
    transition: np.ndarray
    magnetization_sites: np.ndarray
    bond_correlations: np.ndarray
    energy_per_site: float

    def sample(self, count, rng):
        """Draw independent equilibrium configurations in one chain sweep."""
        n = len(self.magnetization_sites)
        bits = np.empty((count, n), dtype=np.int8)
        bits[:, 0] = rng.random(count) < self.first[1]
        for i in range(1, n):
            up = self.transition[i - 1, bits[:, i - 1], 1]
            bits[:, i] = rng.random(count) < up
        return 2 * bits - 1


@dataclass(frozen=True)
class SampledTrajectories:
    times: np.ndarray
    spins: np.ndarray  # (trajectory, time, site), entries +/-1
    events: np.ndarray


class IsingChain:
    """Open Ising chain H=-sum J_i s_i s_{i+1}-sum h_i s_i."""

    def __init__(self, couplings, fields, beta=0.75):
        self.couplings = _finite_vector(couplings, "couplings")
        self.fields = _finite_vector(fields, "fields")
        self.n = len(self.fields)
        self.beta = float(beta)
        if self.n < 1 or len(self.couplings) != self.n - 1:
            raise ValueError("Supply n fields and n-1 couplings for an open chain")
        if not np.isfinite(self.beta) or self.beta < 0:
            raise ValueError("beta must be finite and nonnegative")
        self.network = self._build_network()

    def _rate_tables(self):
        # Axes are site, current spin bit, left bit, right bit.
        left = np.r_[0.0, self.couplings]
        right = np.r_[self.couplings, 0.0]
        local = (self.fields[:, None, None] + left[:, None, None] * SPINS[None, :, None]
                 + right[:, None, None] * SPINS[None, None, :])
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            scaled_delta = 2 * self.beta * SPINS[None, :, None, None] * local[:, None, :, :]
            rates = gaussian_flip_rate(scaled_delta)
        if not np.isfinite(rates).all() or np.any(rates <= 0):
            raise ValueError("Gaussian rates exceed the representable range for these parameters")
        return rates.tolist()

    def _build_network(self):
        names = [f"s{i}" for i in range(self.n)]
        network = ReactionNetwork(species=names)
        tables = self._rate_tables()

        def propensity(site, source):
            # The missing neighbor is assigned any bit because its bond is zero.
            left, right = max(0, site - 1), min(self.n - 1, site + 1)
            rate = tables[site][source]

            def evaluate(bits):
                if bits[site] != source:
                    return 0.0
                return rate[bits[left]][bits[right]]

            return evaluate

        # CRNToolkit works with integer populations. Bit 0 encodes spin -1
        # and bit 1 encodes spin +1. Only one of the two events per site is active.
        for i, name in enumerate(names):
            network.add_reaction({name: 1}, propensity(i, 0), name=f"{name}_up")
            network.add_reaction({name: -1}, propensity(i, 1), name=f"{name}_down")
        return network

    def energy(self, spins):
        s = np.asarray(spins)
        if s.ndim < 1 or s.shape[-1] != self.n:
            raise ValueError("The last axis must have one entry per site")
        return -(s @ self.fields) - (s[..., :-1] * s[..., 1:]) @ self.couplings

    def gibbs_reference(self):
        """Compute exact open-chain thermal observables in O(n) arithmetic."""
        field_terms = self.beta * self.fields[:, None] * SPINS
        bonds = self.beta * self.couplings[:, None, None] * np.outer(SPINS, SPINS)
        tail = np.zeros((self.n, 2))
        transition = np.empty((self.n - 1, 2, 2))
        for i in range(self.n - 2, -1, -1):
            log_weights = bonds[i] + field_terms[i + 1] + tail[i + 1]
            transition[i] = _binary_probabilities(log_weights)
            tail[i] = np.logaddexp.reduce(log_weights, axis=-1)
            tail[i] -= tail[i].max()
        first = _binary_probabilities(field_terms[0] + tail[0])
        marginal = first.copy()
        magnetization = np.empty(self.n)
        correlations = np.empty(self.n - 1)
        magnetization[0] = marginal @ SPINS
        for i, conditional in enumerate(transition):
            pair = marginal[:, None] * conditional
            correlations[i] = np.sum(pair * np.outer(SPINS, SPINS))
            marginal = pair.sum(axis=0)
            magnetization[i + 1] = marginal @ SPINS
        energy = -(self.fields @ magnetization + self.couplings @ correlations) / self.n
        return GibbsReference(first, transition, magnetization, correlations, float(energy))

    def initial_states(self, kind, count, rng):
        if count < 1:
            raise ValueError("count must be positive")
        if kind == "up":
            return np.ones((count, self.n), dtype=np.int8)
        if kind == "down":
            return -np.ones((count, self.n), dtype=np.int8)
        if kind == "random":
            return 2 * rng.integers(0, 2, (count, self.n), dtype=np.int8) - 1
        if kind == "gibbs":
            return self.gibbs_reference().sample(count, rng)
        raise ValueError(f"Unknown preparation {kind!r}. Expected one of {STARTS}")

    def simulate(self, initial_states, times, *, seed=None, max_events=1_000_000):
        """Run independent CRNToolkit trajectories and sample on a time grid.

        initial_states can be one configuration or an array (trajectory, site).
        The caller can supply its own configurations, including correlated starts.
        """
        grid = _finite_vector(times, "times")
        if len(grid) < 2 or grid[0] != 0 or np.any(np.diff(grid) <= 0):
            raise ValueError("times must start at zero and increase to a positive horizon")
        starts = np.atleast_2d(initial_states)
        if starts.ndim != 2 or not len(starts) or starts.shape[1] != self.n:
            raise ValueError("initial_states must have shape (trajectory, site) or (site,)")
        if not np.isin(starts, SPINS).all():
            raise ValueError("initial_states must have entries -1 or +1")
        if not isinstance(max_events, (int, np.integer)) or isinstance(max_events, bool) or max_events < 1:
            raise ValueError("max_events must be a positive integer")
        sampled = np.empty((len(starts), len(grid), self.n), dtype=np.int8)
        events = np.empty(len(starts), dtype=np.int64)
        seeds = np.random.SeedSequence(seed).spawn(len(starts))
        for index, (start, child) in enumerate(zip(starts, seeds)):
            bits = (start.astype(np.int8) + 1) // 2
            path = direct_method(self.network, bits, float(grid[-1]), max_steps=max_events, seed=child)
            # Upstream appends the requested endpoint even if a path hits its cap.
            # Reject such paths to avoid passing off a frozen tail as simulation.
            if path.n_steps >= max_events:
                raise RuntimeError(f"Trajectory {index} reached its {max_events}-event cap")
            sampled[index] = 2 * path.evaluate(grid) - 1
            events[index] = path.n_steps
        return SampledTrajectories(grid, sampled, events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="JSON with couplings, fields and optional beta")
    parser.add_argument("--n", type=int, help="Number of sites for a uniform chain (default 50)")
    parser.add_argument("--J", type=float, help="Uniform coupling (default 1)")
    parser.add_argument("--h", type=float, help="Uniform field (default 0.2)")
    parser.add_argument("--beta", type=float, help="Inverse temperature (default 0.75)")
    parser.add_argument("--initial", choices=STARTS, default="random")
    parser.add_argument("--time", type=float, default=10.0)
    parser.add_argument("--points", type=int, default=21)
    parser.add_argument("--trajectories", type=int, default=64)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output", type=Path, help="Optional NPZ with sampled spins and inputs")
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error(f"{args.output} already exists")
    if args.input:
        if any(value is not None for value in (args.n, args.J, args.h, args.beta)):
            parser.error("Use --input by itself for Hamiltonian parameters")
        chain = IsingChain(**json.loads(args.input.read_text()))
    else:
        n = args.n if args.n is not None else 50
        if n < 1:
            parser.error("--n must be positive")
        chain = IsingChain(np.full(n - 1, 1.0 if args.J is None else args.J),
                           np.full(n, 0.2 if args.h is None else args.h),
                           0.75 if args.beta is None else args.beta)
    initial_seed, path_seed = np.random.SeedSequence(args.seed).spawn(2)
    initial = chain.initial_states(args.initial, args.trajectories, np.random.default_rng(initial_seed))
    started = perf_counter()
    run = chain.simulate(initial, np.linspace(0.0, args.time, args.points),
                         seed=path_seed.generate_state(4))
    elapsed = perf_counter() - started
    gibbs = chain.gibbs_reference()
    if args.output:
        with args.output.open("xb") as handle:
            np.savez_compressed(handle, times=run.times, spins=run.spins, events=run.events,
                                couplings=chain.couplings, fields=chain.fields, beta=chain.beta, seed=args.seed)
    print(json.dumps({"n": chain.n, "beta": chain.beta, "initial": args.initial,
                      "trajectories": len(run.spins), "mean_flip_events": float(run.events.mean()),
                      "wall_seconds": elapsed,
                      "final_energy_per_site": float(chain.energy(run.spins[:, -1]).mean() / chain.n),
                      "gibbs_energy_per_site": gibbs.energy_per_site,
                      "final_magnetization_per_site": float(run.spins[:, -1].mean()),
                      "gibbs_magnetization_per_site": float(gibbs.magnetization_sites.mean())}, indent=2))


if __name__ == "__main__":
    main()
