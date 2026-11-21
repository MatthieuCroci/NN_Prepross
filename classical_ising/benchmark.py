"""Validate the classical Ising driver on n=4,6, then pilot n=50,100."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import expm
from scipy.special import softmax

from .driver import IsingChain


EXACT_SIZES = (4, 6)
LARGE_SIZES = (50, 100)
EXACT_TIMES = np.array([0, 1, 2, 4, 8, 12], dtype=float)
LARGE_TIMES = np.array([0, 1, 2, 4, 8, 16, 24, 32], dtype=float)
EXACT_STARTS = ("up", "random")
LARGE_STARTS = ("up", "down", "random", "gibbs")
FAMILY_ERROR = 0.01


def pilot_chain(n):
    bond_seed, field_seed = np.random.SeedSequence(20261116).spawn(2)
    couplings = np.random.default_rng(bond_seed).uniform(0.7, 1.3, n - 1)
    fields = np.random.default_rng(field_seed).uniform(0.1, 0.3, n)
    return IsingChain(couplings, fields, beta=0.75)


def _run(chain, start, count, times, seed):
    init_seed, path_seed = np.random.SeedSequence(seed).spawn(2)
    initial = chain.initial_states(start, count, np.random.default_rng(init_seed))
    begin = perf_counter()
    result = chain.simulate(initial, times, seed=path_seed.generate_state(4))
    return result, perf_counter() - begin


def _exact_reference(chain):
    """Independent reference using whole-chain energies, with Q acting on columns."""
    size = 2**chain.n
    labels = np.arange(size)
    bits = (labels[:, None] >> np.arange(chain.n)) & 1
    spins = 2 * bits - 1
    energies = np.array([
        -sum(j * s[i] * s[i + 1] for i, j in enumerate(chain.couplings))
        -sum(h * spin for h, spin in zip(chain.fields, s)) for s in spins
    ])
    pi = softmax(-chain.beta * energies)
    generator = np.zeros((size, size))
    for site in range(chain.n):
        dest = labels ^ (1 << site)
        x = chain.beta * (energies[dest] - energies)
        generator[dest, labels] = (2 / 3) * np.exp(-x * x / 4 - x / 2)
    generator[labels, labels] = -generator.sum(axis=0)
    np.testing.assert_allclose(generator @ pi, 0, rtol=0, atol=1e-13)
    flows = generator * pi[None, :]
    np.testing.assert_allclose(flows, flows.T, rtol=0, atol=1e-13)

    # Recover the generator from CRNToolkit event registrations independently.
    network_generator = np.zeros_like(generator)
    changes = chain.network.stoichiometry_matrix.T
    place_values = 1 << np.arange(chain.n)
    for label, bit_row in enumerate(bits):
        props = chain.network.propensities(bit_row)
        active = props > 0
        after = bit_row + changes[active]
        np.testing.assert_array_equal(np.isin(after, [0, 1]), True)
        np.testing.assert_array_equal(np.abs(after - bit_row).sum(axis=1), 1)
        np.add.at(network_generator[:, label], after @ place_values, props[active])
        network_generator[label, label] = -props.sum()
    np.testing.assert_allclose(network_generator, generator, rtol=0, atol=1e-13)

    # Check the O(n) Gibbs reference against every enumerated probability.
    gibbs = chain.gibbs_reference()
    transfer_pi = gibbs.first[bits[:, 0]].copy()
    for i in range(chain.n - 1):
        transfer_pi *= gibbs.transition[i, bits[:, i], bits[:, i + 1]]
    np.testing.assert_allclose(transfer_pi, pi, rtol=0, atol=1e-13)
    np.testing.assert_allclose(gibbs.magnetization_sites, pi @ spins, rtol=0, atol=1e-13)
    np.testing.assert_allclose(gibbs.bond_correlations, pi @ (spins[:, :-1] * spins[:, 1:]),
                               rtol=0, atol=1e-13)
    np.testing.assert_allclose(gibbs.energy_per_site, pi @ energies / chain.n, rtol=0, atol=1e-13)
    return generator, pi, {
        "max_generator_error": float(np.max(np.abs(network_generator - generator))),
        "max_thermal_probability_error": float(np.max(np.abs(transfer_pi - pi))),
        "stationarity_residual_l1": float(np.sum(np.abs(generator @ pi))),
    }


def validate_exact(count):
    # Total variation of the empirical distribution is 1/count-Lipschitz in
    # each independent trajectory at a fixed time. Union bound across cases
    # and grid times, without assuming independence between different times.
    num_checks = len(EXACT_SIZES) * len(EXACT_STARTS) * len(EXACT_TIMES)
    sampling_slack = np.sqrt(np.log(num_checks / FAMILY_ERROR) / (2 * count))
    cases = []
    for n in EXACT_SIZES:
        chain = pilot_chain(n)
        generator, pi, checks = _exact_reference(chain)
        propagators = np.array([expm(t * generator) for t in EXACT_TIMES])
        size = len(pi)
        fits = {}
        for index, start in enumerate(EXACT_STARTS):
            p0 = np.full(size, 1 / size) if start == "random" else np.eye(1, size, size - 1)[0]
            exact = propagators @ p0
            assert exact.min() > -1e-13
            np.testing.assert_allclose(exact.sum(axis=1), 1, rtol=0, atol=1e-13)
            seed = 78000 + n * 10 + index
            run, seconds = _run(chain, start, count, EXACT_TIMES, seed)
            sampled_labels = ((run.spins + 1) // 2) @ (1 << np.arange(n))
            empirical = np.array([
                np.bincount(column, minlength=size) / count for column in sampled_labels.T
            ])
            discrepancy = 0.5 * np.abs(empirical - exact).sum(axis=1)
            # E[|empirical_i - exact_i|] <= sqrt(Var(empirical_i)).
            bound = 0.5 * np.sqrt(np.clip(exact * (1 - exact), 0, None) / count).sum(axis=1)
            bound += sampling_slack
            if np.any(discrepancy > bound):
                raise AssertionError(f"Empirical law failed the exact test for n={n}, start={start}")
            fits[start] = {
                "seed": seed, "wall_seconds": seconds,
                "empirical_vs_exact_tv": discrepancy.tolist(),
                "sampling_upper_limit": bound.tolist(),
                "exact_tv_to_gibbs": (0.5 * np.abs(exact - pi).sum(axis=1)).tolist(),
            }
            print(f"n={n}, {start}: max empirical vs exact TV {max(discrepancy):.5f}; passed", flush=True)
        cases.append({"n": n, "couplings": chain.couplings.tolist(), "fields": chain.fields.tolist(),
                      "beta": chain.beta, "checks": checks, "starts": fits})
    return {"passed": True, "trajectories_per_start": count, "times": EXACT_TIMES.tolist(),
            "family_failure_probability_bound": FAMILY_ERROR, "cases": cases}


def _moments(values):
    return {"mean": values.mean(axis=0).tolist(),
            "sem": (values.std(axis=0, ddof=1) / np.sqrt(len(values))).tolist()}


def run_large(count):
    cases = []
    for n in LARGE_SIZES:
        chain = pilot_chain(n)
        gibbs = chain.gibbs_reference()
        starts = {}
        for index, start in enumerate(LARGE_STARTS):
            seed = 93000 + n * 10 + index
            run, seconds = _run(chain, start, count, LARGE_TIMES, seed)
            spins = run.spins
            starts[start] = {
                "seed": seed, "wall_seconds": seconds,
                "mean_events": float(run.events.mean()),
                "energy_per_site": _moments(chain.energy(spins) / n),
                "magnetization_per_site": _moments(spins.mean(axis=-1)),
                "bond_correlation": _moments((spins[..., 1:] * spins[..., :-1]).mean(axis=-1)),
            }
            print(f"n={n}, {start}: {count} paths, {seconds:.2f}s, "
                  f"mean flips {run.events.mean():.1f}", flush=True)
        cases.append({"n": n, "couplings": chain.couplings.tolist(), "fields": chain.fields.tolist(),
                      "beta": chain.beta, "starts": starts, "thermal": {
                          "energy_per_site": gibbs.energy_per_site,
                          "magnetization_per_site": float(gibbs.magnetization_sites.mean()),
                          "bond_correlation": float(gibbs.bond_correlations.mean())}})
    return {"trajectories_per_start": count, "times": LARGE_TIMES.tolist(), "cases": cases,
            "scope": "Time-dependent observable means and standard errors. No global TV estimate."}


def _write(output, result):
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "exact", "large"), default="all")
    parser.add_argument("--outdir", type=Path, default=Path("results/classical_ising_v1"))
    parser.add_argument("--exact-trajectories", type=int, default=4096)
    parser.add_argument("--large-trajectories", type=int, default=256)
    args = parser.parse_args()
    if min(args.exact_trajectories, args.large_trajectories) < 2:
        parser.error("Use at least two trajectories per start")
    args.outdir.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "exact"):
        _write(args.outdir / "exact.json", validate_exact(args.exact_trajectories))
    if args.stage in ("all", "large"):
        _write(args.outdir / "scaling.json", run_large(args.large_trajectories))


if __name__ == "__main__":
    main()
