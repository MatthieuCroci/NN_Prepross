"""Independent full-chain trajectory check of the frozen classical warm starts."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .driver import IsingChain, ReactionNetwork

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/classical_ising_nn_v1/evaluation.json"
OUT = ROOT / "results/classical_ising_nn_n100_relaxation_v1"
THRESHOLD = 0.05
SUSTAIN = 3
TIMES = np.arange(53, dtype=float)
METHODS = {
    "nn": ("NN", "#0072B2"),
    "teacher": ("Direct patch optimizer", "#009E73"),
    "gibbs": ("Gibbs-marginal product", "#8352A2"),
    "all_up": ("All up", "#D55E00"),
    "random": ("Fair random product", "#667681"),
}
SEED = 210914


def _write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _ArrayRates(ReactionNetwork):
    """Vectorize rate lookup while retaining CRNToolkit's direct method."""

    def __init__(self, chain):
        super().__init__(species=chain.network.species, reactions=chain.network.reactions)
        self.sites = np.arange(chain.n)
        self.left = np.maximum(0, self.sites - 1)
        self.right = np.minimum(chain.n - 1, self.sites + 1)
        self.channels = 2 * self.sites
        self.table = np.asarray(chain._rate_tables())
        self._stoichiometry = super().stoichiometry_matrix
        self._stoichiometry.flags.writeable = False

    @property
    def stoichiometry_matrix(self):
        return self._stoichiometry

    def propensities(self, x, t=0.0):
        out = np.zeros(self.num_reactions)
        out[self.channels + x] = self.table[self.sites, x, x[self.left], x[self.right]]
        return out


def _checked_chain(case, beta):
    chain = IsingChain(case["couplings"], case["fields"], beta)
    accelerated = _ArrayRates(chain)
    # These eight repeating patterns exercise all three-bit neighborhoods
    # at each interior site and both boundary sites.
    for pattern in range(8):
        bits = (pattern >> (np.arange(chain.n) % 3)) & 1
        np.testing.assert_array_equal(accelerated.propensities(bits), chain.network.propensities(bits))
    np.testing.assert_array_equal(accelerated.stoichiometry_matrix, chain.network.stoichiometry_matrix)
    initial = np.where(np.arange(chain.n) % 2, 1, -1)
    original_path = chain.simulate(initial, [0, 1, 2], seed=3)
    chain.network = accelerated
    accelerated_path = chain.simulate(initial, [0, 1, 2], seed=3)
    np.testing.assert_array_equal(original_path.spins, accelerated_path.spins)
    np.testing.assert_array_equal(original_path.events, accelerated_path.events)
    return chain


def _squared_error(spins, target):
    """Estimate squared observable bias, removing finite-trajectory noise bias."""
    count, _, n = spins.shape
    obs = np.concatenate((spins, spins[:, :, :-1] * spins[:, :, 1:]), axis=2)
    residual = obs - target
    sums = residual.sum(axis=0)
    # Only cross-trajectory products enter. Independence gives E[y_j*y_k]=(E[y])^2.
    per_path_pair_sum = np.einsum("ntk,tk->nt", residual, sums)
    per_path_pair_sum -= np.einsum("ntk,ntk->nt", residual, residual)
    pair_sum = per_path_pair_sum.sum(axis=0)
    terms = 2 * n - 1
    estimate = pair_sum / (count * (count - 1) * terms)
    leave_one = (pair_sum - 2 * per_path_pair_sum) / ((count - 1) * (count - 2) * terms)
    variance = (count - 1) / count * np.sum((leave_one - leave_one.mean(axis=0)) ** 2, axis=0)
    return estimate, variance


def _evaluate(job):
    case, method, case_index, method_index, count, beta = job
    record_start = perf_counter()
    chain = _checked_chain(case, beta)
    gibbs = chain.gibbs_reference()
    target = np.r_[gibbs.magnetization_sites, gibbs.bond_correlations]
    p = np.asarray(case["probabilities"][method])
    initial_seed, path_seed = np.random.SeedSequence([SEED, case_index, method_index]).spawn(2)
    spins = 2 * (np.random.default_rng(initial_seed).random((count, chain.n)) < p).astype(np.int8) - 1
    paths = chain.simulate(spins, TIMES, seed=path_seed.generate_state(4))
    np.testing.assert_array_equal(paths.spins[:, 0], spins)
    estimate, variance = _squared_error(paths.spins, target)
    centered = 2 * p - 1
    initial_moments = np.r_[centered, centered[:-1] * centered[1:]]
    exact_initial = float(np.mean((initial_moments - target) ** 2))
    initial_difference = abs(estimate[0] - exact_initial)
    if initial_difference > 6 * np.sqrt(variance[0]) + 1e-12:
        raise ArithmeticError("Sampled time-zero error disagrees with analytic product expectations")
    estimate[0], variance[0] = exact_initial, 0.0
    return {"id": case["id"], "method": method, "squared_error": estimate.tolist(),
            "jackknife_variance": variance.tolist(), "mean_flip_events": float(paths.events.mean()),
            "initial_mse_check_error": float(initial_difference),
            "wall_seconds": perf_counter() - record_start}


def _crossing(values):
    for offset in range(len(TIMES) - SUSTAIN + 1):
        if np.all(values[offset:offset + SUSTAIN] <= THRESHOLD):
            return int(TIMES[offset])
    return None


def _summarize(protocol, records):
    metrics = {}
    methods_by_case = {}
    for name in METHODS:
        same_method = [r for r in records if r["method"] == name]
        pooled = np.mean([r["squared_error"] for r in same_method], axis=0)
        se = np.sqrt(np.sum([r["jackknife_variance"] for r in same_method], axis=0)) / len(same_method)
        rms = np.sqrt(np.maximum(0, pooled))
        lower = np.sqrt(np.maximum(0, pooled - 1.96 * se))
        upper = np.sqrt(np.maximum(0, pooled + 1.96 * se))
        metrics[name] = {
            "unbiased_squared_error": pooled.tolist(), "rms": rms.tolist(),
            "pointwise_lower": lower.tolist(), "pointwise_upper": upper.tolist(),
            "crossing_time": _crossing(rms),
            "lower_curve_crossing": _crossing(lower), "upper_curve_crossing": _crossing(upper),
        }
        for record in same_method:
            methods_by_case.setdefault(record["id"], {})[name] = _crossing(
                np.sqrt(np.maximum(0, record["squared_error"])))
    return {"protocol": protocol, "pooled": metrics, "crossings_by_case": methods_by_case,
            "records": records}


def render(out, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = summary["pooled"]
    fig, (curves, markers) = plt.subplots(
        2, 1, sharex=True, figsize=(10, 7), layout="constrained",
        gridspec_kw={"height_ratios": [3, 1.4]})
    for y, (method, (label, color)) in zip(reversed(range(len(METHODS))), METHODS.items()):
        item = data[method]
        linestyles = {"teacher": "--", "gibbs": "-.", "random": ":"}
        curves.fill_between(TIMES, item["pointwise_lower"], item["pointwise_upper"],
                            color=color, alpha=0.10)
        curves.plot(TIMES, item["rms"], color=color, label=label,
                    ls=linestyles.get(method, "-"), lw=2.5 if method == "nn" else 1.8)
        time = item["crossing_time"]
        if time is None:
            markers.plot(TIMES[-1], y, ">", color=color)
            markers.annotate(f">{TIMES[-1]:g}", (TIMES[-1], y), xytext=(-8, 6),
                             ha="right", color=color, textcoords="offset points")
            continue
        curves.plot(time, item["rms"][time], "o", ms=5, color=color)
        markers.hlines(y, 0, time, color=color, alpha=0.23, lw=5)
        markers.plot(time, y, "o", color=color, ms=7)
        markers.annotate(f"{time}", (time, y), xytext=(6, 4), color=color,
                         textcoords="offset points", fontweight="bold")
    curves.axhline(THRESHOLD, color="#333333", lw=1, ls="--")
    curves.text(0.99, THRESHOLD + 0.013, f"Common target: RMS {THRESHOLD:.2f}",
                transform=curves.get_yaxis_transform(), ha="right", fontsize=10)
    curves.set(ylim=(0, None), ylabel="RMS observable error to Gibbs")
    curves.legend(ncols=2, fontsize=9, frameon=False)
    markers.set(yticks=list(reversed(range(len(METHODS)))),
                yticklabels=[label for label, _ in METHODS.values()],
                ylim=(-0.55, len(METHODS) - 0.45), xlabel="Sampler evolution time (fixed per-site clock)",
                xlim=(0, TIMES[-1] + 2))
    markers.set_title("First of three consecutive sampled times below target", loc="left", fontsize=11)
    markers.tick_params(axis="y", length=0)
    for ax in (curves, markers):
        ax.grid(axis="x", alpha=0.19)
        ax.spines[["top", "right"]].set_visible(False)
    protocol = summary["protocol"]
    fig.suptitle("100-spin Ising chain: relaxation from different starts\n"
                 f"Full-chain trajectories · {len(protocol['cases'])} held-out Hamiltonians · "
                 f"{protocol['trajectories_per_start_per_case']} paths per start per chain",
                 fontsize=15)
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"n100_convergence.{suffix}", dpi=180)
    plt.close(fig)


def run(count, workers):
    parent = json.loads(SOURCE.read_text())
    checkpoint = SOURCE.with_name("selected.pt")
    if _sha(checkpoint) != parent["checkpoint_sha256"]:
        raise ArithmeticError("The saved predictions do not match the frozen checkpoint")
    cases = sorted([c for c in parent["cases"] if c["n"] == 100], key=lambda c: c["id"])[:4]
    if len(cases) != 4:
        raise ValueError("Need four held-out n=100 cases")
    beta = json.loads(SOURCE.with_name("protocol.json").read_text())["beta"]
    protocol = {
        "cases": [c["id"] for c in cases], "selection": "First four test identifiers at n=100",
        "beta": beta, "trajectories_per_start_per_case": count, "methods": list(METHODS),
        "recorded_times": TIMES.tolist(), "target_rms": THRESHOLD, "consecutive_times": SUSTAIN,
        "seed": SEED, "schema": 1, "source_evaluation_sha256": _sha(SOURCE),
        "source_checkpoint_sha256": _sha(checkpoint),
        "metric": "RMS of ensemble mean errors to exact thermal single-site and nearest-neighbor "
                  "spin moments, averaged as MSE over fixed held-out chains. "
                  "Squared bias is estimated with cross-trajectory products, clipped at zero for plotting. "
                  "Shading uses pointwise normal jackknife intervals conditional on the four chains.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    states = OUT / "cases"
    states.mkdir(exist_ok=True)
    protocol_file = OUT / "protocol.json"
    if protocol_file.exists():
        if json.loads(protocol_file.read_text()) != protocol:
            raise ValueError("Existing output uses another protocol")
    else:
        _write(protocol_file, protocol)
    jobs = [(case, method, i, j, count, beta)
            for i, case in enumerate(cases) for j, method in enumerate(METHODS)]
    pending = [job for job in jobs if not (states / f"{job[0]['id']}_{job[1]}.json").exists()]
    def save(record):
        _write(states / f"{record['id']}_{record['method']}.json", record)
        print(f"{record['id']} {record['method']}: {record['wall_seconds']:.1f}s", flush=True)
    if workers == 1:
        for job in pending:
            save(_evaluate(job))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for future in as_completed([pool.submit(_evaluate, job) for job in pending]):
                save(future.result())
    records = [json.loads((states / f"{job[0]['id']}_{job[1]}.json").read_text()) for job in jobs]
    result = _summarize(protocol, records)
    _write(OUT / "summary.json", result)
    render(OUT, result)
    print({name: row["crossing_time"] for name, row in result["pooled"].items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectories", type=int, default=384)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=2)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if args.trajectories < 3:
        parser.error("Use at least three trajectories")
    if args.plot_only:
        render(OUT, json.loads((OUT / "summary.json").read_text()))
    else:
        run(args.trajectories, args.workers)


if __name__ == "__main__":
    main()
