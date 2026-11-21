"""Plot completed zero-shot n6-to-n8 transfer artifacts without physics calls.

    python3 -m warmstart.transfer_n8.plot_results

All frozen result/source hashes and the n6 input provenance are checked before
plotting. This helper neither loads a network nor selects or refines controls.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, ScalarFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
METHODS = (
    "nn", "rbf_window", "patch_teacher", "full_reward_optimizer", "shared_angle",
    "field_aligned", "meanfield", "zero", "plus",
)
LABELS = {
    "nn": "NN: direct graph transfer",
    "rbf_window": "RBF: overlapping 6-site windows",
    "patch_teacher": "Patch reference (best found)",
    "full_reward_optimizer": "Full-observable reference (best found)",
    "shared_angle": "Shared angle (patch score)",
    "field_aligned": "Field aligned",
    "meanfield": "Interacting mean field",
    "zero": r"All $|0\rangle$",
    "plus": r"All $|+\rangle$",
}
COLORS = {"nn": "#2563EB", "rbf_window": "#C75B12", "patch_teacher": "#7C3AED",
          "full_reward_optimizer": "#64748B", "shared_angle": "#0F766E"}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _equal(value, expected, message):
    if value != expected:
        raise ValueError(message)


def _close(value, expected, message):
    if not np.allclose(value, expected, rtol=1e-11, atol=1e-12):
        raise ValueError(message)


class VerifiedResults:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.manifest_path = self.directory / "manifest.json"
        self.manifest = json.loads(self.manifest_path.read_text())
        _equal(self.manifest.get("status"), "completed", "Transfer experiment is incomplete")
        self.hashes = self.manifest.get("artifacts_sha256")
        if not isinstance(self.hashes, dict) or not self.hashes:
            raise ValueError("Missing frozen transfer-artifact hashes")
        for name, digest in self.hashes.items():
            if sha(self.path(name)) != digest:
                raise ValueError(f"Frozen transfer artifact changed: {name}")
        sources = self.manifest.get("source_fingerprints")
        if not isinstance(sources, dict) or not sources:
            raise ValueError("Missing frozen source hashes")
        for name, digest in sources.items():
            path = (ROOT / name).resolve()
            if not path.is_relative_to(ROOT) or sha(path) != digest:
                raise ValueError(f"Frozen experiment source changed: {name}")

    def path(self, name):
        path = (self.directory / name).resolve()
        if not path.is_relative_to(self.directory):
            raise ValueError(f"Artifact path escapes results directory: {name}")
        return path

    def payload(self, name):
        if name not in self.hashes:
            raise ValueError(f"Unregistered plot input: {name}")
        payload = self.path(name).read_bytes()
        if hashlib.sha256(payload).hexdigest() != self.hashes[name]:
            raise ValueError(f"Plot input changed while reading: {name}")
        return payload

    def json(self, name):
        return json.loads(self.payload(name))

    def arrays(self, name):
        with np.load(io.BytesIO(self.payload(name)), allow_pickle=False) as archive:
            return {key: archive[key].copy() for key in archive.files}


def load_results(directory):
    saved = VerifiedResults(directory)
    manifest = saved.manifest
    config, design, summary = [saved.json(name) for name in ("config.json", "design.json", "summary.json")]
    provenance = manifest["input_provenance"]
    _equal(manifest["config_sha256"], canonical_hash(config), "Frozen config hash disagrees")
    protocol = canonical_hash({"config": config, "sources": manifest["source_fingerprints"], "provenance": provenance})
    _equal(manifest["protocol_sha256"], protocol, "Frozen protocol hash disagrees")
    for flag in (manifest["no_n8_training_or_tuning"], provenance["no_n8_training_or_choice"],
                 config["no_retraining"], config["no_nn_refinement"],
                 summary["no_retraining"], summary["no_nn_refinement"]):
        _equal(flag, True, "The zero-shot/no-refinement protocol flags changed")
    linked = {
        "source_run_manifest_sha256": ROOT / config["source_run_directory"] / "manifest.json",
        "source_test_manifest_sha256": ROOT / config["source_test_directory"] / "manifest.json",
        "source_dataset_manifest_sha256": ROOT / config["source_dataset_directory"] / "manifest.json",
        "source_selection_sha256": ROOT / config["source_test_directory"] / "selection.json",
        "source_train_npz_sha256": ROOT / config["source_dataset_directory"] / "train.npz",
        "source_config_sha256": ROOT / config["source_config"],
        "checkpoint_sha256": ROOT / config["checkpoint"],
    }
    for key, path in linked.items():
        _equal(provenance[key], sha(path), f"Frozen n6 input changed: {key}")
    _equal(provenance["checkpoint_sha256"], config["checkpoint_expected_sha256"], "Wrong n6 checkpoint")
    for key in ("source_run_directory", "source_test_directory"):
        source_manifest = json.loads((ROOT / config[key] / "manifest.json").read_text())
        _equal(source_manifest["status"], "completed", "Referenced n6 experiment is incomplete")

    learned_freeze, prediction_freeze = saved.json("learned_freeze.json"), saved.json("prediction_freeze.json")
    for item in (learned_freeze, prediction_freeze):
        _equal(item["protocol_sha256"], protocol, "Prediction freeze references another protocol")
    _equal(learned_freeze["all_learned_predictions_frozen_before_any_n8_physics"], True,
           "Learned predictions were not frozen before n8 physics")
    _equal(learned_freeze["predictions_sha256"], saved.hashes["learned_predictions.npz"], "Learned predictions hash mismatch")
    _equal(learned_freeze["input_provenance"], provenance, "Learned prediction provenance mismatch")
    _equal(prediction_freeze["all_baseline_controls_frozen_before_any_hitting_times"], True,
           "Reference controls were not frozen before true-time comparison")
    _equal(prediction_freeze["predictions_sha256"], saved.hashes["predictions.npz"], "Reference prediction hash mismatch")
    _equal(prediction_freeze["learned_freeze_sha256"], saved.hashes["learned_freeze.json"], "Learned freeze link mismatch")
    _equal(manifest["prediction_freeze_sha256"], saved.hashes["prediction_freeze.json"], "Final freeze hash mismatch")

    learned, prediction, actual = [saved.arrays(name) for name in ("learned_predictions.npz", "predictions.npz", "times.npz")]
    count = config["count"]
    if (len(design) != count or len({entry["id"] for entry in design}) != count
            or actual["times"].shape != (count, len(METHODS))
            or not np.isfinite(actual["times"]).all() or np.any(actual["times"] <= 0)):
        raise ValueError("Incomplete design or invalid positive actual times")
    _equal(tuple(actual["methods"].tolist()), METHODS, "Unexpected transfer-method order")
    _equal(tuple(prediction["methods"].tolist()), METHODS, "Prediction/time method order mismatch")
    _equal(tuple(learned["methods"].tolist()), METHODS[:2], "Unexpected learned-method order")
    for item in (learned, prediction, actual):
        _equal(item["ids"].tolist(), [row["id"] for row in design], "Prediction/design ID order mismatch")
    if not np.array_equal(learned["theta"], prediction["theta"][:, :2]):
        raise ValueError("Learned controls changed during reference preparation")
    _equal(summary["all_physical_checks_valid"], True, "Physical checks did not all pass")
    _equal(summary["reference_scope"], "finite_budget_surrogate_optimizers_not_global_time_optima", "Reference scope changed")
    _equal(summary["rbf_scope"], "fixed_three_window_n6_transfer_heuristic", "RBF transfer scope changed")
    for item in (summary, manifest):
        _equal(item["case_count"], count, "Completed case count mismatch")
        _equal(item["physical_check_count"], count * len(METHODS), "Physical-check count mismatch")

    times = actual["times"]
    ratios = times / times[:, METHODS.index("patch_teacher"), None]
    for column, method in enumerate(METHODS):
        _close(summary["methods"][method]["mean_ratio"], ratios[:, column].mean(), "Method mean ratio mismatch")
        if column:
            comparison = summary["nn_vs_comparators"][method]
            pair = times[:, 0] / times[:, column]
            _close(comparison["ratio_distribution"]["mean"], pair.mean(), "Paired ratio mismatch")
            _equal(comparison["slowdown_over_five_percent_count"], int(np.sum(pair > 1.05)), "Slowdown count mismatch")
    for index, entry in enumerate(design):
        identifier = entry["id"]
        record, prepared = saved.json(f"records/{identifier}.json"), saved.json(f"prepared/{identifier}.json")
        _equal(record["id"], identifier, "Physical record ID mismatch")
        _equal(record["protocol_sha256"], protocol, "Physical record protocol mismatch")
        _equal(record["prediction_freeze_sha256"], saved.hashes["prediction_freeze.json"], "Physical record freeze mismatch")
        _equal(record["all_physical_checks_valid"], True, "Failed per-case physical checks")
        _equal(prepared["global_optimum_certified"], False, "Unexpected optimizer optimality claim")
        _equal(prepared["physics_selected_by_own_reward_only"], True, "Reference selection rule changed")
        _equal(prediction_freeze["prepared_hashes_sha256"][identifier], saved.hashes[f"prepared/{identifier}.hashes.json"],
               "Frozen prepared-case hash mismatch")
        _close([record["methods"][method]["hitting_time"] for method in METHODS], times[index],
               "Physical trajectories disagree with saved times")
    return {"saved": saved, "config": config, "summary": summary, "times": times, "ratios": ratios}


def plot_comparison(data, output):
    summary, config, ratios = data["summary"], data["config"], data["ratios"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    fig, (paired, distribution) = plt.subplots(1, 2, figsize=(15.2, 8.0),
                                               gridspec_kw={"width_ratios": [1, 1.52]})
    fig.subplots_adjust(left=.075, right=.97, top=.80, bottom=.255, wspace=.72)
    fig.suptitle("Zero-shot transfer: six to eight qubits", fontsize=17, y=.965)
    fig.text(.5, .916, f"{len(ratios)} fresh eight-qubit Hamiltonians  |  "
             rf"$\beta={config['beta']}$, $\epsilon={config['epsilon']}$  |  frozen n6 weights; no n8 training or refinement",
             ha="center", color="#475569", fontsize=11)
    x, y = ratios[:, METHODS.index("shared_angle")], ratios[:, 0]
    lower, upper = min(x.min(), y.min(), 1.), max(x.max(), y.max(), 1.)
    margin = max((upper - lower) * .09, .012)
    limits = (max(.001, lower - margin), upper + margin)
    paired.plot(limits, limits, color="#334155", lw=1.2)
    paired.axvline(1, color="#CBD5E1", ls="--", lw=.9)
    paired.axhline(1, color="#CBD5E1", ls="--", lw=.9)
    paired.scatter(x, y, s=36, color=COLORS["nn"], alpha=.8, edgecolors="white", linewidth=.45, zorder=3)
    paired.set(xlim=limits, ylim=limits, xlabel="Shared-angle time / patch-reference time",
               ylabel="NN time / patch-reference time", title="A  Transferred NN versus shared angle")
    paired.set_aspect("equal", adjustable="box")
    paired.grid(alpha=.16)
    comparison = summary["nn_vs_comparators"]["shared_angle"]
    paired.text(.04, .96, "Below diagonal: NN faster\n"
                f"NN faster: {comparison['first_wins']}   Shared angle faster: {comparison['second_wins']}\n"
                f"Ties: {comparison['ties']} (relative tolerance {config['comparison_relative_tie']:g})",
                transform=paired.transAxes, va="top", fontsize=8.7,
                bbox={"facecolor": "white", "alpha": .85, "edgecolor": "none", "pad": 3})

    positions = np.arange(len(METHODS))
    boxes = distribution.boxplot([ratios[:, i] for i in positions], vert=False, positions=positions,
                                 widths=.47, whis=(0, 100), showfliers=False, patch_artist=True,
                                 medianprops={"color": "#0F172A", "linewidth": 1.4},
                                 whiskerprops={"color": "#64748B", "linewidth": .9},
                                 capprops={"color": "#64748B", "linewidth": .9})
    jitter = np.random.default_rng(1042).uniform(-.12, .12, size=ratios.shape)
    for index, box in enumerate(boxes["boxes"]):
        color = COLORS.get(METHODS[index], "#94A3B8")
        box.set(facecolor=color, edgecolor=color, alpha=.27)
        distribution.scatter(ratios[:, index], positions[index] + jitter[:, index], color=color,
                             s=12, alpha=.62, edgecolors="none", zorder=3)
    distribution.axvline(1, color="#475569", lw=1, ls="--")
    distribution.set_yticks(positions, [LABELS[method] for method in METHODS])
    distribution.invert_yaxis()
    distribution.tick_params(axis="y", labelsize=9)
    distribution.set_title("B  All nine predeclared initializations", loc="left")
    distribution.set_xlabel("Actual convergence time / best-found patch-reference time")
    distribution.grid(axis="x", alpha=.18)
    if ratios.max() / ratios.min() > 6:
        distribution.set_xscale("log")
        distribution.set_xlabel("Actual time / patch-reference time (log scale)")
        distribution.xaxis.set_major_locator(LogLocator(base=10, subs=(1., 2., 5.)))
        distribution.xaxis.set_major_formatter(ScalarFormatter())

    fig.text(.075, .172, "Lower ratios are better; each dot is one held-out Hamiltonian. Boxes show median and quartiles; "
             f"whiskers span all {len(ratios)} cases. The patch reference is 1.", fontsize=9, color="#334155")
    fig.text(.075, .132, "Patch and full-observable references minimize surrogate scores with a finite optimization budget; "
             "neither certifies minimum convergence time.", fontsize=9, color="#334155")
    fig.text(.075, .092, "Window-RBF uses the frozen n6 fit and circular averages over three overlapping windows; "
             "it is one transfer heuristic. All reported times use direct GKLS trajectories.", fontsize=9, color="#334155")
    geometry = summary["patch_geometry"]
    dynamic, thermal = [geometry[name]["full_chain_observable_fraction"] for name in ("patch", "thermal")]
    fig.text(.075, .052, f"At n8, {dynamic:.1%} of dynamics patches and {thermal:.1%} of thermal patches cover the whole chain. "
             "This experiment tests n6-to-n8 transfer; it does not validate general large-n performance.", fontsize=9, color="#334155")
    paths = []
    for suffix in ("png", "pdf"):
        path = output / f"transfer_comparison.{suffix}"
        fig.savefig(path, dpi=190, facecolor="white")
        paths.append(path)
    plt.close(fig)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results/transfer_n8_v1")
    parser.add_argument("--output", type=Path, help="Defaults to INPUT/figures")
    args = parser.parse_args()
    data = load_results(args.input)
    output = args.output.resolve() if args.output else data["saved"].directory / "figures"
    if output == data["saved"].directory:
        raise ValueError("Figures require a separate supplemental output directory")
    output.mkdir(parents=True, exist_ok=True)
    paths = plot_comparison(data, output)
    provenance = {"source": "Completed saved transfer artifacts only; no simulations, reselection, or learned-control changes",
                  "input_manifest_sha256": sha(data["saved"].manifest_path),
                  "plotting_source_sha256": sha(Path(__file__)),
                  "figures_sha256": {path.name: sha(path) for path in paths}}
    (output / "plot_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
