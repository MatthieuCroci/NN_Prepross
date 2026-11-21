"""Scientific figures from completed, hash-verified patch-NN artifacts only.

    python3 -m warmstart.patch_nn.plot_results

This helper imports no simulator, network, optimizer, or experiment runner. It
does not select checkpoints or methods. Both development and held-out results
must be complete before any figures are written. Newly written figures are
supplemental artifacts; the frozen experiment manifests are never modified.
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
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, ScalarFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
METHODS = (
    "nn", "rbf", "patch_teacher", "full_reward_optimizer", "field_aligned",
    "meanfield", "zero", "plus", "shared_angle",
)
LABELS = {
    "nn": "Neural network",
    "rbf": "Reflected RBF",
    "patch_teacher": "Patch teacher (best found)",
    "full_reward_optimizer": "Full-observable optimizer (best found)",
    "field_aligned": "Field aligned",
    "meanfield": "Interacting mean field",
    "zero": r"All $|0\rangle$",
    "plus": r"All $|+\rangle$",
    "shared_angle": "Shared angle (patch score)",
}
COLORS = {"nn": "#2563EB", "rbf": "#C75B12", "patch_teacher": "#7C3AED",
          "full_reward_optimizer": "#64748B"}
SEED_COLORS = ("#2563EB", "#C75B12", "#7C3AED")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


class VerifiedArtifacts:
    """Verify every frozen artifact and source before exposing saved results."""

    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.manifest_path = self.directory / "manifest.json"
        self.manifest = json.loads(self.manifest_path.read_text())
        if self.manifest.get("status") != "completed":
            raise ValueError(f"Experiment is incomplete: {self.directory}")
        self.hashes = self.manifest.get("artifacts_sha256")
        if not isinstance(self.hashes, dict) or not self.hashes:
            raise ValueError(f"Missing artifact hashes: {self.directory}")
        for name, digest in self.hashes.items():
            path = self.path(name)
            if not path.is_file() or sha(path) != digest:
                raise ValueError(f"Frozen artifact changed: {path}")
        sources = self.manifest.get("source_fingerprints")
        if sources is None:
            sources = self.manifest.get("provenance", {}).get("source_fingerprints")
        if not isinstance(sources, dict) or not sources:
            raise ValueError(f"Missing frozen source hashes: {self.directory}")
        for name, digest in sources.items():
            path = (ROOT / name).resolve()
            if not path.is_relative_to(ROOT) or not path.is_file() or sha(path) != digest:
                raise ValueError(f"Frozen source changed: {name}")

    def path(self, name):
        path = (self.directory / name).resolve()
        if not path.is_relative_to(self.directory):
            raise ValueError(f"Artifact path escapes experiment directory: {name}")
        return path

    def payload(self, name):
        if name not in self.hashes:
            raise ValueError(f"Requested artifact is not in frozen manifest: {name}")
        payload = self.path(name).read_bytes()
        if hashlib.sha256(payload).hexdigest() != self.hashes[name]:
            raise ValueError(f"Artifact changed while reading: {name}")
        return payload

    def json(self, name):
        return json.loads(self.payload(name))

    def arrays(self, name):
        with np.load(io.BytesIO(self.payload(name)), allow_pickle=False) as archive:
            return {key: archive[key].copy() for key in archive.files}


def _same(value, expected, description):
    if value != expected:
        raise ValueError(description)


def _close(value, expected, description):
    if not np.allclose(value, expected, rtol=1e-11, atol=1e-12):
        raise ValueError(description)


def load_results(run_dir, test_dir):
    """Read completed frozen development/test artifacts without recomputation."""
    run, test = VerifiedArtifacts(run_dir), VerifiedArtifacts(test_dir)
    config, selection = run.json("config.json"), run.json("selection.json")
    training_summary, summary = run.json("summary.json"), test.json("summary.json")
    final_selection = test.json("selection.json")
    freeze = test.json("prediction_freeze.json")
    provenance = run.manifest["provenance"]
    config_hash = canonical_hash(config)
    for value in (provenance["config_sha256"], test.manifest["config_sha256"],
                  selection["config_sha256"], final_selection["config_sha256"]):
        _same(value, config_hash, "Config hashes disagree")
    _same(test.manifest["training_run_manifest_sha256"], sha(run.manifest_path),
          "Final test does not reference this completed training run")
    dataset = ROOT / config["dataset_directory"]
    dataset_hash = sha(dataset / "manifest.json")
    for value in (provenance["dataset_manifest_sha256"], test.manifest["training_manifest_sha256"],
                  selection["training_manifest_sha256"], final_selection["training_manifest_sha256"]):
        _same(value, dataset_hash, "Development dataset-manifest hashes disagree")
    _same(test.manifest["test_data_manifest_sha256"], sha(dataset / "test_manifest.json"),
          "Held-out dataset-manifest hash changed")
    test_data_manifest = json.loads((dataset / "test_manifest.json").read_text())
    _same(test_data_manifest["status"], "test_data_ready", "Held-out data is incomplete")
    _same(test_data_manifest["training_manifest_sha256"], dataset_hash,
          "Held-out dataset does not reference the development dataset")
    _same(test_data_manifest["frozen_selection_sha256"], test.hashes["selection.json"],
          "Held-out generation does not reference the frozen choices")
    _same(selection["status"], "checkpoint_selected", "Training checkpoint was not frozen")
    _same(final_selection["status"], "choices_frozen", "Final methods were not frozen")
    _same(final_selection["choices_frozen_before_test"], True, "Final choices were not frozen before test")
    _same(final_selection["training_selection_sha256"], run.hashes["selection.json"],
          "Final choices do not match training selection")
    _same(test.manifest["selection_sha256"], test.hashes["selection.json"], "Final selection hash mismatch")
    for value in (selection["checkpoint_sha256"], final_selection["checkpoint_sha256"],
                  test.manifest["checkpoint_sha256"]):
        _same(value, run.hashes["selected.pt"], "Selected checkpoint hashes disagree")
    _same(freeze["selection_sha256"], test.hashes["selection.json"], "Prediction-freeze selection mismatch")
    _same(freeze["predictions_sha256"], test.hashes["predictions.npz"], "Prediction-freeze artifact mismatch")
    _same(freeze["all_predictions_frozen_before_any_test_trajectory"], True,
          "Predictions were not frozen before physical testing")
    _same(training_summary["status"], "completed", "Training summary is incomplete")
    _same(summary["status"], "completed", "Final-test summary is incomplete")
    _same(summary["all_physical_checks_valid"], True, "Final physical checks did not pass")
    _same(summary["reference_scope"], "patch_teacher_and_full_reward_optimizer_are_finite_budget_surrogate_references",
          "Reference scope changed")
    _same(training_summary["test_loaded"], False, "Training reports access to held-out data")

    saved = test.arrays("times.npz")
    methods = tuple(saved["methods"].tolist())
    _same(methods, METHODS, "Unexpected predeclared method order")
    _same(tuple(final_selection["methods"]), methods, "Selected/test method order mismatch")
    times = saved["times"]
    expected_count = config["splits"]["test"]
    if (times.shape != (expected_count, len(methods)) or not np.isfinite(times).all()
            or np.any(times <= 0) or len(set(saved["ids"].tolist())) != expected_count):
        raise ValueError("Incomplete or invalid positive held-out convergence times")
    _same(summary["test_count"], expected_count, "Final-test count mismatch")
    _same(summary["physical_check_count"], times.size, "Final physical-check count mismatch")
    ratios = times / times[:, methods.index("patch_teacher"), None]
    for column, method in enumerate(methods):
        _close(summary["methods"][method]["mean_ratio"], ratios[:, column].mean(), "Saved mean time ratio mismatch")
        _close(summary["methods"][method]["median_ratio"], np.median(ratios[:, column]), "Saved median mismatch")
    for index, identifier in enumerate(saved["ids"].tolist()):
        record = test.json(f"records/{identifier}.json")
        _same(record["id"], identifier, "Physical record ID mismatch")
        _close([record["methods"][method]["hitting_time"] for method in methods], times[index],
               "Stored trajectory times disagree with aggregate times")

    seeds = []
    for seed in config["training"]["seeds"]:
        folder = f"seed_{seed}"
        item = {"seed": seed, "history": run.json(folder + "/history.json"),
                "checks": run.json(folder + "/validation_checks.json"),
                "summary": run.json(folder + "/summary.json")}
        expected_epochs = config["training"]["warmup_epochs"] + config["training"]["physics_epochs"]
        if (len(item["history"]) != expected_epochs
                or item["history"][-1]["global_epoch"] != expected_epochs
                or item["checks"][0]["global_epoch"] != 0
                or item["checks"][-1]["global_epoch"] != expected_epochs):
            raise ValueError(f"Incomplete training histories for seed {seed}")
        for row in item["checks"]:
            values = [row["validation_time"]["mean_ratio"], row["training"]["reward_over_teacher_mean"],
                      row["validation_reward"]["reward_over_teacher_mean"]]
            if not np.isfinite(values).all() or min(values) <= 0:
                raise ValueError("Invalid development-time/reward curves")
        seeds.append(item)
    selected_seed = next(item for item in seeds if item["seed"] == selection["seed"])
    selected_row = next(row for row in selected_seed["checks"]
                        if row["global_epoch"] == selection["global_epoch"])
    _close(selected_row["validation_time"]["mean_ratio"], selection["validation_summary"]["mean_ratio"],
           "Selected checkpoint score disagrees with its saved validation row")
    return {"run": run, "test": test, "config": config, "selection": selection,
            "summary": summary, "ratios": ratios, "ids": saved["ids"], "seeds": seeds}


def _style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.titlesize": 12, "axes.labelsize": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "savefig.facecolor": "white"})


def _save(fig, output, stem):
    paths = []
    for extension in ("png", "pdf"):
        path = output / f"{stem}.{extension}"
        fig.savefig(path, dpi=190, facecolor="white")
        paths.append(path)
    plt.close(fig)
    return paths


def plot_heldout(data, output):
    ratios, summary, config = data["ratios"], data["summary"], data["config"]
    fig, (paired, distribution) = plt.subplots(1, 2, figsize=(14.8, 7.6),
                                               gridspec_kw={"width_ratios": [1, 1.52]})
    fig.subplots_adjust(left=.075, right=.97, top=.80, bottom=.22, wspace=.70)
    fig.suptitle("Six-qubit held-out Gibbs initialization", fontsize=17, y=.965)
    fig.text(.5, .912, f"{len(ratios)} fresh Hamiltonians  |  "
             rf"$\beta={config['beta']}$, $\epsilon={config['epsilon']}$  |  one $R_y$ angle per site",
             ha="center", color="#475569", fontsize=11)
    x, y = ratios[:, 1], ratios[:, 0]
    lower, upper = min(x.min(), y.min(), 1.), max(x.max(), y.max(), 1.)
    extent = upper - lower
    margin = max(.035 * max(upper, 1.), extent * .08)
    limits = (max(lower - margin, .001), upper + margin)
    paired.plot(limits, limits, color="#334155", lw=1.2, zorder=1)
    paired.axvline(1, color="#CBD5E1", lw=.9, ls="--", zorder=0)
    paired.axhline(1, color="#CBD5E1", lw=.9, ls="--", zorder=0)
    paired.scatter(x, y, s=33, color=COLORS["nn"], edgecolors="white", linewidth=.4, alpha=.78, zorder=2)
    paired.set(xlim=limits, ylim=limits, xlabel="RBF time / patch-teacher time",
               ylabel="NN time / patch-teacher time", title="A  Paired NN and RBF predictions")
    paired.set_aspect("equal", adjustable="box")
    paired.grid(alpha=.16)
    wins = summary["nn_vs_rbf"]
    paired.text(.04, .97, "Below diagonal: NN faster\n"
                f"NN faster: {wins['first_wins']}   RBF faster: {wins['second_wins']}\n"
                f"Ties: {wins['ties']} (relative tolerance {config['comparison_relative_tie']:g})",
                transform=paired.transAxes, va="top", fontsize=9,
                bbox={"facecolor": "white", "alpha": .86, "edgecolor": "none", "pad": 4})

    positions = np.arange(len(METHODS))
    boxes = distribution.boxplot([ratios[:, index] for index in positions], vert=False,
                                 positions=positions, widths=.47, whis=(0, 100), patch_artist=True,
                                 showfliers=False, medianprops={"color": "#0F172A", "linewidth": 1.45},
                                 whiskerprops={"color": "#64748B", "linewidth": .9},
                                 capprops={"color": "#64748B", "linewidth": .9})
    jitter = np.random.default_rng(1041).uniform(-.12, .12, size=ratios.shape)
    for index, box in enumerate(boxes["boxes"]):
        color = COLORS.get(METHODS[index], "#94A3B8")
        box.set(facecolor=color, alpha=.27, edgecolor=color)
        distribution.scatter(ratios[:, index], positions[index] + jitter[:, index], s=10,
                             color=color, alpha=.54, edgecolors="none", zorder=3)
    distribution.axvline(1, color="#475569", lw=1, ls="--", zorder=0)
    distribution.set_yticks(positions, [LABELS[method] for method in METHODS])
    distribution.invert_yaxis()
    distribution.set_title("B  All predeclared initializations", loc="left")
    distribution.set_xlabel("Actual convergence time / patch-teacher time")
    distribution.grid(axis="x", alpha=.18)
    if ratios.max() / ratios.min() > 6:
        distribution.set_xscale("log")
        distribution.set_xlabel("Actual convergence time / patch-teacher time (log scale)")
        distribution.xaxis.set_major_locator(LogLocator(base=10, subs=(1., 2., 5.)))
        distribution.xaxis.set_major_formatter(ScalarFormatter())
    distribution.tick_params(axis="y", labelsize=9)
    fig.text(.075, .115,
             "Lower time ratios are better; the patch-teacher reference is 1. Each dot is one held-out Hamiltonian. "
             "Boxes show median and quartiles; whiskers span all 64 cases.", fontsize=9, color="#334155")
    fig.text(.075, .078,
             "Patch and full-observable references are best-found results of finite-budget surrogate-score optimization; "
             "neither certifies the minimum convergence time.", fontsize=9, color="#334155")
    fig.text(.075, .041,
             "NN checkpoint and RBF settings were chosen on validation data and frozen before test generation. "
             r"Times use direct GKLS trajectories at trace-distance threshold $\epsilon=0.01$.",
             fontsize=9, color="#334155")
    return _save(fig, output, "heldout_comparison")


def plot_training(data, output):
    config, selection = data["config"], data["selection"]
    warmup = config["training"]["warmup_epochs"]
    first_physics_check = warmup + config["training"]["validation_every"]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.0))
    fig.subplots_adjust(left=.08, right=.97, top=.82, bottom=.23, wspace=.28, hspace=.63)
    fig.suptitle("Development curves and frozen checkpoint selection", fontsize=17, y=.96)
    fig.text(.5, .919, "512 training Hamiltonians  |  64 validation Hamiltonians  |  "
             f"{config['training']['warmup_epochs']} supervised + {config['training']['physics_epochs']} physics epochs",
             ha="center", color="#475569", fontsize=11)
    zoom_time, zoom_reward = [], []
    for index, seed in enumerate(data["seeds"]):
        rows = seed["checks"]
        epochs = np.array([row["global_epoch"] for row in rows])
        time_values = np.array([row["validation_time"]["mean_ratio"] for row in rows])
        validation_reward = np.array([row["validation_reward"]["reward_over_teacher_mean"] for row in rows])
        training_reward = np.array([row["training"]["reward_over_teacher_mean"] for row in rows])
        color = SEED_COLORS[index % len(SEED_COLORS)]
        for row_index in range(2):
            time_mask = epochs >= (warmup if row_index else 0)
            reward_mask = epochs >= (first_physics_check if row_index else 0)
            axes[row_index, 0].plot(epochs[time_mask], time_values[time_mask], "o-", color=color,
                                    ms=4, lw=1.5, label=f"Seed {seed['seed']}")
            axes[row_index, 1].plot(epochs[reward_mask], validation_reward[reward_mask], "o-", color=color, ms=4, lw=1.5)
            axes[row_index, 1].plot(epochs[reward_mask], training_reward[reward_mask], "--", color=color, lw=1.2, alpha=.75)
        zoom_time.extend(time_values[epochs >= warmup])
        zoom_reward.extend(validation_reward[epochs >= first_physics_check])
        zoom_reward.extend(training_reward[epochs >= first_physics_check])
        if seed["seed"] == selection["seed"]:
            selected_index = list(epochs).index(selection["global_epoch"])
            for row_index in range(2):
                for column, values in enumerate((time_values, validation_reward)):
                    if row_index == 1 and epochs[selected_index] < (warmup if column == 0 else first_physics_check):
                        continue
                    axes[row_index, column].scatter([epochs[selected_index]], [values[selected_index]], marker="*", s=190,
                                                    facecolor="#FACC15", edgecolor="#0F172A", linewidth=.9, zorder=7)
    for axis in axes.flat:
        axis.axhline(1, color="#94A3B8", lw=.8, ls="--")
        axis.grid(alpha=.16)
        axis.set_xlabel("Total training epochs (warmup + physics)")
    for axis in axes[0]:
        axis.axvline(warmup, color="#64748B", lw=1, ls=":")
        axis.text(warmup, 1.03, "Physics training begins", fontsize=9, color="#475569",
                  transform=axis.get_xaxis_transform(), ha="left")
    axes[0, 0].set_title("A  Actual validation time: full schedule", loc="left", pad=29)
    axes[0, 1].set_title("B  Observable score: full schedule", loc="left", pad=29)
    axes[1, 0].set_title("C  Actual validation time: post-warmup zoom", loc="left", pad=11)
    axes[1, 1].set_title("D  Observable score: physics-checkpoint zoom", loc="left", pad=11)
    for row_index in range(2):
        axes[row_index, 0].set_ylabel("Mean time / patch-teacher time")
        axes[row_index, 1].set_ylabel(r"Mean $Q_{3/4}(\mathrm{NN})\,/\,Q_{3/4}(\mathrm{patch\ teacher})$")
    axes[0, 0].legend(loc="best", frameon=False, fontsize=9)
    axes[0, 1].legend(handles=[Line2D([], [], color="#475569", marker="o", ms=4, label="Validation"),
                               Line2D([], [], color="#475569", ls="--", label="Training")],
                      loc="best", frameon=False, fontsize=9)
    for axis, values in ((axes[1, 0], zoom_time), (axes[1, 1], zoom_reward)):
        span = max(values) - min(values)
        padding = max(.12 * span, .0003)
        axis.set_ylim(min(values) - padding, max(values) + padding)
        axis.ticklabel_format(axis="y", useOffset=False)
    fig.text(.08, .150,
             f"Star: frozen checkpoint, seed {selection['seed']}, {selection['stage']} epoch {selection['epoch']} "
             f"(total epoch {selection['global_epoch']}); selected by mean actual validation-time ratio.",
             fontsize=9, color="#334155")
    fig.text(.08, .117,
             "These validation data were used for model selection; they are not the held-out test. "
             "Lines join saved evaluation checkpoints and do not imply measurements between them.",
             fontsize=9, color="#334155")
    fig.text(.08, .084,
             r"$Q_{3/4}$ is the cached observable mismatch with dynamic buffer 3 and thermal buffer 4. "
             "Physics updates minimize Q divided by field-state Q; panels B/D use teacher Q for comparison.",
             fontsize=9, color="#334155")
    fig.text(.08, .051,
             f"Zoom C includes the warmup endpoint (total epoch {warmup}); zoom D begins at the first physics checkpoint "
             f"(total epoch {first_physics_check}). Both omit the initial field-state scale.",
             fontsize=9, color="#334155")
    return _save(fig, output, "training_progress")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/patch_nn_n6_v1")
    parser.add_argument("--test", type=Path, default=ROOT / "results/patch_nn_n6_v1")
    parser.add_argument("--output", type=Path, help="Defaults to TEST/figures")
    args = parser.parse_args()
    data = load_results(args.run, args.test)
    output = args.output.resolve() if args.output else data["test"].directory / "figures"
    if output in (data["run"].directory, data["test"].directory):
        raise ValueError("Figures must be written to a separate supplemental directory")
    output.mkdir(parents=True, exist_ok=True)
    _style()
    paths = plot_heldout(data, output) + plot_training(data, output)
    provenance = {"source": "Frozen saved artifacts only; no simulations or model/method reselection",
                  "training_manifest_sha256": sha(data["run"].manifest_path),
                  "final_test_manifest_sha256": sha(data["test"].manifest_path),
                  "plotting_source_sha256": sha(Path(__file__)),
                  "figures_sha256": {path.name: sha(path) for path in paths}}
    (output / "plot_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
