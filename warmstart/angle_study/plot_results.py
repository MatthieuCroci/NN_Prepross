"""Plot a completed continuous-angle stress test from frozen saved JSON only.

    python3 -m warmstart.angle_study.plot_results

No simulators, optimizer calls, candidate reselection, or NPZ replay are used.
The full-system comparator is a finite-budget observable-score optimizer;
neither it nor the patch optimizer certifies minimum convergence time.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SIZE_COLORS = {6: "#2563EB", 8: "#9333EA"}
SIZE_MARKERS = {6: "o", 8: "s"}
FAILURE_COLOR = "#DC2626"


def load_results(input_dir):
    directory = Path(input_dir).resolve()
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing study manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "completed":
        raise ValueError(f"Angle study is incomplete: {manifest.get('status')!r}")
    hashes = manifest.get("artifacts_sha256")
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError("Completed study lacks frozen artifact checksums")

    def read(relative):
        payload = (directory / relative).read_bytes()
        if hashlib.sha256(payload).hexdigest() != hashes.get(relative):
            raise ValueError(f"Missing checksum or modified artifact: {relative}")
        return json.loads(payload)

    config, design, summary = [read(path) for path in ("config.json", "design.json", "summary.json")]
    if (summary.get("all_checks_valid") is not True or summary.get("global_optimum_certified") is not False
            or manifest.get("reference_kind") != "finite_budget_full_system_observable_reward_optimization"):
        raise ValueError("Completed checks or the finite-budget reference scope are missing")
    if len(design) != manifest.get("record_count") or len(design) != sum(config["counts"].values()):
        raise ValueError("Manifest/design/config case counts disagree")
    records = []
    for item in design:
        identifier = item["id"]
        record = read(f"records/{identifier}.json")
        optimization = read(f"records/{identifier}.optimization.json")
        selection = read(f"records/{identifier}.selection.json")
        if (any(record.get(key) != item.get(key) for key in ("id", "n", "parameters"))
                or record.get("all_checks_valid") is not True
                or optimization.get("frozen_before_cross_rewards_and_direct_trajectories") is not True
                or selection.get("frozen_before_direct_trajectories") is not True
                or record["winner_run_indices"] != optimization["winner_run_indices"]
                or record["winner_run_indices"] != selection["winner_run_indices"]
                or record["optimization_sha256"] != hashes[f"records/{identifier}.optimization.json"]
                or record["selection_sha256"] != hashes[f"records/{identifier}.selection.json"]):
            raise ValueError(f"Record or frozen selections are inconsistent: {identifier}")
        runs = record["patch_run_diagnostics"]
        if len(runs) != config["starts"]:
            raise ValueError(f"Incomplete optimizer starts: {identifier}")
        for index, run in enumerate(runs):
            values = [run[name] for name in ("seed_patch_cost", "end_patch_cost", "seed_full_cost", "end_full_cost",
                                            "seed_time", "end_time", "time_over_seed")]
            if not np.isfinite(values).all() or min(values) <= 0:
                raise ValueError("Nonpositive ratios need an explicit graphical treatment; refusing silent clipping")
            if not np.isclose(run["time_over_seed"], run["end_time"] / run["seed_time"], rtol=1e-12, atol=1e-12):
                raise ValueError("Saved endpoint/seed time ratio is inconsistent")
            for name, value in ((f"seed_{index}", run["seed_time"]), (f"patch_end_{index}", run["end_time"])):
                observed = record["trajectories"][record["state_mapping"][name]]["hitting_time"]
                if not np.isclose(value, observed, rtol=1e-12, atol=1e-12):
                    raise ValueError("Saved convergence time disagrees with its validated trajectory")
        selected = record["selected_metrics"]
        patch_index = record["winner_run_indices"]["patch"]
        full_time = record["trajectories"][record["state_mapping"]["full_winner"]]["hitting_time"]
        if (not np.isclose(selected["patch_time"], runs[patch_index]["end_time"], rtol=1e-12, atol=1e-12)
                or not np.isclose(selected["full_reward_winner_time"], full_time, rtol=1e-12, atol=1e-12)
                or not np.isclose(selected["patch_over_full_reward_winner"], selected["patch_time"] / full_time,
                                  rtol=1e-12, atol=1e-12)):
            raise ValueError("Selected-state times disagree with recorded winner indices")
        records.append(record)
    if len({record["id"] for record in records}) != len(records):
        raise ValueError("Duplicate case IDs")
    for n, count in config["counts"].items():
        subset = [record for record in records if record["n"] == int(n)]
        if len(subset) != count or summary["by_n"][n]["instance_count"] != count:
            raise ValueError("Per-size completed case counts disagree")
        for field, aggregate in (("spatial_reward_reversal", "spatial_reward_reversal_count"),
                                 ("patch_reward_time_failure", "patch_reward_time_failure_count")):
            actual = sum(run[field] for record in subset for run in record["patch_run_diagnostics"])
            if actual != summary["by_n"][n][aggregate]:
                raise ValueError("Saved failure counts disagree with individual run flags")
    return {"config": config, "summary": summary, "records": records}


def load_path_analysis(analysis_dir, production_dir, records):
    """Read the frozen offline path analysis without replaying or reselecting."""
    analysis_dir, production_dir = Path(analysis_dir).resolve(), Path(production_dir).resolve()
    manifest = json.loads((analysis_dir / "manifest.json").read_text())
    production_bytes = (production_dir / "manifest.json").read_bytes()
    production_manifest = json.loads(production_bytes)
    if (manifest.get("status") != "completed" or manifest.get("selections_changed") is not False
            or manifest.get("new_physics_evaluations") != 0
            or manifest.get("new_optimization_runs") != 0
            or manifest.get("production_manifest_sha256") != hashlib.sha256(production_bytes).hexdigest()):
        raise ValueError("Path analysis is incomplete or does not match frozen production")
    for name, digest in manifest["consumed_artifacts_sha256"].items():
        if production_manifest["artifacts_sha256"].get(name) != digest:
            raise ValueError("Path analysis consumed different production artifacts")
    def read(name):
        payload = (analysis_dir / name).read_bytes()
        if hashlib.sha256(payload).hexdigest() != manifest["analysis_artifacts_sha256"].get(name):
            raise ValueError(f"Changed or unchecksummed path-analysis artifact: {name}")
        return json.loads(payload)
    cases, summary = read("cases.json"), read("summary.json")
    lookup = {case["id"]: case for case in cases}
    if len(lookup) != len(cases) or set(lookup) != {record["id"] for record in records}:
        raise ValueError("Path-analysis case IDs disagree with production")
    for record in records:
        case = lookup[record["id"]]
        if case["n"] != record["n"] or case["winner_run_indices"] != record["winner_run_indices"]:
            raise ValueError("Path analysis changed the saved winner or chain length")
        if sorted(run["start_index"] for run in case["runs"]) != list(range(len(record["patch_run_diagnostics"]))):
            raise ValueError("Path analysis lacks one or more starts")
        for run in case["runs"]:
            minimum = run["lowest_full_cost_among_patch_incumbents"]
            ratio = minimum["final_over_min_full_cost"]
            if (run.get("diagnostic_only_no_reselection") is not True
                    or run["selected_patch_run"] != (run["start_index"] == record["winner_run_indices"]["patch"])
                    or not np.isfinite(ratio) or ratio < 1 - 1e-12
                    or not np.isclose(ratio, run["final_full_cost"] / minimum["full_cost"], rtol=1e-12, atol=1e-12)):
                raise ValueError("Inconsistent frozen path ratio or selected-run flag")
    return lookup, summary


def render(input_dir, output_dir, analysis_dir=None):
    data = load_results(input_dir)
    config, records, summary = data["config"], data["records"], data["summary"]
    analysis_dir = ROOT / "results/angle_study_analysis_v1" if analysis_dir is None else analysis_dir
    path_cases, path_summary = load_path_analysis(analysis_dir, input_dir, records)
    labels, index_in_size = [], {}
    for record in records:
        n = record["n"]
        index_in_size[n] = index_in_size.get(n, 0) + 1
        labels.append(f"{n}–{index_in_size[n]:02d}")
    run_rows = [(case_index, start_index, record, run)
                for case_index, record in enumerate(records)
                for start_index, run in enumerate(record["patch_run_diagnostics"])]
    path_runs = {(case["id"], run["start_index"]): run for case in path_cases.values() for run in case["runs"]}
    path_excess = np.asarray([100 * (path_runs[record["id"], start_index]["lowest_full_cost_among_patch_incumbents"]
                                    ["final_over_min_full_cost"] - 1)
                              for _, start_index, record, _ in run_rows])
    time_ratio = np.asarray([row[3]["time_over_seed"] for row in run_rows])
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9,
                         "axes.titlesize": 10, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig, axes = plt.subplots(1, 3, figsize=(15.3, 7.0), gridspec_kw={"width_ratios": [1.03, 1., 1.12]})
        fig.subplots_adjust(left=.07, right=.98, top=.80, bottom=.34, wspace=.34)
        absolute, scores, convergence = axes
        positions = np.arange(len(records))
        series = [
            ("Patch-score winner", "#2563EB", "o", -.24,
             [r["selected_metrics"]["patch_time"] for r in records]),
            ("Full-score winner (budgeted)", "#374151", "D", -.08,
             [r["selected_metrics"]["full_reward_winner_time"] for r in records]),
            ("Field aligned", "#0D9488", "s", .08,
             [r["patch_run_diagnostics"][0]["seed_time"] for r in records]),
            ("Interacting mean field", "#D97706", "^", .24,
             [r["patch_run_diagnostics"][1]["seed_time"] for r in records]),
        ]
        all_times = np.concatenate([np.asarray(row[4]) for row in series])
        for label, color, marker, offset, values in series:
            absolute.scatter(values, positions + offset, color=color, marker=marker, s=27, label=label, zorder=3)
        if all_times.max() / all_times.min() > 8:
            absolute.set_xscale("log")
        absolute.set_xlim(all_times.min() * .88, all_times.max() * 1.12)
        absolute.set_yticks(positions, labels)
        absolute.set_ylim(len(records) - .45, -.55)
        absolute.set_ylabel("n – fresh Hamiltonian index")
        absolute.set_xlabel(r"Actual convergence time $t_\epsilon$ (per-site units)")
        absolute.set_title("a  Selected states and simple baselines", loc="left", fontweight="bold")
        absolute.legend(frameon=False, fontsize=7.6, loc="lower left", bbox_to_anchor=(0., 1.12), ncol=2,
                        columnspacing=.7, handletextpad=.35)
        for index in range(1, len(records)):
            if records[index]["n"] != records[index - 1]["n"]:
                absolute.axhline(index - .5, color="#94A3B8", linewidth=.8)
                convergence.axvline(index - .5, color="#94A3B8", linewidth=.8)
        for index, (case_index, start_index, record, run) in enumerate(run_rows):
            selected = start_index == record["winner_run_indices"]["patch"]
            color, marker = SIZE_COLORS[record["n"]], SIZE_MARKERS[record["n"]]
            x = case_index + (start_index - (config["starts"] - 1) / 2) * .065
            scores.scatter(x, path_excess[index], s=27, color=color, marker=marker, alpha=.7, zorder=3)
            convergence.scatter(x, time_ratio[index], s=27, color=color, marker=marker, alpha=.7, zorder=3)
            if run["patch_reward_time_failure"]:
                convergence.scatter(x, time_ratio[index], s=65, facecolor="none", edgecolor=FAILURE_COLOR,
                                    marker="o", linewidth=1.2, zorder=4)
            if selected:
                scores.scatter(x, path_excess[index], marker="*", s=100, color="#111827",
                               edgecolor="white", linewidth=.5, zorder=5)
                convergence.scatter(x, time_ratio[index], marker="*", s=100, color="#111827",
                                    edgecolor="white", linewidth=.5, zorder=5)
        scores.axhline(0, linestyle=":", linewidth=.9, color="#64748B")
        scores.set_xlim(-.6, len(records) - .4)
        scores.set_ylim(-max(.15, path_excess.max() * .035), max(.5, path_excess.max() * 1.30))
        scores.set_xticks(positions, labels, rotation=45, ha="right")
        scores.set_xlabel("n – fresh Hamiltonian index; eight starts each")
        scores.set_ylabel("Final full-score excess (%)\nwithin each patch-best-so-far path")
        scores.set_title("b  Late optimization can worsen the full score", loc="left", fontweight="bold")
        late_count = sum(run["significant_late_reversal_count"] > 0 for run in path_runs.values())
        reversal_text = f"Late reversals occurred on {late_count}/{len(run_rows)} paths"
        scores.text(.025, .95, reversal_text, transform=scores.transAxes, fontsize=8, va="top",
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": .88, "pad": 3})
        scores.legend(handles=[Line2D([], [], marker=SIZE_MARKERS[n], linestyle="none", color=SIZE_COLORS[n], label=f"n={n}")
                               for n in sorted(SIZE_COLORS)]
                              + [Line2D([], [], marker="*", linestyle="none", color="#111827",
                                        markersize=9, label="Selected endpoint")],
                      frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(0., .90), ncol=2)
        threshold = config["flags"]["time_worsening_ratio"]
        convergence.axhline(1, color="#64748B", linewidth=.8)
        convergence.axhline(threshold, color=FAILURE_COLOR, linestyle="--", linewidth=.9)
        if time_ratio.max() / time_ratio.min() > 8:
            convergence.set_yscale("log")
        convergence.set_ylim(min(1., time_ratio.min()) * .9, max(threshold, time_ratio.max()) * 1.2)
        convergence.set_xlim(-.6, len(records) - .4)
        convergence.set_xticks(positions, labels, rotation=45, ha="right")
        convergence.set_xlabel("n – fresh Hamiltonian index; eight starts each")
        convergence.set_ylabel("Actual endpoint time / its own seed time")
        convergence.set_title("c  Actual-time stress test of every patch run", loc="left", fontweight="bold")
        convergence.legend(handles=[Line2D([], [], marker="*", markersize=9, color="#111827", linestyle="none",
                                          label="Patch-score-selected endpoint"),
                                    Line2D([], [], marker="o", color=FAILURE_COLOR, markerfacecolor="none",
                                          linestyle="none", label="Score lower, time >1.05× seed")],
                           frameon=False, fontsize=7.5, loc="upper left")
        for axis in axes:
            axis.grid(color="#CBD5E1", linewidth=.6, alpha=.6)
            axis.set_axisbelow(True)
            axis.spines[["top", "right"]].set_visible(False)
        fig.suptitle("Continuous-angle stress test of the buffered-observable score", y=.975,
                     fontsize=15, fontweight="bold")
        fig.text(.5, .93, f"Dynamics buffer {config['dynamics_buffer']} / thermal buffer {config['thermal_buffer']} · "
                 f"β={config['beta']:g} · τ={config['tau']:g} · ε={config['epsilon']:g} · "
                 f"{len(records)} fresh Hamiltonians · {config['starts']} starts × ≤{config['optimizer']['max_evaluations']} gradient queries",
                 ha="center", fontsize=10, color="#475569")
        failures = [f"n={n}: {summary['by_n'][n]['patch_reward_time_failure_count']}/{summary['by_n'][n]['patch_run_count']}"
                    for n in config["counts"]]
        fig.text(.07, .205,
                 "Panel b shows 100×[final full score / lowest full score among that path's patch-best-so-far states − 1]. This is an offline diagnostic, not a new selection rule.\n"
                 "Panel c: the red dashed line is 1.05× the seed time. Score-down/time-up failures: " + "; ".join(failures) + ".",
                 fontsize=8.5, color="#475569", linespacing=1.6)
        fig.text(.07, .13,
                 "Both optimizers choose their own lowest-score visited state, within a fixed budget; actual times and cross-scores are evaluated only after those choices are frozen.\n"
                 "The full-system observable-score comparator is not a time optimizer or certified optimum. Intermediate path states in panel b do not receive actual-time validation.",
                 fontsize=8.5, color="#475569", linespacing=1.6)
        fig.text(.07, .055,
                 "All eight patch endpoints and their seeds receive direct dynamical checks. Starts from the same Hamiltonian are correlated; the displayed runs are not independent samples.\n"
                 "These are continuous-angle stress tests at n=6 and n=8, not guarantees for larger systems. No neural network was trained in this study.",
                 fontsize=8, color="#64748B", linespacing=1.6)
        output = Path(output_dir).resolve()
        output.mkdir(parents=True, exist_ok=True)
        png, pdf = output / "angle_stress_test.png", output / "angle_stress_test.pdf"
        fig.savefig(png, dpi=230, bbox_inches="tight", pad_inches=.15)
        fig.savefig(pdf, bbox_inches="tight", pad_inches=.15)
        plt.close(fig)
    return png, pdf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "results/angle_study_v1")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/angle_study_v1/figures")
    parser.add_argument("--analysis-dir", type=Path, default=ROOT / "results/angle_study_analysis_v1")
    args = parser.parse_args()
    for path in render(args.input_dir, args.output_dir, args.analysis_dir):
        print(path)


if __name__ == "__main__":
    main()
