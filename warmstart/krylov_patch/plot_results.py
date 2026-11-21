"""Plot frozen Krylov/thermal-patch results; no simulation or method selection.

    python3 -m warmstart.krylov_patch.plot_results

Reads completed, checksummed saved JSON only. All declared methods retain their
original order. Supplemental results, if supplied, are rendered separately.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
COLORS = {1: "#2563EB", 2: "#9333EA", 3: "#D97706"}


def _frozen_reader(input_dir):
    directory = Path(input_dir).resolve()
    path = directory / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"Study manifest unavailable: {path}")
    manifest = json.loads(path.read_text())
    if manifest.get("status") != "completed":
        raise ValueError(f"Study is incomplete: {manifest.get('status')!r}")
    hashes = manifest.get("artifacts_sha256")
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError("Completed study lacks frozen artifact checksums")

    def read(relative):
        payload = (directory / relative).read_bytes()
        if hashlib.sha256(payload).hexdigest() != hashes.get(relative):
            raise ValueError(f"Missing checksum or changed artifact: {relative}")
        return json.loads(payload)
    return directory, manifest, read


def load_main(input_dir):
    directory, manifest, read = _frozen_reader(input_dir)
    config, design, summary = [read(name) for name in ("config.json", "design.json", "summary.json")]
    if (config.get("schema_version") != 1 or manifest.get("predeclared_before_production") is not True
            or manifest.get("model_selection") is not False
            or summary.get("all_physics_checks_passed") is not True):
        raise ValueError("Expected a checked, predeclared study with no post-results selection")
    records = [read(str(path.relative_to(directory))) for path in sorted((directory / "records").glob("*.json"))]
    if len(records) != manifest.get("record_count") or len(records) != len(design):
        raise ValueError("Completed record counts disagree with manifest/design")
    lookup = {row["id"]: row for row in records}
    if len(lookup) != len(records) or set(lookup) != {row["id"] for row in design}:
        raise ValueError("Case IDs disagree with design or are duplicated")
    for item in design:
        row = lookup[item["id"]]
        if any(row.get(key) != item.get(key) for key in ("n", "scope", "parameters")):
            raise ValueError(f"Case disagrees with frozen design: {item['id']}")
        if row.get("all_physics_checks_passed") is not True:
            raise ValueError(f"Missing physical checks: {row['id']}")
    methods = config["methods"]
    if not methods or len({method["name"] for method in methods}) != len(methods):
        raise ValueError("Methods must be distinct and predeclared")
    sizes = sorted(int(n) for n in config["exact_counts"])
    for n in sizes:
        subset = [row for row in records if row["n"] == n]
        if len(subset) != config["exact_counts"][str(n)] or summary["exact"][str(n)]["instance_count"] != len(subset):
            raise ValueError(f"Incomplete exact-reference cases at n={n}")
        for row in subset:
            if row["scope"] != "exact_audit" or row.get("exact_reference_available") is not True:
                raise ValueError("Accuracy case has no exact reference")
            for dynamics in row["dynamics"].values():
                if (dynamics["spectral_agreement"].get("valid") is not True
                        or dynamics["costs"].get("all_krylov_converged") is not True):
                    raise ValueError("Krylov convergence or same-patch spectral agreement failed")
            for method in methods:
                metric = row["methods"][method["name"]]["variants"]["deployable"]
                ratio = metric["true_time_over_exact_reward_winner"]
                if (not np.isfinite(ratio) or ratio <= 0 or not np.isclose(
                        ratio, metric["selected_true_time"] / row["truth"]["exact_reward_winner_time"], rtol=1e-12, atol=1e-12)):
                    raise ValueError("Saved true-time ratio is invalid or inconsistent")
                if metric["spearman"] is None or not np.isfinite(metric["spearman"]):
                    raise ValueError("Unresolved correlation requires explicit plot treatment")
        for method in methods:
            name = method["name"]
            aggregate = summary["exact"][str(n)]["methods"][name]["variants"]["deployable"]
            for metric in ("spearman", "true_time_over_exact_reward_winner"):
                values = [row["methods"][name]["variants"]["deployable"][metric] for row in subset]
                if (not np.isclose(aggregate[metric]["mean"], np.mean(values), rtol=1e-12, atol=1e-12)
                        or not np.isclose(aggregate[metric]["max"], np.max(values), rtol=1e-12, atol=1e-12)):
                    raise ValueError("Saved aggregate disagrees with individual records")
    scaling = sorted([row for row in records if row["scope"] == "scaling_only"], key=lambda row: row["n"])
    if [row["n"] for row in scaling] != config["scaling_sizes"]:
        raise ValueError("Scaling measurements are incomplete")
    for row in scaling:
        if row.get("accuracy_claim") is not False or row.get("exact_reference_available") is not False:
            raise ValueError("Scaling-only cases cannot assert unmeasured accuracy")
        if not all(value["costs"].get("all_krylov_converged") is True for value in row["dynamics"].values()):
            raise ValueError("A large-chain Krylov solve did not converge")
    return {"config": config, "summary": summary, "records": records, "sizes": sizes,
            "methods": methods, "scaling": scaling}


def _setup(cost):
    value = cost["standalone_build_seconds"] + cost["precompute_seconds"]
    if not np.isfinite(value) or value <= 0:
        raise ValueError("Setup timings must be positive and finite")
    return value


def _heatmap(axis, values, row_labels, columns, title, norm=None, cmap="Blues", texts=None):
    if norm is None:
        lower = max(-1., np.floor(np.min(values) * 20) / 20)
        image = axis.imshow(values, cmap=cmap, vmin=lower, vmax=1., aspect="auto")
    else:
        image = axis.imshow(values, cmap=cmap, norm=norm, aspect="auto")
    axis.set_xticks(range(len(columns)), columns)
    axis.set_yticks(range(len(row_labels)), row_labels)
    axis.tick_params(length=0)
    axis.set_title(title, loc="left", fontweight="bold", pad=12)
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            color = image.cmap(image.norm(values[row, column]))
            luminance = .2126 * color[0] + .7152 * color[1] + .0722 * color[2]
            text = f"{values[row, column]:.3f}" if texts is None else texts[row][column]
            axis.text(column, row, text, ha="center", va="center", fontsize=8.5,
                      color="white" if luminance < .48 else "#172033")
    axis.set_xticks(np.arange(-.5, len(columns), 1), minor=True)
    axis.set_yticks(np.arange(-.5, len(row_labels), 1), minor=True)
    axis.grid(which="minor", color="white", linewidth=1.4)
    axis.tick_params(which="minor", length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)
    return image


def render_main(input_dir, output_dir):
    data = load_main(input_dir)
    config, summary, sizes, methods = [data[key] for key in ("config", "summary", "sizes", "methods")]
    correlation, ratio, worst = [], [], []
    for method in methods:
        rows = [summary["exact"][str(n)]["methods"][method["name"]]["variants"]["deployable"] for n in sizes]
        correlation.append([row["spearman"]["mean"] for row in rows])
        ratio.append([row["true_time_over_exact_reward_winner"]["mean"] for row in rows])
        worst.append([row["true_time_over_exact_reward_winner"]["max"] for row in rows])
    correlation, ratio, worst = map(np.asarray, (correlation, ratio, worst))
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.labelsize": 9, "axes.titlesize": 10, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.1))
        fig.subplots_adjust(left=.19, right=.97, bottom=.22, top=.87, wspace=.36, hspace=.40)
        ranks, times, costs, scaling = axes.ravel()
        labels = [f"Dynamics {m['dynamics_buffer']} · thermal {m['thermal_buffer']}" for m in methods]
        columns = [f"n={n} ({config['exact_counts'][str(n)]} cases)" for n in sizes]
        _heatmap(ranks, correlation, labels, columns, "a  Mean ranking correlation", cmap="Blues")
        annotations = [[f"{mean:.2f}\n({maximum:.2f})" for mean, maximum in zip(mean_row, worst_row)]
                       for mean_row, worst_row in zip(ratio, worst)]
        _heatmap(times, ratio, [""] * len(methods), columns,
                 "b  Mean time ratio (worst case in parentheses)",
                 norm=LogNorm(vmin=min(1., float(ratio.min())), vmax=max(1.01, float(ratio.max()))),
                 cmap="YlOrRd", texts=annotations)
        for label, method in zip(ranks.get_yticklabels(), methods):
            label.set_color(COLORS[method["dynamics_buffer"]])
        for index in range(1, len(methods)):
            if methods[index]["dynamics_buffer"] != methods[index - 1]["dynamics_buffer"]:
                ranks.axhline(index - .5, color="#475569", linewidth=1.2)
                times.axhline(index - .5, color="#475569", linewidth=1.2)
        exact = [row for row in data["records"] if row["scope"] == "exact_audit"]
        markers = dict(zip(sizes, ("o", "^", "s")))
        all_costs = []
        for record in exact:
            for buffer, entry in record["dynamics"].items():
                spectral, krylov = _setup(entry["spectral_reference_costs"]), _setup(entry["costs"])
                costs.scatter(spectral, krylov, color=COLORS[int(buffer)], marker=markers[record["n"]],
                              s=27, alpha=.72, edgecolor="white", linewidth=.35)
                all_costs.extend((spectral, krylov))
        limits = (min(all_costs) * .7, max(all_costs) * 1.3)
        costs.plot(limits, limits, linestyle="--", color="#64748B", linewidth=.9)
        costs.set_xscale("log"); costs.set_yscale("log")
        costs.set_xlim(limits)
        costs.set_ylim(min(all_costs) * .7, max(_setup(entry["costs"]) for row in exact for entry in row["dynamics"].values()) * 1.6)
        costs.set_xlabel("Dense spectral setup (seconds)")
        costs.set_ylabel("Matrix-free Krylov setup (seconds)")
        costs.set_title("c  Paired costs for identical dynamics patches", loc="left", fontweight="bold")
        handles = [Line2D([], [], color=COLORS[b], marker="o", linestyle="none", label=f"Dynamics buffer {b}")
                   for b in sorted({m["dynamics_buffer"] for m in methods})]
        handles += [Line2D([], [], color="#64748B", marker=markers[n], linestyle="none", label=f"n={n}") for n in sizes]
        costs.legend(handles=handles, frameon=False, fontsize=7.5, ncol=2, loc="upper left", columnspacing=.9)
        bd, bt = config["scaling_method"]["dynamics_buffer"], config["scaling_method"]["thermal_buffer"]
        dynamic_cost, thermal_cost, query_ms = [], [], []
        for row in data["scaling"]:
            dynamic = row["dynamics"][str(bd)]["costs"]
            thermal = row["thermal"][str(bt)]["costs"]
            dynamic_cost.append(_setup(dynamic))
            thermal_cost.append(thermal["construction_seconds"])
            query_ms.append(1000 * dynamic["query_seconds"])
        dynamic_cost, thermal_cost = np.asarray(dynamic_cost), np.asarray(thermal_cost)
        x = np.arange(len(data["scaling"]))
        scaling.bar(x, dynamic_cost, .58, color=COLORS[bd], label=f"Dynamics setup (buffer {bd})")
        scaling.bar(x, thermal_cost, .58, bottom=dynamic_cost, color="#0D9488", label=f"Thermal targets (buffer {bt})")
        maximum = float(np.max(dynamic_cost + thermal_cost))
        for index, total, query_time in zip(x, dynamic_cost + thermal_cost, query_ms):
            scaling.text(index, total + .025 * maximum, f"{total:.2f} s\nquery {query_time:.1f} ms",
                         ha="center", va="bottom", fontsize=8)
        scaling.set_ylim(0, maximum * 1.32)
        scaling.set_xticks(x, [f"n={row['n']}" for row in data["scaling"]])
        scaling.set_ylabel("Setup time (seconds)")
        scaling.set_title("d  Larger chains: separate resource costs", loc="left", fontweight="bold")
        scaling.legend(frameon=False, fontsize=8, loc="upper left")
        scaling.set_xlabel("One Hamiltonian per size; accuracy untested")
        for axis in (costs, scaling):
            axis.grid(color="#CBD5E1", linewidth=.6, alpha=.65)
            axis.set_axisbelow(True)
            axis.spines[["top", "right"]].set_visible(False)
        fig.suptitle("Independent thermal buffers and matrix-free Krylov dynamics", y=.976,
                     fontsize=15, fontweight="bold")
        fig.text(.5, .935, f"β={config['beta']:g} · per-site time τ={config['tau']:g} · "
                 f"{len(exact)} exact-reference cases · 128 fixed preparations per case · ε={config['epsilon']:g}",
                 ha="center", color="#475569", fontsize=10)
        fig.text(.19, .155,
                 "Rows are all predeclared buffer pairs, in protocol order. Panel a reports Spearman correlation with the exact local-observable score.\n"
                 "Panel b divides the selected state's true convergence time by that of the exact-score winner in the same fixed pool; lower is better.",
                 fontsize=8.5, color="#475569", linespacing=1.6)
        fig.text(.19, .09,
                 "Panel c compares standalone interval builds plus observable precomputation; points below the dashed diagonal favor Krylov.\n"
                 "Panel d reports dynamics setup and independently buffered thermal targets; labelled query times cover 128 preparations and exclude setup.",
                 fontsize=8.5, color="#475569", linespacing=1.6)
        coverage = []
        for n in sizes:
            row = next(record for record in exact if record["n"] == n)
            dynamic_fraction = row["dynamics"]["3"]["costs"]["full_chain_observable_fraction"]
            thermal_fraction = row["thermal"]["4"]["costs"]["full_chain_observable_fraction"]
            coverage.append(f"n={n}: {100 * dynamic_fraction:.0f}% / {100 * thermal_fraction:.0f}%")
        fig.text(.19, .035,
                 "Full-chain observable coverage (dynamics 3 / thermal 4): " + " · ".join(coverage) + ". Large buffers can cover most of a small chain.\n"
                 "No methods were selected after seeing results. Exact-target substitutions are excluded; fixed-pool observations do not establish large-n accuracy.",
                 fontsize=8, color="#64748B", linespacing=1.6)
        output = Path(output_dir).resolve()
        output.mkdir(parents=True, exist_ok=True)
        png, pdf = output / "krylov_thermal_comparison.png", output / "krylov_thermal_comparison.pdf"
        fig.savefig(png, dpi=230, bbox_inches="tight", pad_inches=.15)
        fig.savefig(pdf, bbox_inches="tight", pad_inches=.15)
        plt.close(fig)
    return png, pdf


def load_supplement(input_dir):
    directory, manifest, read = _frozen_reader(input_dir)
    config, design, summary = [read(name) for name in ("config.json", "design.json", "summary.json")]
    if (summary.get("all_checks_valid") is not True or summary.get("best_pool_hitting_time_available") is not False
            or manifest.get("selection_uses_direct_trajectories") is not False):
        raise ValueError("Supplemental reference/selection checks are incomplete")
    if len(design) != config["count"] or summary["record_count"] != len(design):
        raise ValueError("Incomplete supplemental design")
    records = []
    for item in design:
        row = read(f"records/{item['id']}.json")
        selection = read(f"records/{item['id']}.selection.json")
        if (row["id"] != item["id"] or row["parameters"] != item["parameters"]
                or row.get("all_checks_valid") is not True or row["n"] != config["n"]
                or row.get("best_pool_hitting_time_available") is not False
                or row["selection"] != selection
                or selection.get("frozen_before_any_direct_trajectory") is not True):
            raise ValueError("Supplemental case or frozen selection is inconsistent")
        if row["full_costs"].get("all_krylov_converged") is not True:
            raise ValueError("Full-chain Krylov reference did not converge")
        for bd, bt in config["methods"]:
            name = f"d{bd}_t{bt}"
            method = row["methods"][name]
            ratio = method["true_time_over_full_reward_winner"]
            trajectory = row["trajectories"][str(selection["selected_indices"][name])]
            if (not np.isfinite(ratio) or ratio <= 0
                    or not np.isclose(ratio, method["selected_true_time"] / row["full_reward_winner_true_time"], rtol=1e-12, atol=1e-12)
                    or not np.isclose(method["selected_true_time"], trajectory["hitting_time"], rtol=1e-12, atol=1e-12)
                    or not np.isfinite(method["ranking"]["spearman"])):
                raise ValueError("Supplemental time or ranking metric is inconsistent")
        records.append(row)
    for bd, bt in config["methods"]:
        name = f"d{bd}_t{bt}"
        values = [row["methods"][name]["true_time_over_full_reward_winner"] for row in records]
        if not np.isclose(summary["methods"][name]["true_time_over_full_reward_winner"]["mean"], np.mean(values), rtol=1e-12, atol=1e-12):
            raise ValueError("Supplemental aggregate disagrees with individual records")
    scaling = read("records/n20_d3_t4_cost.json")
    if (scaling != summary["scaling"] or scaling.get("accuracy_claim") is not False
            or scaling.get("no_direct_trajectories") is not True
            or scaling.get("exact_reference_available") is not False
            or scaling["dynamics"].get("all_krylov_converged") is not True):
        raise ValueError("Supplemental scaling record is inconsistent")
    return {"config": config, "summary": summary, "records": records, "scaling": scaling}


def render_supplement(input_dir, output_dir):
    data = load_supplement(input_dir)
    config, records, scaling_record = data["config"], data["records"], data["scaling"]
    labels, correlation, ratios = [], [], []
    for bd, bt in config["methods"]:
        name = f"d{bd}_t{bt}"
        labels.append(f"Dynamics {bd} · thermal {bt}")
        correlation.append([row["methods"][name]["ranking"]["spearman"] for row in records])
        ratios.append([row["methods"][name]["true_time_over_full_reward_winner"] for row in records])
    correlation, ratios = np.asarray(correlation), np.asarray(ratios)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.labelsize": 9, "axes.titlesize": 10,
                         "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig, axes = plt.subplots(1, 3, figsize=(14.3, 5.9), gridspec_kw={"width_ratios": [1., 1., 1.2]})
        fig.subplots_adjust(left=.17, right=.975, top=.79, bottom=.34, wspace=.40)
        columns = [f"Case {i + 1}\n{row['id']}" for i, row in enumerate(records)]
        _heatmap(axes[0], correlation, labels, columns, "a  Ranking correlation", cmap="Blues")
        text = [[f"{value:.3f}" for value in row] for row in ratios]
        _heatmap(axes[1], ratios, [""] * len(labels), columns, "b  Convergence-time ratio",
                 norm=LogNorm(vmin=min(1., float(ratios.min())), vmax=max(1.01, float(ratios.max()))),
                 cmap="YlOrRd", texts=text)
        for label, (bd, _) in zip(axes[0].get_yticklabels(), config["methods"]):
            label.set_color(COLORS[bd])
        dynamic = [scaling_record["paired_main_d2_dynamics"], scaling_record["dynamics"]]
        thermal = [scaling_record["paired_main_t4_thermal"], scaling_record["thermal"]]
        dynamics_setup = np.asarray([_setup(row) for row in dynamic])
        thermal_setup = np.asarray([row["construction_seconds"] for row in thermal])
        x = np.arange(2)
        axes[2].bar(x, dynamics_setup, .56, color=[COLORS[2], COLORS[3]])
        axes[2].bar(x, thermal_setup, .56, bottom=dynamics_setup, color="#0D9488")
        maximum = float(np.max(dynamics_setup + thermal_setup))
        for index, total, cost in zip(x, dynamics_setup + thermal_setup, dynamic):
            axes[2].text(index, total + maximum * .025,
                         f"{total:.2f} s\nquery {1000 * cost['query_seconds']:.1f} ms\n"
                         f"operators {cost['operator_array_bytes'] / 2 ** 20:.1f} MiB",
                         ha="center", va="bottom", fontsize=8)
        axes[2].set_ylim(0, maximum * 1.38)
        axes[2].set_xticks(x, ["Dynamics 2\nthermal 4", "Dynamics 3\nthermal 4"])
        axes[2].set_ylabel("Setup time (seconds)")
        axes[2].set_title("c  Same n=20 Hamiltonian: cost only", loc="left", fontweight="bold")
        axes[2].legend(handles=[Line2D([], [], linewidth=7, color=COLORS[2], label="Dynamics buffer 2"),
                               Line2D([], [], linewidth=7, color=COLORS[3], label="Dynamics buffer 3"),
                               Line2D([], [], linewidth=7, color="#0D9488", label="Thermal target")],
                       frameon=False, fontsize=8, loc="upper left")
        axes[2].grid(axis="y", color="#CBD5E1", linewidth=.6, alpha=.65)
        axes[2].set_axisbelow(True)
        axes[2].spines[["top", "right"]].set_visible(False)
        fig.suptitle("Two supplemental eight-site checks and a paired cost measurement", y=.97,
                     fontsize=14, fontweight="bold")
        fig.text(.5, .90, f"β={config['beta']:g} · per-site time τ={config['tau']:g} · "
                 "full-chain matrix-free numerical reference · frozen score winners checked by direct trajectories",
                 ha="center", fontsize=9, color="#475569")
        fig.text(.17, .23,
                 "Panels a–b show the two cases individually. Each time ratio uses the full-chain score winner as denominator, not the fastest state in the pool.\n"
                 "Direct trajectories validate only the frozen method winners, the full-score winner, and the field-aligned baseline; the full pool's best hitting time is unknown.",
                 fontsize=8.5, color="#475569", linespacing=1.6)
        coverages = []
        for bd in (2, 3):
            value = records[0]["dynamics"][str(bd)]["full_chain_observable_fraction"]
            coverages.append(f"dynamics {bd}: {100 * value:.0f}%")
        target_fraction = records[0]["thermal"]["4"]["full_chain_observable_fraction"]
        fig.text(.17, .145,
                 "Full-chain patch coverage at n=8: " + " · ".join(coverages) + f" · thermal 4: {100 * target_fraction:.0f}%.\n"
                 "Panel c reuses the same n=20 Hamiltonian and candidate pool. It measures computational cost; its approximation accuracy was not tested.",
                 fontsize=8.5, color="#475569", linespacing=1.6)
        fig.text(.17, .065,
                 "Two supplemental cases do not establish domain-wide or large-n accuracy. The four displayed deployable methods were frozen before trajectory checks; oracle methods are excluded.\n"
                 "Krylov convergence controls numerical evolution within a patch; it does not certify the spatial truncation or thermal-target error.",
                 fontsize=8, color="#64748B", linespacing=1.6)
        output = Path(output_dir).resolve()
        output.mkdir(parents=True, exist_ok=True)
        png, pdf = output / "krylov_n8_supplement.png", output / "krylov_n8_supplement.pdf"
        fig.savefig(png, dpi=230, bbox_inches="tight", pad_inches=.15)
        fig.savefig(pdf, bbox_inches="tight", pad_inches=.15)
        plt.close(fig)
    return png, pdf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "results/krylov_patch_v1")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/krylov_patch_v1/figures")
    parser.add_argument("--supplement-dir", type=Path,
                        help="Optional completed n=8 supplemental study; rendered as a separate figure")
    parser.add_argument("--supplement-output-dir", type=Path,
                        help="Defaults to the supplemental study's figures/ directory")
    args = parser.parse_args()
    for path in render_main(args.input_dir, args.output_dir):
        print(path)
    if args.supplement_dir is not None:
        destination = args.supplement_output_dir or args.supplement_dir / "figures"
        for path in render_supplement(args.supplement_dir, destination):
            print(path)


if __name__ == "__main__":
    main()
