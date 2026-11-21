"""Independent arithmetic, provenance, and representative GKLS replay audits.

Audits completed runs only, creates one new JSON, and never changes choices.
Independent formulas/replays are shared with the previous patch auditor.
"""
from __future__ import annotations
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"
import argparse
import json
from pathlib import Path
import time
import numpy as np
from ..patch_study.audit_results import (canonical, close, comparison, digest, distribution,
                                        nested_comparison, read, replay_n4,
                                        replay_without_liouvillian, require)

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = ("deployable", "exact_target_diagnostic", "exact_features_diagnostic")


def check_hashes(folder):
    manifest = read(folder / "manifest.json")
    require(manifest["status"] == "completed", "Completed run required")
    config, design = read(folder / "config.json"), read(folder / "design.json")
    require(canonical(config) == manifest["config_sha256"], "Config hash")
    require(canonical(design) == manifest["design_sha256"], "Design hash")
    for name, expected in manifest["source_fingerprints"].items():
        require(digest(ROOT / name) == expected, f"Source unchanged: {name}")
    for name, expected in manifest["artifacts_sha256"].items():
        require(digest(folder / name) == expected, f"Artifact unchanged: {name}")
    return manifest, config, design


def load_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name].copy() for name in archive.files}


def geometry(costs, n, buffer):
    supports = [[site] for site in range(n) for _ in range(3)] + [
        [site, site + 1] for site in range(n - 1) for _ in range(9)]
    intervals = [(0, n - 1) if buffer is None else
                 (max(0, min(support) - buffer), min(n - 1, max(support) + buffer)) for support in supports]
    unique = sorted(set(intervals))
    require([tuple(row["interval"]) for row in costs["intervals"]] == unique, "Patch intervals")
    require(costs["patch_sizes"] == [b - a + 1 for a, b in unique], "Patch sizes")
    require(costs["observable_count"] == len(supports), "All single/pair observables")
    close(costs["full_chain_observable_fraction"], intervals.count((0, n - 1)) / len(intervals), "Full-chain fraction")
    return intervals


def krylov_checks(costs, n, buffer, config):
    intervals = geometry(costs, n, buffer)
    require(costs["matrix_free"] and not costs["full_liouvillian_constructed"], "Matrix-free scope")
    require(costs["rate_normalization"] == config["rate_normalization"], "Rate normalization")
    require(costs["all_krylov_converged"], "All Lanczos actions converged")
    require(costs["krylov_options"] == config["krylov"], "Fixed Krylov options")
    require(len(costs["krylov"]) == len(intervals), "One convergence record per observable")
    bounds = np.empty(len(intervals))
    for row in costs["krylov"]:
        index = row["observable_index"]
        require(tuple(row["interval"]) == intervals[index], "Observable patch match")
        m = row["interval"][1] - row["interval"][0] + 1
        tolerance = config["krylov"]["atol"] + config["krylov"]["rtol"] * 2 ** (m / 2)
        close(row["physical_tolerance"], tolerance, "Physical Hilbert-Schmidt tolerance", atol=1e-16)
        require(row["converged"] and row["iterations"] <= config["krylov"]["max_basis"], "Converged within cap")
        require(0 <= row["physical_error_bound_estimate"] <= tolerance, "Weighted residual estimate")
        require(row["terminal_beta"] >= 0 and row["residual_integral"] >= 0 and row["recurrence_defect_frobenius"] >= 0,
                "Nonnegative residual-bound ingredients")
        if not row["exact_breakdown_within_roundoff"]:
            require(row["successive_difference"] is not None and row["successive_difference"] <= tolerance,
                    "Successive physical approximants")
        require(row["checks"][-1]["basis_size"] == row["iterations"], "Terminal convergence check")
        bounds[index] = row["physical_error_bound_estimate"]
    close(costs["max_physical_error_bound_estimate"], bounds.max(), "Maximum residual estimate", atol=1e-16)
    return bounds


def verify_aggregate(rows, saved, name, config):
    for variant in VARIANTS:
        values = [row["methods"][name]["variants"][variant] for row in rows]
        metrics = saved["variants"][variant]
        for key in ("top_overlap", "selected_exact_reward_excess", "true_time_over_exact_reward_winner", "true_time_over_best_pool"):
            nested_comparison(metrics[key], distribution([v[key] for v in values]), f"Aggregate/{key}")
        for key in ("spearman", "kendall", "selected_exact_reward_ratio", "pairwise_inversion_fraction"):
            resolved = [v[key] for v in values if v[key] is not None]
            require(metrics[key + "_resolved_count"] == len(resolved), "Resolved metric count")
            if resolved:
                nested_comparison(metrics[key], distribution(resolved), f"Aggregate/{key}")
            else:
                require(metrics[key] is None, "Unresolved metric remains null")
        close(metrics["within_five_percent_exact_reward_fraction"],
              np.mean([v["within_five_percent_exact_reward"] for v in values]), "Near-best fraction")
    values = [row["methods"][name]["variants"]["deployable"] for row in rows]
    limits = config["gates"]
    gates = {"mean_spearman": all(v["spearman"] is not None for v in values)
             and np.mean([v["spearman"] for v in values]) >= limits["mean_spearman_min"],
             "mean_top_overlap": np.mean([v["top_overlap"] for v in values]) >= limits["mean_top_overlap_min"],
             "mean_true_time_ratio": np.mean([v["true_time_over_exact_reward_winner"] for v in values]) <= limits["mean_true_time_ratio_max"],
             "worst_true_time_ratio": max(v["true_time_over_exact_reward_winner"] for v in values) <= limits["worst_true_time_ratio_max"]}
    gates = {key: bool(value) for key, value in gates.items()}
    require(saved["gate_conditions"] == gates and saved["all_gates_pass"] == all(gates.values()), "Frozen empirical gates")


def audit_main(folder):
    manifest, config, design = check_hashes(folder)
    summary = read(folder / "summary.json")
    records, archives, sets = [], {}, 0
    max_agreement, max_bound_excess, max_score_error = 0., 0., 0.
    for item in design:
        row = read(folder / "records" / f"{item['id']}.json")
        arrays = load_arrays(folder / "records" / f"{item['id']}.npz")
        require(all(row[key] == item[key] for key in item), "Design/record agreement")
        n = item["n"]
        require(arrays["theta"].shape == (128, n), "Fixed candidate count")
        close(row["old_total_rate_time_equivalent"], n * config["tau"], "Time normalization")
        for key, dynamic in row["dynamics"].items():
            bounds = krylov_checks(dynamic["costs"], n, int(key), config)
            if item["scope"] == "exact_audit":
                difference = np.abs(arrays[f"features_d{key}"] - arrays[f"spectral_features_d{key}"])
                max_agreement = max(max_agreement, float(difference.max()))
                max_bound_excess = max(max_bound_excess, float(np.max(difference - bounds[None, :])))
                require(np.max(difference - bounds[None, :]) < 1e-10, "Same-patch error within estimate plus roundoff slack")
                close(dynamic["spectral_agreement"]["features_max_abs"], difference.max(), "Stored spectral agreement")
                close(arrays[f"dynamic_patch_target_d{key}"], arrays[f"spectral_target_d{key}"], "Dynamic patch target")
        for key, thermal in row["thermal"].items():
            geometry(thermal["costs"], n, int(key))
            require(thermal["costs"]["thermal_only"] and not thermal["costs"]["full_liouvillian_constructed"], "Independent static target")
            if f"spectral_target_d{key}" in arrays:
                close(arrays[f"target_t{key}"], arrays[f"spectral_target_d{key}"], "Same-buffer thermal target")
        if item["scope"] == "scaling_only":
            require(not row["accuracy_claim"] and not row["exact_reference_available"], "No large-chain accuracy claim")
            require("true_times" not in arrays and "exact_reward" not in arrays, "No hidden large-chain reference")
        else:
            require(np.isfinite(arrays["true_times"]).all() and np.all(arrays["true_times"] > 0), "Finite positive truth")
            reference = np.mean((arrays["exact_features"] - arrays["exact_target"]) ** 2, axis=1)
            close(arrays["exact_reward"], reference, "Full-system reward")
        for name, method in row["methods"].items():
            bd, bt = method["dynamics_buffer"], method["thermal_buffer"]
            features, target = arrays[f"features_d{bd}"], arrays[f"target_t{bt}"]
            expected = {"deployable": np.mean((features - target) ** 2, axis=1)}
            if item["scope"] == "exact_audit":
                expected.update(exact_target_diagnostic=np.mean((features - arrays["exact_target"]) ** 2, axis=1),
                                exact_features_diagnostic=np.mean((arrays["exact_features"] - target) ** 2, axis=1))
                differences = {"features": features - arrays["exact_features"], "targets": target - arrays["exact_target"],
                               "residuals": (features - target) - (arrays["exact_features"] - arrays["exact_target"])}
                for error_name, difference in differences.items():
                    nested_comparison(method["errors"][error_name], {"rmse": float(np.sqrt(np.mean(difference ** 2))),
                                                                     "max_abs": float(np.max(np.abs(difference)))}, "Error decomposition")
            for variant, reward in expected.items():
                stored = arrays[f"reward_{name}_{variant}"]
                close(stored, reward, "Saved reward")
                max_score_error = max(max_score_error, float(np.max(np.abs(stored - reward))))
                if item["scope"] == "exact_audit":
                    nested_comparison(method["variants"][variant], comparison(reference, reward, arrays["true_times"], config),
                                      "Independent rank and timing metrics")
                    sets += 1
        records.append(row)
        archives[item["id"]] = arrays
    gates = {}
    for n in (4, 5, 6):
        rows = [row for row in records if row["n"] == n]
        require(len(rows) == config["exact_counts"][str(n)], "Predeclared case counts")
        for method in config["methods"]:
            saved = summary["exact"][str(n)]["methods"][method["name"]]
            verify_aggregate(rows, saved, method["name"], config)
            gates[f"n{n}_{method['name']}"] = saved["all_gates_pass"]
    require(len(records) == manifest["record_count"] == 27, "All 27 cases")
    first4 = next(row for row in records if row["n"] == 4)
    adapted = dict(archives[first4["id"]])
    for b in (1, 2, 3):
        adapted[f"reward_b{b}_deployable"] = adapted[f"reward_d{b}_t4_deployable"]
    replay4 = replay_n4(first4, adapted, dict(config, buffers=[1, 2, 3]))
    first6 = next(row for row in records if row["n"] == 6)
    replay6 = replay_without_liouvillian(first6, archives[first6["id"]], config,
                                        [first6["truth"]["exact_reward_winner_index"],
                                         first6["methods"]["d3_t4"]["variants"]["deployable"]["selected_index"]])
    old_manifest, _, _ = check_hashes(ROOT / "results/patch_study_v1")
    return {"records": len(records), "rank_metric_sets_recomputed": sets,
            "all_decompositions_and_empirical_gates_recomputed": True,
            "empirical_gate_results": gates, "max_reward_recomputation_error": max_score_error,
            "max_same_patch_spectral_feature_error": max_agreement,
            "max_error_above_reported_bound_before_roundoff_slack": max_bound_excess,
            "roundoff_slack_used_for_bound_checks": 1e-10,
            "krylov_stopping_and_separate_thermal_geometry_verified": True,
            "n4_direct_replay": replay4, "n6_direct_replay": replay6,
            "previous_patch_artifact_hashes_preserved": len(old_manifest["artifacts_sha256"])}


def audit_supplemental(folder):
    manifest, config, design = check_hashes(folder)
    summary = read(folder / "summary.json")
    records, archives, sets, max_endpoint_error = [], {}, 0, 0.
    rank_config = dict(config, top_count=13, numerics=dict(config["numerics"], ratio_denominator_floor=1e-14))
    for item in design:
        row = read(folder / "records" / f"{item['id']}.json")
        arrays = load_arrays(folder / "records" / f"{item['id']}.npz")
        krylov_checks(row["full_costs"], 8, None, config)
        for key, costs in row["dynamics"].items():
            krylov_checks(costs, 8, int(key), config)
        for key, costs in row["thermal"].items():
            geometry(costs, 8, int(key))
        full_reward = np.mean((arrays["full_features"] - arrays["full_target"]) ** 2, axis=1)
        close(arrays["full_reward"], full_reward, "Full-chain numerical reward")
        selection_path = folder / "records" / f"{item['id']}.selection.json"
        selection = read(selection_path)
        require(selection == row["selection"] and digest(selection_path) == row["selection_sha256"], "Frozen selection artifact")
        require(selection["frozen_before_any_direct_trajectory"], "Selection freeze flag")
        require(selection["full_reward_sha256"] == canonical(full_reward.tolist()), "Full reward selection hash")
        selected = {"full_reference": int(np.argmin(full_reward)), "field_aligned": 3}
        for name, method in row["methods"].items():
            bd, bt = method["dynamics_buffer"], method["thermal_buffer"]
            target = arrays["full_target"] if bt is None else arrays[f"target_t{bt}"]
            require(method["deployable"] == (bt is not None), "Oracle target is labeled diagnostic")
            reward = np.mean((arrays[f"features_d{bd}"] - target) ** 2, axis=1)
            close(arrays[f"reward_{name}"], reward, "Supplemental deployable score")
            # Dummy ones below supply only the unused timing arguments to the
            # independent ranking helper; they are never reported as truth.
            metrics = comparison(full_reward, reward, np.ones(128), rank_config)
            expected = {"selected_index": metrics["selected_index"], "full_reward_winner_index": metrics["exact_reward_winner_index"],
                        "spearman": metrics["spearman"], "kendall": metrics["kendall"],
                        "top13_overlap": metrics["top_overlap"], "pairwise_inversion_fraction": metrics["pairwise_inversion_fraction"],
                        "selected_full_reward_excess": metrics["selected_exact_reward_excess"],
                        "selected_full_reward_ratio": metrics["selected_exact_reward_ratio"],
                        "within_five_percent_full_reward": metrics["within_five_percent_exact_reward"],
                        "reward_max_abs_error_eta_pool": metrics["reward_max_abs_error_eta_pool"],
                        "finite_pool_2eta_bound_valid": True}
            nested_comparison(method["ranking"], expected, "Supplemental rank metrics")
            selected[name] = int(np.argmin(reward))
            sets += 1
        require(selection["selected_indices"] == selected, "Reward-only selected controls")
        require(arrays["true_candidate_indices"].tolist() == sorted(set(selected.values())), "Only unique selected states timed")
        require(not row["best_pool_hitting_time_available"] and "true_times" not in arrays, "No best-pool time claim")
        require(len(arrays["true_times_selected"]) == len(set(selected.values())), "Selected time count")
        times = dict(zip(arrays["true_candidate_indices"].tolist(), arrays["true_times_selected"].tolist()))
        for position, index in enumerate(arrays["true_candidate_indices"]):
            trajectory = row["trajectories"][str(index)]
            close(trajectory["hitting_time"], times[int(index)], "Recorded trajectory time")
            require(trajectory["all_checks_valid"], "Trajectory physical checks")
            require(max(trajectory["trace_error"], trajectory["hermiticity_error"], trajectory["crossing_residual"],
                        -trajectory["minimum_eigenvalue"]) <= config["ode"]["verification_atol"], "Physical trajectory tolerances")
            difference = float(np.max(np.abs(arrays["direct_endpoint_features"][position] - arrays["full_features"][index])))
            close(trajectory["endpoint_krylov_max_abs_error"], difference, "Direct endpoint agreement")
            require(difference <= config["ode"]["endpoint_agreement_atol"], "ODE/Krylov endpoint tolerance")
            max_endpoint_error = max(max_endpoint_error, difference)
        for name in row["methods"]:
            time_value = times[selected[name]]
            close(row["methods"][name]["selected_true_time"], time_value, "Selected actual time")
            close(row["methods"][name]["true_time_over_full_reward_winner"], time_value / times[selected["full_reference"]], "Time ratio")
            close(row["methods"][name]["true_time_over_field_aligned"], time_value / times[3], "Field ratio")
        records.append(row)
        archives[item["id"]] = arrays
    for name, method in records[0]["methods"].items():
        require(summary["methods"][name]["deployable"] == method["deployable"], "Summary oracle scope")
        for key in ("true_time_over_full_reward_winner", "spearman", "top13_overlap"):
            values = [row["methods"][name][key] if key.startswith("true_") else row["methods"][name]["ranking"][key] for row in records]
            nested_comparison(summary["methods"][name][key], distribution(values), "Supplemental aggregate")
    scaling = read(folder / "records/n20_d3_t4_cost.json")
    arrays = load_arrays(folder / "records/n20_d3_t4_cost.npz")
    main = ROOT / scaling["provenance"]["main_results"]
    require(digest(main / "manifest.json") == scaling["provenance"]["main_manifest_sha256"], "Paired main manifest")
    for name, expected in scaling["provenance"]["artifacts_sha256"].items():
        require(digest(main / name) == expected, "Paired main artifact")
    paired = load_arrays(main / "records" / f"{scaling['provenance']['main_case_id']}.npz")
    require(np.array_equal(arrays["theta"], paired["theta"]), "Identical paired n20 controls")
    close(arrays["target"], paired["target_t4"], "Identical paired thermal targets")
    close(arrays["reward"], np.mean((arrays["features"] - arrays["target"]) ** 2, axis=1), "Paired scaling reward")
    krylov_checks(scaling["dynamics"], 20, 3, config)
    geometry(scaling["thermal"], 20, 4)
    require(not scaling["accuracy_claim"] and not scaling["best_pool_hitting_time_available"] and scaling["no_direct_trajectories"], "Paired cost-only scope")
    first = records[0]
    stored = archives[first["id"]]
    sparse_times = np.full(128, np.nan)
    sparse_times[stored["true_candidate_indices"]] = stored["true_times_selected"]
    adapted = {"theta": stored["theta"], "exact_features": stored["full_features"],
               "exact_target": stored["full_target"], "true_times": sparse_times}
    index = first["selection"]["selected_indices"]["full_reference"]
    replay = replay_without_liouvillian(first, adapted, config, [index])
    return {"supplemental_records": len(records), "rank_metric_sets_recomputed": sets,
            "frozen_reward_selections_and_selected_only_trajectories_verified": True,
            "max_saved_direct_ode_vs_krylov_endpoint_error": max_endpoint_error,
            "n8_independent_complex_GKLS_replay": replay, "paired_n20_provenance_verified": True,
            "best_pool_hitting_time_available": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "results/krylov_patch_v1")
    args = parser.parse_args()
    folder = args.run.resolve()
    output = folder / "independent_audit.json"
    if output.exists():
        raise FileExistsError("Refusing to replace an existing audit")
    started = time.perf_counter()
    try:
        manifest, config, _ = check_hashes(folder)
        result = audit_supplemental(folder) if config.get("n") == 8 else audit_main(folder)
        check_hashes(folder)
        result.update(status="passed", all_checks_passed=True,
                      artifact_hashes_checked=len(manifest["artifacts_sha256"]),
                      source_hashes_checked=len(manifest["source_fingerprints"]),
                      manifest_sha256=digest(folder / "manifest.json"), audit_source_sha256=digest(__file__),
                      shared_audit_helper_sha256=digest(ROOT / "warmstart/patch_study/audit_results.py"),
                      wall_seconds=time.perf_counter() - started,
                      scope="Post-run numerical consistency and representative independent replay. No choices or frozen artifacts changed. Lanczos bounds are evaluated in floating arithmetic; spatial accuracy and long-chain global convergence are not certified.")
    except Exception as error:
        result = {"status": "failed", "all_checks_passed": False, "error": f"{type(error).__name__}: {error}",
                  "audit_source_sha256": digest(__file__)}
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        raise
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
