"""Read-only, post-run trajectory diagnostics for the frozen angle study.

No states are simulated, optimized, or reselected. Full rewards at historical
patch queries were already saved by the production protocol. Their minima are
retrospective diagnostics, not deployable recommendations or true-time minima.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def distribution(values):
    values = np.asarray(values, float)
    return {"count": len(values), "mean": float(values.mean()), "median": float(np.median(values)),
            "max": float(values.max()), "min": float(values.min()), "p90": float(np.quantile(values, .9))} if len(values) else None


def resolved_ratio(numerator, denominator, floor=1e-14):
    return float(numerator / denominator) if denominator > floor else None


def history_diagnostics(patch_costs, full_costs, absolute=1e-12, relative=1e-4):
    patch, full = np.asarray(patch_costs, float), np.asarray(full_costs, float)
    if (patch.ndim != 1 or len(patch) == 0 or full.shape != patch.shape
            or not np.isfinite(patch).all() or not np.isfinite(full).all()):
        raise ValueError("Require aligned nonempty finite histories")
    incumbents = [0]
    for index in range(1, len(patch)):
        if patch[index] < patch[incumbents[-1]]:
            incumbents.append(index)
    final = incumbents[-1]
    if final != int(np.argmin(patch)):
        raise ArithmeticError("Best-so-far history does not match first global patch minimum")
    # Significant updates are compared with the last significant incumbent;
    # tiny cumulative patch steps therefore do not disappear from the audit.
    significant, reversals = [0], []
    for index in incumbents[1:]:
        previous = significant[-1]
        if patch[index] < patch[previous] - (absolute + relative * abs(patch[previous])):
            significant.append(index)
            rise = full[index] - full[previous]
            if rise > absolute + relative * abs(full[previous]):
                reversals.append({"from_call": previous + 1, "to_call": index + 1,
                                  "patch_cost_from": float(patch[previous]), "patch_cost_to": float(patch[index]),
                                  "patch_cost_drop": float(patch[previous] - patch[index]),
                                  "full_cost_from": float(full[previous]), "full_cost_to": float(full[index]),
                                  "full_cost_increase": float(rise), "full_cost_ratio": resolved_ratio(full[index], full[previous])})
    all_min = int(np.argmin(full))
    prefix_min = int(np.argmin(full[:final + 1]))
    incumbent_min = min(incumbents, key=lambda i: full[i])
    def diagnostic(index):
        increase = float(full[final] - full[index])
        return {"call": index + 1, "full_cost": float(full[index]), "patch_cost": float(patch[index]),
                "final_full_cost_increase": increase, "final_over_min_full_cost": resolved_ratio(full[final], full[index]),
                "final_full_cost_significantly_worse": bool(increase > absolute + relative * abs(full[index])),
                "patch_cost_drop_to_final": float(patch[index] - patch[final])}
    return {"query_count": len(patch), "strict_incumbent_calls": [i + 1 for i in incumbents],
            "significant_incumbent_calls": [i + 1 for i in significant],
            "significant_late_reversal_count": len(reversals), "significant_late_reversals": reversals,
            "final_patch_best_call": final + 1, "final_patch_cost": float(patch[final]), "final_full_cost": float(full[final]),
            "lowest_full_cost_among_all_queries": diagnostic(all_min),
            "lowest_full_cost_before_final_patch_best": diagnostic(prefix_min),
            "lowest_full_cost_among_patch_incumbents": diagnostic(incumbent_min),
            "diagnostic_only_no_reselection": True}


def analyze(input_directory, output_directory):
    folder, output = Path(input_directory), Path(output_directory)
    manifest_path = folder / "manifest.json"
    manifest_hash = sha(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    if manifest["status"] != "completed":
        raise ValueError("Analysis requires the completed frozen production manifest")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing nonempty analysis output: {output}")
    consumed = {}
    def checked(relative):
        path = folder / relative
        digest = sha(path)
        if digest != manifest["artifacts_sha256"][relative]:
            raise ValueError(f"Production artifact hash mismatch: {relative}")
        consumed[relative] = digest
        return path
    config = json.loads(checked("config.json").read_text())
    design = json.loads(checked("design.json").read_text())
    production_summary = json.loads(checked("summary.json").read_text())
    absolute, relative = config["flags"]["cost_absolute_margin"], config["flags"]["cost_relative_margin"]
    cases, all_runs, optimizer_runs = [], [], []
    for item in design:
        identifier = item["id"]
        record = json.loads(checked(f"records/{identifier}.json").read_text())
        optimization = json.loads(checked(f"records/{identifier}.optimization.json").read_text())
        selection = json.loads(checked(f"records/{identifier}.selection.json").read_text())
        winners = record["winner_run_indices"]
        if winners != optimization["winner_run_indices"] or winners != selection["winner_run_indices"]:
            raise ArithmeticError("Frozen winner indices disagree")
        for optimizer, runs in optimization["results"].items():
            for index, run in enumerate(runs):
                if (run["evaluation_count"] != len(run["history"])
                        or run["gradient_evaluation_count"] != run["evaluation_count"]
                        or run["evaluation_count"] > config["optimizer"]["max_evaluations"]
                        or run["best_cost"] != min(entry["cost"] for entry in run["history"])):
                    raise ArithmeticError("Optimizer call count/cap/best-visited invariant failed")
                optimizer_runs.append({"id": identifier, "n": item["n"], "optimizer": optimizer,
                                       "start_index": index, "success": run["success"], "status": run["status"],
                                       "termination": run["termination"], "message": run["message"],
                                       "evaluation_count": run["evaluation_count"], "budget": run["budget"],
                                       "at_budget_cap": run["evaluation_count"] == run["budget"],
                                       "wall_seconds": run["wall_seconds"]})
        with np.load(checked(f"records/{identifier}.npz"), allow_pickle=False) as arrays:
            runs = []
            for index in range(8):
                patch = arrays[f"patch_history_{index}_patch_cost"]
                full = arrays[f"patch_history_{index}_full_cost"]
                history = optimization["results"]["patch"][index]["history"]
                saved = np.asarray([row["cost"] for row in history])
                if not np.array_equal(saved, patch):
                    raise ArithmeticError("Saved patch history costs differ between JSON and NPZ")
                result = history_diagnostics(patch, full, absolute, relative)
                best_run = optimization["results"]["patch"][index]
                if result["final_patch_best_call"] != best_run["best_call"]:
                    raise ArithmeticError("Incumbent reconstruction does not reproduce frozen best call")
                endpoint_cost = record["cross_rewards"]["patch"][index]["end_full_cost"]
                if abs(result["final_full_cost"] - endpoint_cost) > 1e-12 + 1e-9 * abs(endpoint_cost):
                    raise ArithmeticError("Raw versus canonical-angle full endpoint costs disagree")
                result.update(id=identifier, n=item["n"], start_index=index,
                              start_label=optimization["start_labels"][index], selected_patch_run=index == winners["patch"],
                              endpoint_diagnostics=record["patch_run_diagnostics"][index])
                runs.append(result); all_runs.append(result)
            mapping = record["state_mapping"]
            times = arrays["truth_times"]
            seed_times = [float(times[mapping[f"seed_{index}"]]) for index in range(8)]
            patch_time = float(times[mapping[f"patch_end_{winners['patch']}"]])
            full_time = float(times[mapping["full_winner"]])
        chosen_patch_full_cost = record["cross_rewards"]["patch"][winners["patch"]]["end_full_cost"]
        chosen_full_full_cost = record["cross_rewards"]["full"][winners["full"]]["end_full_cost"]
        chosen_patch_patch_cost = record["cross_rewards"]["patch"][winners["patch"]]["end_patch_cost"]
        chosen_full_patch_cost = record["cross_rewards"]["full"][winners["full"]]["end_patch_cost"]
        simple_best = min(seed_times[:4])
        patch_setup = (record["patch_costs"]["standalone_build_seconds"] + record["patch_costs"]["precompute_seconds"]
                       + record["thermal_costs"]["construction_seconds"])
        full_setup = record["full_costs"]["standalone_build_seconds"] + record["full_costs"]["precompute_seconds"]
        costs = {"patch_standalone_operator_and_thermal_setup_seconds": patch_setup,
                 "full_standalone_operator_setup_seconds": full_setup,
                 "patch_objective_construction_seconds": record["objective_diagnostics"]["patch"]["construction_seconds"],
                 "full_objective_construction_seconds": record["objective_diagnostics"]["full"]["construction_seconds"],
                 "patch_optimizer_eight_starts_seconds": sum(run["wall_seconds"] for run in optimization["results"]["patch"]),
                 "full_optimizer_eight_starts_seconds": sum(run["wall_seconds"] for run in optimization["results"]["full"]),
                 "direct_trajectory_seconds": sum(result["wall_seconds"] for result in record["trajectories"]),
                 "offline_cross_reward_seconds": record["cross_reward_seconds"], "actual_case_wall_seconds": record["wall_seconds"]}
        cases.append({"id": identifier, "n": item["n"], "winner_run_indices": winners, "runs": runs,
                      "costs": costs,
                      "selected_path": runs[winners["patch"]],
                      "chosen_patch_full_reward": float(chosen_patch_full_cost), "chosen_full_full_reward": float(chosen_full_full_cost),
                      "chosen_full_reward_ratio_patch_over_full_optimizer": resolved_ratio(chosen_patch_full_cost, chosen_full_full_cost),
                      "chosen_full_reward_difference_patch_minus_full_optimizer": float(chosen_patch_full_cost - chosen_full_full_cost),
                      "chosen_patch_reward_patch_optimizer": float(chosen_patch_patch_cost),
                      "chosen_patch_reward_full_optimizer": float(chosen_full_patch_cost),
                      "patch_time": patch_time, "full_reward_optimizer_time": full_time,
                      "seed_times": seed_times, "best_simple_seed_time_retrospective": simple_best,
                      "patch_time_over_full_reward_optimizer": patch_time / full_time,
                      "patch_time_over_field": patch_time / seed_times[0], "patch_time_over_meanfield": patch_time / seed_times[1],
                      "patch_time_over_best_simple_seed_retrospective": patch_time / simple_best,
                      "full_optimizer_time_over_best_simple_seed_retrospective": full_time / simple_best,
                      "best_simple_definition": "retrospective minimum of field,meanfield,zero,plus; not a deployable selection rule",
                      "full_optimizer_is_finite_budget_reward_reference_not_global_time_optimum": True})
    summary = {"by_n": {}, "case_count": len(cases), "run_count": len(all_runs),
               "optimizer_run_count": len(optimizer_runs), "optimizer_budgets_all_valid": True,
               "cost_absolute_margin": absolute, "cost_relative_margin": relative,
               "analysis_scope": "post-run diagnostic; no new physics, optimization or state selection",
               "production_failure_counts": {n: {key: value for key, value in row.items() if key.endswith("count")}
                                             for n, row in production_summary["by_n"].items()}}
    for n in (6, 8):
        subset = [case for case in cases if case["n"] == n]
        runs = [run for case in subset for run in case["runs"]]
        selected_runs = [case["selected_path"] for case in subset]
        row = {"case_count": len(subset), "patch_run_count": len(runs),
               "runs_with_significant_late_reversals": sum(run["significant_late_reversal_count"] > 0 for run in runs),
               "significant_late_reversal_count": sum(run["significant_late_reversal_count"] for run in runs),
               "selected_paths_with_significant_late_reversals": sum(run["significant_late_reversal_count"] > 0 for run in selected_runs),
               "runs_final_full_reward_worse_than_best_incumbent": sum(run["lowest_full_cost_among_patch_incumbents"]["final_full_cost_significantly_worse"] for run in runs),
               "selected_final_full_reward_worse_than_best_incumbent": sum(run["lowest_full_cost_among_patch_incumbents"]["final_full_cost_significantly_worse"] for run in selected_runs)}
        row["costs"] = {key: distribution([case["costs"][key] for case in subset]) for key in subset[0]["costs"]}
        row["optimizer_status"] = {}
        for optimizer in ("patch", "full"):
            matching = [run for run in optimizer_runs if run["n"] == n and run["optimizer"] == optimizer]
            row["optimizer_status"][optimizer] = {
                "run_count": len(matching), "converged_count": sum(run["success"] for run in matching),
                "at_budget_cap_count": sum(run["at_budget_cap"] for run in matching),
                "hard_budget_interruptions": sum(run["termination"] == "evaluation_budget_exhausted" for run in matching),
                "termination_counts": {name: sum(run["termination"] == name for run in matching)
                                       for name in sorted({run["termination"] for run in matching})},
                "evaluation_counts": distribution([run["evaluation_count"] for run in matching])}
        for name, selected in (("all_paths", runs), ("selected_paths", selected_runs)):
            for diagnostic in ("lowest_full_cost_among_patch_incumbents", "lowest_full_cost_before_final_patch_best", "lowest_full_cost_among_all_queries"):
                row[f"{name}_{diagnostic}_final_ratio"] = distribution([run[diagnostic]["final_over_min_full_cost"] for run in selected
                                                                         if run[diagnostic]["final_over_min_full_cost"] is not None])
                row[f"{name}_{diagnostic}_final_absolute_increase"] = distribution([run[diagnostic]["final_full_cost_increase"] for run in selected])
        for key in ("chosen_full_reward_ratio_patch_over_full_optimizer", "chosen_full_reward_difference_patch_minus_full_optimizer",
                    "patch_time_over_full_reward_optimizer", "patch_time_over_field", "patch_time_over_meanfield",
                    "patch_time_over_best_simple_seed_retrospective", "full_optimizer_time_over_best_simple_seed_retrospective"):
            row[key] = distribution([case[key] for case in subset if case[key] is not None])
        summary["by_n"][str(n)] = row
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "cases.json", cases)
    write_json(output / "summary.json", summary)
    write_json(output / "optimizer_runs.json", optimizer_runs)
    if sha(manifest_path) != manifest_hash:
        raise RuntimeError("Production manifest changed during analysis")
    provenance = {"status": "completed", "source": str(Path(__file__).resolve()), "source_sha256": sha(__file__),
                  "production_directory": str(folder.resolve()), "production_manifest_sha256": manifest_hash,
                  "consumed_artifacts_sha256": consumed,
                  "analysis_artifacts_sha256": {"cases.json": sha(output / "cases.json"), "summary.json": sha(output / "summary.json"),
                                               "optimizer_runs.json": sha(output / "optimizer_runs.json")},
                  "new_physics_evaluations": 0, "new_optimization_runs": 0, "selections_changed": False}
    write_json(output / "manifest.json", provenance)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(ROOT / "results/angle_study_v1"))
    parser.add_argument("--output", default=str(ROOT / "results/angle_study_analysis_v1"))
    args = parser.parse_args()
    summary = analyze(args.input, args.output)
    print(json.dumps(summary, indent=2, allow_nan=False))
