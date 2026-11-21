"""Independent post-run audit of finite-budget continuous-angle experiments."""
from __future__ import annotations
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"
import argparse
import json
from pathlib import Path
import time
import numpy as np
from ..krylov_patch.audit_results import check_hashes, geometry, krylov_checks
from ..patch_study.audit_results import (close, digest, distribution, nested_comparison,
                                        read, replay_without_liouvillian, require)

ROOT = Path(__file__).resolve().parents[2]


def canonical_angles(theta):
    return (np.asarray(theta, float) + np.pi) % (2 * np.pi) - np.pi


def cost_flags(seed_patch, end_patch, seed_full, end_full, config):
    absolute = config["flags"]["cost_absolute_margin"]
    relative = config["flags"]["cost_relative_margin"]
    p_margin = absolute + relative * abs(seed_patch)
    f_margin = absolute + relative * abs(seed_full)
    pi, fi = end_patch < seed_patch - p_margin, end_full < seed_full - f_margin
    fw = end_full > seed_full + f_margin
    return {"patch_cost_improved": bool(pi), "full_cost_improved": bool(fi),
            "full_cost_worsened": bool(fw), "spatial_reward_reversal": bool(pi and fw)}


def prior_design_check(design):
    previous_paths = [ROOT / "results" / name for name in
                      ("patch_study_v1", "krylov_patch_v1", "krylov_patch_n8_v1")]
    current = {(len(row["parameters"]["hz_sites"]), row["parameters"]["hx"],
                *row["parameters"]["hz_sites"], row["parameters"]["beta"]) for row in design}
    require(len(current) == len(design), "Every new Hamiltonian is distinct")
    artifacts, cases = 0, 0
    for folder in previous_paths:
        manifest, _, previous = check_hashes(folder)
        keys = {(len(row["parameters"]["hz_sites"]), row["parameters"]["hx"],
                 *row["parameters"]["hz_sites"], row["parameters"]["beta"]) for row in previous}
        require(not current.intersection(keys), f"Fresh Hamiltonians disjoint from {folder.name}")
        artifacts += len(manifest["artifacts_sha256"])
        cases += len(previous)
    return {"previous_design_cases_checked": cases, "previous_frozen_artifact_hashes_preserved": artifacts,
            "all_new_parameters_disjoint": True}


def audit(folder):
    started = time.perf_counter()
    manifest, config, design = check_hashes(folder)
    summary = read(folder / "summary.json")
    freshness = prior_design_check(design)
    require(len(design) == 10 and [sum(row["n"] == n for row in design) for n in (6, 8)] == [6, 4], "Predeclared design counts")
    require(config["ode"]["verification_atol"] == 1e-7, "Physical validation threshold unchanged")
    require(config["ode"]["rtol"] == 2e-12 and config["ode"]["atol"] == 2e-14, "Uniformly tightened ODE tolerance")
    records, archives, optimizations = [], {}, {}
    total_calls = {"patch": 0, "full": 0}
    budget_exhausted = {"patch": 0, "full": 0}
    trajectory_count, max_endpoint_error, max_direct_cost_error = 0, 0., 0.
    for item in design:
        identifier, n = item["id"], item["n"]
        record = read(folder / "records" / f"{identifier}.json")
        optimization_path = folder / "records" / f"{identifier}.optimization.json"
        selection_path = folder / "records" / f"{identifier}.selection.json"
        optimization, selection = read(optimization_path), read(selection_path)
        with np.load(folder / "records" / f"{identifier}.npz", allow_pickle=False) as stored:
            arrays = {key: stored[key].copy() for key in stored.files}
        require(all(record[key] == item[key] for key in item), "Design/record agreement")
        require(digest(optimization_path) == record["optimization_sha256"] == selection["optimization_sha256"], "Frozen optimization hash")
        require(digest(selection_path) == record["selection_sha256"], "Frozen selection hash")
        require(optimization["frozen_before_cross_rewards_and_direct_trajectories"] and selection["frozen_before_direct_trajectories"], "Frozen-before-validation flags")
        require(arrays["starts"].shape == (8, n), "Eight starts")
        close(arrays["starts"], optimization["starts"], "Same starts in optimization archive", atol=0, rtol=0)
        require(record["start_metadata"]["source_pool_indices"] == [3, 5, 0, 1, 96, 97, 98, 99], "Fixed practical/random starts")
        require(not record["start_metadata"]["selection_uses_rewards"], "No reward-based starting-state selection")
        winners = {}
        for name, runs in optimization["results"].items():
            require(name in ("patch", "full") and len(runs) == 8, "Paired eight-start searches")
            winners[name] = int(np.argmin([run["best_cost"] for run in runs]))
            for index, run in enumerate(runs):
                history = run["history"]
                require(len(history) == run["evaluation_count"] == run["gradient_evaluation_count"], "Joint cost/gradient call count")
                require(1 <= len(history) <= config["optimizer"]["max_evaluations"] == run["budget"], "Hard finite budget")
                require([entry["call"] for entry in history] == list(range(1, len(history) + 1)), "Consecutive objective calls")
                require(run["seed_included_in_budget"] and run["repeated_points_count_as_evaluations"], "Seed and repeats charged")
                require(run["optimizer_scale"] == config["optimizer"]["scale"] == 1e6 and not run["saved_costs_scaled"], "Fixed optimizer scaling, physical saved costs")
                close(history[0]["theta"], arrays["starts"][index], "Seed is first charged call", atol=0, rtol=0)
                close(run["initial_theta"], canonical_angles(arrays["starts"][index]), "Recorded canonical seed", atol=0, rtol=0)
                costs = np.array([entry["cost"] for entry in history])
                require(np.isfinite(costs).all() and np.all(costs >= 0), "Finite nonnegative objective history")
                require(all(np.isfinite(entry["theta"]).all() and len(entry["theta"]) == n
                            and np.isfinite(entry["gradient_norm"]) and entry["gradient_norm"] >= 0 for entry in history),
                        "Finite controls and gradient norms")
                best = int(np.argmin(costs))
                require(run["best_call"] == best + 1, "Stable best visited state")
                close(run["initial_cost"], costs[0], "Seed physical cost")
                close(run["best_cost"], costs[best], "Best physical cost")
                close(run["best_unwrapped_theta"], history[best]["theta"], "Best unwrapped control", atol=0, rtol=0)
                close(run["best_theta"], canonical_angles(history[best]["theta"]), "Best canonical control", atol=0, rtol=0)
                require(run["best_cost"] <= run["initial_cost"], "Seed is always retained")
                close(run["best_gradient_norm"], history[best]["gradient_norm"], "Best gradient norm")
                changes = record["cross_rewards"][name][index]
                nested_comparison(changes, cost_flags(changes["seed_patch_cost"], changes["end_patch_cost"],
                                                     changes["seed_full_cost"], changes["end_full_cost"], config), "Cross-reward flags")
                optimized_cost = "patch" if name == "patch" else "full"
                close(changes[f"seed_{optimized_cost}_cost"], run["initial_cost"], "Seed cost replay", atol=1e-11)
                close(changes[f"end_{optimized_cost}_cost"], run["best_cost"], "Endpoint cost replay", atol=1e-11)
                if name == "patch":
                    close(arrays[f"patch_history_{index}_theta"], [entry["theta"] for entry in history], "Saved patch path", atol=0, rtol=0)
                    close(arrays[f"patch_history_{index}_patch_cost"], costs, "Saved path objective", atol=0, rtol=0)
                    full_path = arrays[f"patch_history_{index}_full_cost"]
                    require(full_path.shape == costs.shape and np.isfinite(full_path).all() and np.all(full_path >= 0), "Offline cross-reward path")
                    close(full_path[0], changes["seed_full_cost"], "Cross-reward seed agreement", atol=1e-11)
                    close(full_path[best], changes["end_full_cost"], "Cross-reward best agreement", atol=1e-11)
                total_calls[name] += len(history)
                budget_exhausted[name] += int(run["termination"] == "evaluation_budget_exhausted")
        require(winners == optimization["winner_run_indices"] == record["winner_run_indices"] == selection["winner_run_indices"], "Winners chosen by own rewards only")
        requests = {f"seed_{i}": canonical_angles(theta) for i, theta in enumerate(arrays["starts"])}
        requests.update({f"patch_end_{i}": np.asarray(run["best_theta"]) for i, run in enumerate(optimization["results"]["patch"])})
        requests["full_winner"] = np.asarray(optimization["results"]["full"][winners["full"]]["best_theta"])
        states, mapping, lookup = [], {}, {}
        for name, theta in requests.items():
            key = tuple(theta.tolist())
            if key not in lookup:
                lookup[key] = len(states)
                states.append(theta)
            mapping[name] = lookup[key]
        require(mapping == record["state_mapping"] == selection["state_mapping"], "Only approved seed/endpoint states timed")
        close(arrays["truth_theta"], states, "Exact-angle deduplication", atol=0, rtol=0)
        close(selection["theta"], states, "Frozen state list", atol=0, rtol=0)
        times = arrays["truth_times"]
        require(len(times) == len(states) == record["unique_truth_state_count"] <= 17, "Capped truth coverage")
        require(np.isfinite(times).all() and np.all(times > 0), "Physical positive convergence times")
        direct, reference, target = arrays["direct_endpoint_features"], arrays["full_reference_features"], arrays["full_target"]
        require(direct.shape == reference.shape == (len(times), 3 * n + 9 * (n - 1)), "Aligned endpoint features")
        reference_costs = np.mean((reference - target) ** 2, axis=1)
        direct_costs = np.mean((direct - target) ** 2, axis=1)
        max_direct_cost_error = max(max_direct_cost_error, float(np.max(np.abs(direct_costs - reference_costs))))
        for index, trajectory in enumerate(record["trajectories"]):
            close(trajectory["hitting_time"], times[index], "Trajectory time")
            require(trajectory["all_checks_valid"], "Physical trajectory accepted")
            require(max(trajectory["trace_error"], trajectory["hermiticity_error"], trajectory["crossing_residual"],
                        -trajectory["minimum_eigenvalue"]) <= config["ode"]["verification_atol"], "Physical state tolerance")
            error = float(np.max(np.abs(direct[index] - reference[index])))
            close(trajectory["endpoint_krylov_max_abs_error"], error, "Endpoint agreement")
            require(error <= config["ode"]["endpoint_agreement_atol"], "Endpoint agreement tolerance")
            max_endpoint_error = max(max_endpoint_error, error)
        for index, diagnostic in enumerate(record["patch_run_diagnostics"]):
            changes = record["cross_rewards"]["patch"][index]
            seed, end = mapping[f"seed_{index}"], mapping[f"patch_end_{index}"]
            close(changes["seed_full_cost"], reference_costs[seed], "Independent stored seed feature cost", atol=1e-11)
            close(changes["end_full_cost"], reference_costs[end], "Independent stored endpoint feature cost", atol=1e-11)
            flags = cost_flags(changes["seed_patch_cost"], changes["end_patch_cost"],
                               changes["seed_full_cost"], changes["end_full_cost"], config)
            nested_comparison(diagnostic, flags, "Patch-run cost flags")
            worse = bool(times[end] > config["flags"]["time_worsening_ratio"] * times[seed])
            close(diagnostic["seed_time"], times[seed], "Seed time")
            close(diagnostic["end_time"], times[end], "Endpoint time")
            close(diagnostic["time_over_seed"], times[end] / times[seed], "Operational per-start ratio")
            require(diagnostic["time_worsened"] == worse, "Operational worsening flag")
            require(diagnostic["patch_reward_time_failure"] == (flags["patch_cost_improved"] and worse), "Patch reward/time reversal")
            require(diagnostic["full_reward_time_failure"] == (flags["full_cost_improved"] and worse), "Full reward/time reversal at patch endpoint")
        patch_time = times[mapping[f"patch_end_{winners['patch']}"]]
        full_time = times[mapping["full_winner"]]
        seed_times = np.array([times[mapping[f"seed_{i}"]] for i in range(8)])
        full_changes = record["cross_rewards"]["full"][winners["full"]]
        close(full_changes["end_full_cost"], reference_costs[mapping["full_winner"]], "Full-winner endpoint feature cost", atol=1e-11)
        full_seed_time = seed_times[winners["full"]]
        metrics = {"patch_time": patch_time, "full_reward_winner_time": full_time,
                   "patch_over_full_reward_winner": patch_time / full_time,
                   "patch_over_field_aligned": patch_time / seed_times[0],
                   "patch_over_meanfield": patch_time / seed_times[1],
                   "patch_over_best_measured_seed_diagnostic": patch_time / seed_times.min(),
                   "full_reward_winner_over_own_seed": full_time / full_seed_time,
                   "patch_exceeds_full_reference_by_fifteen_percent": bool(patch_time > config["flags"]["selected_ratio_limit"] * full_time),
                   "full_reward_winner_proxy_failure": bool(full_changes["full_cost_improved"]
                                                          and full_time > config["flags"]["time_worsening_ratio"] * full_seed_time)}
        nested_comparison(record["selected_metrics"], metrics, "Reward-only chosen controls")
        require(record["global_optimum_certified"] is False and record["best_measured_seed_is_diagnostic_only"], "No global optimum or oracle seed selection")
        krylov_checks(record["full_costs"], n, None, config)
        krylov_checks(record["patch_costs"], n, config["dynamics_buffer"], config)
        geometry(record["thermal_costs"], n, config["thermal_buffer"])
        for name in ("patch", "full"):
            objective = record["objective_diagnostics"][name]
            require(objective["value_and_grad_calls"] == sum(run["evaluation_count"] for run in optimization["results"][name]), "Objective call ledger")
            require(objective["jacobian_evaluations"] == objective["value_and_grad_calls"], "Exactly requested Jacobians")
            require(objective["target_held_constant"] and not objective["optimizer_scale_applied"], "Fixed unscaled physical objective")
        records.append(record)
        archives[identifier], optimizations[identifier] = arrays, optimization
        trajectory_count += len(times)
    for n in (6, 8):
        rows = [record for record in records if record["n"] == n]
        saved = summary["by_n"][str(n)]
        runs = [run for record in rows for run in record["patch_run_diagnostics"]]
        require(saved["instance_count"] == len(rows) and saved["patch_run_count"] == 8 * len(rows), "Summary denominators")
        expected = {
            "spatial_reward_reversal_count": sum(run["spatial_reward_reversal"] for run in runs),
            "patch_reward_time_failure_count": sum(run["patch_reward_time_failure"] for run in runs),
            "full_reward_time_failure_at_patch_endpoint_count": sum(run["full_reward_time_failure"] for run in runs),
            "selected_patch_ratio_over_limit_count": sum(row["selected_metrics"]["patch_exceeds_full_reference_by_fifteen_percent"] for row in rows),
            "full_reward_winner_proxy_failure_count": sum(row["selected_metrics"]["full_reward_winner_proxy_failure"] for row in rows)}
        nested_comparison(saved, expected, "Summary failure counts and scopes")
        nested_comparison(saved["all_patch_endpoints_time_over_seed"], distribution([run["time_over_seed"] for run in runs]), "All patch-run time ratios")
        for key in ("patch_over_full_reward_winner", "patch_over_field_aligned", "patch_over_meanfield", "patch_over_best_measured_seed_diagnostic"):
            nested_comparison(saved[key], distribution([row["selected_metrics"][key] for row in rows]), "Selected-control statistics")
    # Reoptimization was caused solely by stricter trajectory validation.
    aborted = ROOT / "results/angle_study_v1_aborted_validation"
    old_config, old_design = read(aborted / "config.json"), read(aborted / "design.json")
    require(old_design == design, "Same predeclared design after numerical restart")
    require(read(aborted / "manifest.json")["source_fingerprints"] == manifest["source_fingerprints"], "No source modification on restart")
    reproduced = 0
    for path in sorted((aborted / "records").glob("*.optimization.json")):
        old = read(path)
        new = optimizations[old["id"]]
        require(old["winner_run_indices"] == new["winner_run_indices"], "Restart does not alter reward winners")
        for name in ("patch", "full"):
            for before, after in zip(old["results"][name], new["results"][name]):
                require(before["history"] == after["history"], "Optimization history unchanged by ODE tolerance revision")
        reproduced += 1
    require(config["optimizer"] == old_config["optimizer"] and config["flags"] == old_config["flags"]
            and config["krylov"] == old_config["krylov"], "Optimization and interpretation unchanged")
    first8 = max((record for record in records if record["n"] == 8),
                 key=lambda record: record["selected_metrics"]["patch_over_full_reward_winner"])
    arrays = archives[first8["id"]]
    adapted = {"theta": arrays["truth_theta"], "true_times": arrays["truth_times"],
               "exact_features": arrays["full_reference_features"], "exact_target": arrays["full_target"]}
    selected = [first8["state_mapping"][f"patch_end_{first8['winner_run_indices']['patch']}"],
                first8["state_mapping"]["full_winner"]]
    replay = replay_without_liouvillian(first8, adapted, config, selected)
    check_hashes(folder)
    return {"status": "passed", "all_checks_passed": True, "records": len(records), "optimizer_runs": 160,
            "joint_objective_gradient_calls": total_calls, "budget_exhausted_runs": budget_exhausted,
            "all_best_visited_controls_and_reward_only_winners_verified": True,
            "all_history_cross_rewards_and_failure_flags_consistent": True,
            "actual_truth_trajectories": trajectory_count,
            "truth_scope": "All eight seeds and all eight patch endpoints; only the selected full-reward optimizer endpoint per Hamiltonian",
            "max_ode_krylov_endpoint_error": max_endpoint_error,
            "max_direct_vs_reference_full_reward_difference": max_direct_cost_error,
            "optimization_histories_exactly_reproduced_after_tolerance_revision": reproduced,
            "physical_acceptance_threshold_unchanged": config["ode"]["verification_atol"],
            "n8_independent_GKLS_replay": replay,
            "replay_selection_rule": "Largest observed n8 selected-patch/full-reward-winner time ratio; postrun verification only, no metric or choice altered",
            **freshness,
            "artifact_hashes_checked": len(manifest["artifacts_sha256"]),
            "source_hashes_checked": len(manifest["source_fingerprints"]),
            "manifest_sha256": digest(folder / "manifest.json"),
            "audit_source_sha256": digest(__file__),
            "krylov_audit_helper_sha256": digest(ROOT / "warmstart/krylov_patch/audit_results.py"),
            "physical_audit_helper_sha256": digest(ROOT / "warmstart/patch_study/audit_results.py"),
            "wall_seconds": time.perf_counter() - started,
            "scope": "Independent consistency and representative direct-dynamics replay. Full comparator minimizes its finite-time observable reward under a finite budget; it is neither a minimum-convergence-time oracle nor a global optimizer. No frozen choices or artifacts changed."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "results/angle_study_v1")
    args = parser.parse_args()
    folder = args.run.resolve()
    output = folder / "independent_audit.json"
    if output.exists():
        raise FileExistsError("Refusing to overwrite an existing audit")
    try:
        result = audit(folder)
    except Exception as error:
        result = {"status": "failed", "all_checks_passed": False,
                  "error": f"{type(error).__name__}: {error}", "audit_source_sha256": digest(__file__)}
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        raise
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
