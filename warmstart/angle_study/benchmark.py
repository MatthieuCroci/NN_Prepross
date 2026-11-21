"""Continuous-angle stress test of patch and full-system observable rewards.

Both optimizers minimize observable costs, not actual convergence time. Each
retains its own best visited state under the same finite evaluation budget.
All optimization outputs are frozen before cross-reward/trajectory analysis.
"""
from __future__ import annotations
import os
for _thread_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_thread_var] = "1"
import argparse
import json
from pathlib import Path
import platform
import time
import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.stats import qmc
from ..patch_study.benchmark import canonical_hash, make_candidates, sha, write_json, _distribution
from ..krylov_patch.backend import DynamicsEvaluator, build_problem, thermal_targets
from ..krylov_patch.supplemental import direct_trajectory
from .objective import ProductAngleObjective

ROOT = Path(__file__).resolve().parents[2]
SOURCE_NAMES = ("warmstart/angle_study/benchmark.py", "warmstart/angle_study/objective.py",
                "warmstart/krylov_patch/backend.py", "warmstart/krylov_patch/supplemental.py",
                "warmstart/patch_study/benchmark.py", "warmstart/patch_study/backend.py",
                "warmstart/physics.py", "warmstart/teacher.py")


def source_hashes():
    return {name: sha(ROOT / name) for name in SOURCE_NAMES}


def wrap(theta):
    return (np.asarray(theta, float) + np.pi) % (2 * np.pi) - np.pi


def validate_config(config):
    if (config["schema_version"] != 1 or config["beta"] != .75 or config["tau"] != 4.
            or config["epsilon"] != .01 or config["dynamics_buffer"] != 3 or config["thermal_buffer"] != 4
            or config["counts"] != {"6": 6, "8": 4} or config["starts"] != 8
            or config["optimizer"]["max_evaluations"] != 250 or config["optimizer"]["scale"] != 1e6):
        raise ValueError("Unsupported fixed angle-study protocol")


def make_design(config):
    validate_config(config)
    design = []
    for n in (6, 8):
        fields = qmc.scale(qmc.LatinHypercube(n + 1, seed=config["seed"] + n).random(config["counts"][str(n)]),
                           [.2] + [.1] * n, [1.] + [.3] * n)
        for index, field in enumerate(fields):
            design.append({"id": f"n{n:02d}_h{index:03d}", "n": n,
                           "seed": config["seed"] + 10000 * n + index,
                           "parameters": {"hx": float(field[0]), "hz_sites": field[1:].tolist(), "beta": config["beta"]}})
    return design


def make_starts(parameters, seed):
    pool = make_candidates(parameters, seed)
    indices = [3, 5, 0, 1, 96, 97, 98, 99]
    return {"theta": pool["theta"][indices].copy(), "labels": pool["labels"][indices].copy(),
            "metadata": {"source_pool_indices": indices, "candidate_generation": pool["metadata"],
                         "selection_uses_rewards": False}}


class EvaluationBudgetReached(Exception):
    pass


def optimize_run(objective, initial, config):
    """Hard cap counts every actual value+gradient call, including the seed."""
    started = time.perf_counter()
    settings = config["optimizer"]
    cap, scale = int(settings["max_evaluations"]), float(settings["scale"])
    if cap < 2 or scale <= 0:
        raise ValueError("Invalid evaluation budget or conditioning scale")
    history, accepted_iterations = [], 0
    def query(theta):
        if len(history) >= cap:
            raise EvaluationBudgetReached()
        cost, gradient = objective.value_and_grad(np.asarray(theta, float))
        gradient = np.asarray(gradient, float)
        if not np.isfinite(cost) or not np.isfinite(gradient).all() or gradient.shape != np.asarray(theta).shape:
            raise ArithmeticError("Objective produced a nonfinite/mismatched value or gradient")
        history.append({"call": len(history) + 1, "theta": np.asarray(theta, float).tolist(),
                        "cost": float(cost), "gradient_norm": float(np.linalg.norm(gradient))})
        return scale * float(cost), scale * gradient
    def callback(_theta):
        nonlocal accepted_iterations
        accepted_iterations += 1
    query(np.asarray(initial, float))
    try:
        result = minimize(query, np.asarray(initial, float), method="L-BFGS-B", jac=True, callback=callback,
                          options={"maxfun": cap - 1, "maxiter": settings["max_iterations"],
                                   "ftol": settings["ftol"], "gtol": settings["gtol"], "maxls": settings["max_line_search"]})
        success, status, message = bool(result.success), int(result.status), str(result.message)
        termination = "converged" if success else "optimizer_stopped_without_convergence"
    except EvaluationBudgetReached:
        success, status, message = False, None, "Hard value-and-gradient evaluation budget reached"
        termination = "evaluation_budget_exhausted"
    best_index = int(np.argmin([entry["cost"] for entry in history]))
    best, seed = history[best_index], history[0]
    return {"initial_theta": wrap(initial).tolist(), "initial_cost": seed["cost"],
            "best_theta": wrap(best["theta"]).tolist(), "best_unwrapped_theta": best["theta"],
            "best_cost": best["cost"], "best_call": best["call"], "best_gradient_norm": best["gradient_norm"],
            "success": success, "status": status, "message": message, "termination": termination,
            "evaluation_count": len(history), "gradient_evaluation_count": len(history),
            "accepted_iterations": accepted_iterations, "budget": cap,
            "seed_included_in_budget": True, "repeated_points_count_as_evaluations": True,
            "optimizer_scale": scale, "saved_costs_scaled": False, "history": history,
            "wall_seconds": time.perf_counter() - started}


def select_winners(results):
    """Stable first minimum of each optimizer's own retained physical costs."""
    return {name: int(np.argmin([run["best_cost"] for run in runs])) for name, runs in results.items()}


def cost_changes(seed_patch, end_patch, seed_full, end_full, config):
    absolute, relative = config["flags"]["cost_absolute_margin"], config["flags"]["cost_relative_margin"]
    patch_margin, full_margin = absolute + relative * abs(seed_patch), absolute + relative * abs(seed_full)
    patch_improved, full_improved = bool(end_patch < seed_patch - patch_margin), bool(end_full < seed_full - full_margin)
    full_worsened = bool(end_full > seed_full + full_margin)
    return {"seed_patch_cost": float(seed_patch), "end_patch_cost": float(end_patch),
            "seed_full_cost": float(seed_full), "end_full_cost": float(end_full),
            "patch_cost_improved": patch_improved, "full_cost_improved": full_improved,
            "full_cost_worsened": full_worsened,
            "spatial_reward_reversal": bool(patch_improved and full_worsened)}


def freeze_truth_states(starts, results, winners):
    """Merge only bit-identical canonical angles; no nearby-state tolerance."""
    requests = {f"seed_{i}": wrap(theta) for i, theta in enumerate(starts)}
    requests.update({f"patch_end_{i}": np.asarray(run["best_theta"], float) for i, run in enumerate(results["patch"])})
    requests["full_winner"] = np.asarray(results["full"][winners["full"]]["best_theta"], float)
    states, lookup, mapping = [], {}, {}
    for name, theta in requests.items():
        # Inputs are already canonical; rewrapping can change a last bit.
        canonical = np.asarray(theta, dtype=np.float64)
        key = tuple(canonical.tolist())
        if key not in lookup:
            lookup[key] = len(states)
            states.append(canonical.copy())
        mapping[name] = lookup[key]
    return np.asarray(states), mapping


def evaluate_case(design, config, folder):
    started = time.perf_counter()
    parameters, n = design["parameters"], design["n"]
    starts = make_starts(parameters, design["seed"])
    cache = {}
    def factory(first, last):
        if (first, last) not in cache:
            cache[first, last] = build_problem(parameters["hx"], parameters["hz_sites"][first:last + 1], parameters["beta"], max_sites=8)
        return cache[first, last]
    full = DynamicsEvaluator(**parameters, buffer=None, tau=config["tau"], krylov_options=config["krylov"], problem_factory=factory)
    patch = DynamicsEvaluator(**parameters, buffer=config["dynamics_buffer"], tau=config["tau"], krylov_options=config["krylov"], problem_factory=factory)
    thermal = thermal_targets(**parameters, buffer=config["thermal_buffer"])
    full_objective, patch_objective = ProductAngleObjective(full, full.target), ProductAngleObjective(patch, thermal.target)
    results = {}
    for name, objective in (("patch", patch_objective), ("full", full_objective)):
        print(f"  {design['id']}: optimizing {name} observable reward from eight starts", flush=True)
        results[name] = [optimize_run(objective, theta, config) for theta in starts["theta"]]
    winners = select_winners(results)
    optimization = {"id": design["id"], "starts": starts["theta"].tolist(), "start_labels": starts["labels"].tolist(),
                    "results": results, "winner_run_indices": winners, "selection_criterion": "minimum_own_physical_reward_over_best_visited_states",
                    "full_comparator": "finite_budget_full_system_observable_reward_optimizer_not_convergence_time_optimizer",
                    "frozen_before_cross_rewards_and_direct_trajectories": True}
    optimization_path = folder / f"{design['id']}.optimization.json"
    write_json(optimization_path, optimization)
    optimization_hash = sha(optimization_path)
    states, mapping = freeze_truth_states(starts["theta"], results, winners)
    selection = {"id": design["id"], "winner_run_indices": winners, "state_mapping": mapping,
                 "theta": states.tolist(), "deduplication": "exact_float_equality_of_canonical_angles_only",
                 "optimization_sha256": optimization_hash, "frozen_before_direct_trajectories": True}
    selection_path = folder / f"{design['id']}.selection.json"
    write_json(selection_path, selection)
    selection_hash = sha(selection_path)
    arrays = {"starts": starts["theta"], "start_labels": starts["labels"], "truth_theta": states,
              "full_target": full.target.copy(), "patch_target": thermal.target.copy()}
    cross_started = time.perf_counter()
    crosses = {"patch": [], "full": []}
    for name, runs in results.items():
        for run in runs:
            seed, end = np.asarray(run["initial_theta"]), np.asarray(run["best_theta"])
            crosses[name].append(cost_changes(patch_objective.value(seed), patch_objective.value(end),
                                              full_objective.value(seed), full_objective.value(end), config))
    for i, run in enumerate(results["patch"]):
        history_theta = np.asarray([entry["theta"] for entry in run["history"]])
        arrays[f"patch_history_{i}_theta"] = history_theta
        arrays[f"patch_history_{i}_patch_cost"] = np.asarray([entry["cost"] for entry in run["history"]])
        arrays[f"patch_history_{i}_full_cost"] = np.asarray([full_objective.value(theta) for theta in history_theta])
    cross_seconds = time.perf_counter() - cross_started
    trajectory_results, truth_times, endpoint_features, reference_features = [], [], [], []
    for index, theta in enumerate(states):
        print(f"  {design['id']}: direct trajectory {index + 1}/{len(states)}", flush=True)
        result = direct_trajectory(cache[0, n - 1], theta, full.specs, config)
        endpoint = result.pop("endpoint_moments")
        reference = full.expectations(theta)
        discrepancy = float(np.max(np.abs(endpoint - reference)))
        if discrepancy > config["ode"]["endpoint_agreement_atol"]:
            raise ArithmeticError("Direct GKLS / full Krylov endpoint agreement failed")
        result["endpoint_krylov_max_abs_error"] = discrepancy
        trajectory_results.append(result); truth_times.append(result["hitting_time"]); endpoint_features.append(endpoint)
        reference_features.append(reference)
    truth_times = np.asarray(truth_times)
    arrays.update(truth_times=truth_times, direct_endpoint_features=np.asarray(endpoint_features),
                  full_reference_features=np.asarray(reference_features))
    patch_diagnostics = []
    for i, changes in enumerate(crosses["patch"]):
        seed_time, end_time = float(truth_times[mapping[f"seed_{i}"]]), float(truth_times[mapping[f"patch_end_{i}"]])
        worsened = end_time > config["flags"]["time_worsening_ratio"] * seed_time
        patch_diagnostics.append({**changes, "seed_time": seed_time, "end_time": end_time,
                                  "time_over_seed": end_time / seed_time, "time_worsened": bool(worsened),
                                  "patch_reward_time_failure": bool(changes["patch_cost_improved"] and worsened),
                                  "full_reward_time_failure": bool(changes["full_cost_improved"] and worsened)})
    patch_time = float(truth_times[mapping[f"patch_end_{winners['patch']}"]])
    full_time = float(truth_times[mapping["full_winner"]])
    seed_times = [float(truth_times[mapping[f"seed_{i}"]]) for i in range(8)]
    full_changes = crosses["full"][winners["full"]]
    full_seed_time = seed_times[winners["full"]]
    selected_metrics = {"patch_time": patch_time, "full_reward_winner_time": full_time,
                        "patch_over_full_reward_winner": patch_time / full_time,
                        "patch_over_field_aligned": patch_time / seed_times[0],
                        "patch_over_meanfield": patch_time / seed_times[1],
                        "patch_over_best_measured_seed_diagnostic": patch_time / min(seed_times),
                        "full_reward_winner_over_own_seed": full_time / full_seed_time,
                        "patch_exceeds_full_reference_by_fifteen_percent": bool(patch_time > config["flags"]["selected_ratio_limit"] * full_time),
                        "full_reward_winner_proxy_failure": bool(full_changes["full_cost_improved"] and full_time > config["flags"]["time_worsening_ratio"] * full_seed_time)}
    if sha(optimization_path) != optimization_hash or sha(selection_path) != selection_hash:
        raise RuntimeError("Frozen optimization/selection changed during validation")
    record = {**design, "start_metadata": starts["metadata"], "winner_run_indices": winners,
              "optimization_sha256": optimization_hash, "selection_sha256": selection_hash,
              "state_mapping": mapping, "unique_truth_state_count": len(states), "cross_rewards": crosses,
              "patch_run_diagnostics": patch_diagnostics, "selected_metrics": selected_metrics,
              "trajectories": trajectory_results, "cross_reward_seconds": cross_seconds,
              "full_costs": full.diagnostics(), "patch_costs": patch.diagnostics(), "thermal_costs": thermal.diagnostics(),
              "objective_diagnostics": {"patch": patch_objective.diagnostics(), "full": full_objective.diagnostics()},
              "optimizer_evaluation_counts": {name: [r["evaluation_count"] for r in runs] for name, runs in results.items()},
              "optimizer_converged_counts": {name: sum(r["success"] for r in runs) for name, runs in results.items()},
              "all_checks_valid": True, "no_nn_trained": True, "global_optimum_certified": False,
              "reference_kind": "finite_budget_full_system_observable_reward_optimization",
              "best_measured_seed_is_diagnostic_only": True, "wall_seconds": time.perf_counter() - started}
    np.savez_compressed(folder / f"{design['id']}.npz", **arrays)
    write_json(folder / f"{design['id']}.json", record)
    return record


def aggregate(records):
    summary = {"by_n": {}, "all_checks_valid": True, "no_nn_trained": True, "global_optimum_certified": False,
               "reference_kind": "finite_budget_full_system_observable_reward_optimization"}
    for n in (6, 8):
        subset = [record for record in records if record["n"] == n]
        runs = [run for record in subset for run in record["patch_run_diagnostics"]]
        row = {"instance_count": len(subset), "patch_run_count": len(runs),
               "spatial_reward_reversal_count": sum(run["spatial_reward_reversal"] for run in runs),
               "patch_reward_time_failure_count": sum(run["patch_reward_time_failure"] for run in runs),
               "full_reward_time_failure_at_patch_endpoint_count": sum(run["full_reward_time_failure"] for run in runs),
               "all_patch_endpoints_time_over_seed": _distribution([run["time_over_seed"] for run in runs]),
               "selected_patch_ratio_over_limit_count": sum(record["selected_metrics"]["patch_exceeds_full_reference_by_fifteen_percent"] for record in subset),
               "full_reward_winner_proxy_failure_count": sum(record["selected_metrics"]["full_reward_winner_proxy_failure"] for record in subset)}
        for key in ("patch_over_full_reward_winner", "patch_over_field_aligned", "patch_over_meanfield", "patch_over_best_measured_seed_diagnostic"):
            row[key] = _distribution([record["selected_metrics"][key] for record in subset])
        summary["by_n"][str(n)] = row
    return summary


def run(config_path):
    config_path = Path(config_path)
    config = json.loads(config_path.read_text())
    design = make_design(config)
    output = ROOT / config["output_directory"]
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing nonempty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    folder = output / "records"; folder.mkdir()
    sources = source_hashes()
    write_json(output / "config.json", config); write_json(output / "design.json", design)
    manifest = {"status": "running", "config_sha256": canonical_hash(config), "design_sha256": canonical_hash(design),
                "source_fingerprints": sources, "no_nn_trained": True,
                "reference_kind": "finite_budget_full_system_observable_reward_optimization",
                "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}}
    write_json(output / "manifest.json", manifest)
    started, records = time.perf_counter(), []
    for item in design:
        print(f"Starting {item['id']}", flush=True)
        record = evaluate_case(item, config, folder)
        records.append(record)
        print(f"Completed {item['id']} in {record['wall_seconds']:.2f}s", flush=True)
    summary = aggregate(records); summary["wall_seconds"] = time.perf_counter() - started
    write_json(output / "summary.json", summary)
    if source_hashes() != sources or canonical_hash(json.loads(config_path.read_text())) != canonical_hash(config):
        raise RuntimeError("Frozen source/config changed during study")
    manifest.update(status="completed", record_count=len(records), artifacts_sha256={str(path.relative_to(output)): sha(path)
                    for path in sorted(output.rglob("*")) if path.is_file() and path.name != "manifest.json"})
    write_json(output / "manifest.json", manifest)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs/angle_study_v1.json"))
    run(parser.parse_args().config)
