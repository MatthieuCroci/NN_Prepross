"""Predeclared small-n reward ranking and optimizer-exploitation comparison.

No network is trained. Exact hitting times are validation truth only, except
for the separately labelled matched-budget direct-optimization comparator.
The dense Heisenberg backend is a reference, not a large-system algorithm.
"""
from __future__ import annotations

import os
for _thread_variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_thread_variable] = "1"

import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.stats import qmc

from experiments.local_fields_feasibility import build_local_problem, density, direct_check
from warmstart.teacher import _Evaluator
from .observables import ObservableEvaluator


ROOT = Path(__file__).resolve().parents[2]
SOURCE_NAMES = ("warmstart/reward_study/benchmark.py", "warmstart/reward_study/observables.py",
                "experiments/local_fields_feasibility.py", "warmstart/physics.py", "warmstart/teacher.py")
METHOD_NAMES = (
    "site_mse_t8", "site_mse_t16", "local_moment_mse_t8", "local_moment_mse_t16",
    "max_pair_distance_t8", "max_pair_distance_t16", "window_mean_pair_distance_4_8_16",
    "window_max_pair_distance_4_8_16", "moment_stationarity_t0", "negative_initial_progress_0_2",
    "extrapolated_total_4_8", "extrapolated_total_8_16")


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    return {name: sha(ROOT / name) for name in SOURCE_NAMES}


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def validate_config(config):
    if (config.get("schema_version") != 1 or config.get("n") != 4
            or config.get("times") != [0, 2, 4, 8, 16]
            or config.get("epsilon") != .01 or config.get("methods") != list(METHOD_NAMES)):
        raise ValueError("Unsupported fixed reward-study specification")
    if config["candidates"] != {"physical": 8, "shared_grid": 24, "positive_sobol": 64, "broad_sobol": 32}:
        raise ValueError("The declared pool must contain 128 fixed candidates")
    if config["design"]["beta_values"] != [.75, 1.125, 1.5]:
        raise ValueError("Temperature nodes differ from the declared protocol")
    if set(config["design"]["hamiltonians"]) != {"development", "audit"}:
        raise ValueError("Exactly development and audit Hamiltonian groups are required")
    if any(type(v) is not int or v < 1 for v in config["design"]["hamiltonians"].values()):
        raise ValueError("Hamiltonian group counts must be positive integers")


def make_design(config):
    """Assign complete Hamiltonians to splits before any candidate is scored."""
    validate_config(config)
    counts = config["design"]["hamiltonians"]
    total = sum(counts.values())
    lower = [config["bounds"]["hx"][0], *([config["bounds"]["hz_sites"][0]] * 4)]
    upper = [config["bounds"]["hx"][1], *([config["bounds"]["hz_sites"][1]] * 4)]
    fields = qmc.scale(qmc.LatinHypercube(5, seed=config["seed"] + 1).random(total), lower, upper)
    order = np.random.default_rng(config["seed"] + 2).permutation(total)
    design, offset = [], 0
    for split in ("development", "audit"):
        for index, original_index in enumerate(order[offset:offset + counts[split]]):
            field = fields[original_index]
            group = f"{split}_h{index:03d}"
            for beta_index, beta in enumerate(config["design"]["beta_values"]):
                design.append({"id": f"{group}_b{beta_index:02d}", "group_id": group, "split": split,
                               "group_seed": int(config["seed"] + 1000 + original_index),
                               "parameters": {"hx": float(field[0]), "hz_sites": field[1:].tolist(), "beta": float(beta)}})
        offset += counts[split]
    return design


def _meanfield_angles(hx, hz):
    """Cheap local-field product-energy preparation; no sampler information."""
    degree = np.array([1., 2., 2., 1.])
    field = np.arctan2(hx, hz)
    starts = [np.zeros(4), field, np.arctan2(hx, hz + degree)]
    def energy_gradient(theta):
        sine, cosine = np.sin(theta), np.cos(theta)
        energy = -np.dot(cosine[:-1], cosine[1:]) - hx * sine.sum() - np.dot(hz, cosine)
        neighbors = np.r_[0., cosine[:-1]] + np.r_[cosine[1:], 0.]
        return float(energy), sine * (neighbors + hz) - hx * cosine
    candidates, runs = [], []
    for initial in starts:
        candidates.append((energy_gradient(initial)[0], initial.copy()))
        result = minimize(energy_gradient, initial, jac=True, method="L-BFGS-B",
                          options={"maxiter": 200, "ftol": 1e-12, "gtol": 1e-9})
        if np.isfinite(result.fun):
            candidates.append((float(result.fun), result.x.copy()))
        runs.append({"success": bool(result.success), "nfev": int(result.nfev), "message": str(result.message)})
    energy, theta = min(candidates, key=lambda item: item[0])
    return theta, {"objective": "product_energy_with_local_hz_and_J_1", "energy": energy, "runs": runs}


def make_candidates(parameters, group_seed, config):
    """Same fixed pool at every temperature of a Hamiltonian; no truth calls."""
    hx, hz = float(parameters["hx"]), np.asarray(parameters["hz_sites"], float)
    if hz.shape != (4,) or not np.isfinite(hz).all() or not np.isfinite(hx):
        raise ValueError("Require one transverse field and four longitudinal fields")
    field = np.arctan2(hx, hz)
    meanfield, metadata = _meanfield_angles(hx, hz)
    theta = [np.zeros(4), np.full(4, np.pi / 2), np.full(4, np.pi), field,
             np.arctan2(hx, hz + [1., 2., 2., 1.]), meanfield,
             np.full(4, np.arctan2(hx, float(hz.mean()))), field[::-1]]
    labels = ["zero", "plus", "one", "field_aligned", "degree_aligned", "interacting_meanfield",
              "uniform_field_aligned", "reversed_field_aligned"]
    # Half-cell shifted grid avoids duplicating zero/plus/one physical starts.
    grid = -np.pi + (np.arange(24) + .5) * (2 * np.pi / 24)
    theta.extend(np.repeat(grid[:, None], 4, axis=1))
    labels.extend(f"shared_grid_{i:02d}" for i in range(24))
    positive = qmc.Sobol(4, scramble=True, seed=group_seed + 1).random_base2(6) * (np.pi / 2)
    broad = -np.pi + qmc.Sobol(4, scramble=True, seed=group_seed + 2).random_base2(5) * (2 * np.pi)
    theta.extend(positive)
    theta.extend(broad)
    labels.extend(f"positive_sobol_{i:02d}" for i in range(64))
    labels.extend(f"broad_sobol_{i:02d}" for i in range(32))
    theta = (np.asarray(theta, dtype=np.float64) + np.pi) % (2 * np.pi) - np.pi
    if theta.shape != (128, 4):
        raise ValueError("Candidate pool size/order mismatch")
    return {"theta": theta, "labels": np.asarray(labels, dtype=str), "field_index": 3,
            "meanfield_index": 5, "metadata": {"meanfield": metadata, "beta_used": False,
                                               "unique_angle_vectors": len({tuple(row) for row in theta})}}


def reward_scores(expectations, derivatives, block_distances, target, config):
    """Return twelve scalar costs; smaller is preferred for every method."""
    values = np.asarray(expectations, float)
    derivatives, blocks, target = (np.asarray(x, float) for x in (derivatives, block_distances, target))
    if (values.ndim != 3 or values.shape[1:] != (5, 39)
            or derivatives.shape != (len(values), 39) or blocks.shape != (len(values), 5, 3)
            or target.shape != (39,) or not all(np.isfinite(x).all() for x in (values, derivatives, blocks, target))
            or (blocks < -1e-12).any()):
        raise ValueError("Reward features must have finite aligned n4 shapes")
    errors = (values - target) ** 2
    local_error = np.maximum(blocks, 0).max(axis=-1)
    costs = {}
    for horizon, index in [(8, 3), (16, 4)]:
        costs[f"site_mse_t{horizon}"] = errors[:, index, :12].mean(axis=-1)
        costs[f"local_moment_mse_t{horizon}"] = errors[:, index].mean(axis=-1)
        costs[f"max_pair_distance_t{horizon}"] = local_error[:, index]
    costs["window_mean_pair_distance_4_8_16"] = local_error[:, 2:5].mean(axis=-1)
    costs["window_max_pair_distance_4_8_16"] = local_error[:, 2:5].max(axis=-1)
    costs["moment_stationarity_t0"] = np.square(derivatives).mean(axis=-1)
    costs["negative_initial_progress_0_2"] = (local_error[:, 1] - local_error[:, 0]) / 2
    settings = config["extrapolation"]
    for first, second, ia, ib in [(4, 8, 2, 3), (8, 16, 3, 4)]:
        a, b = np.maximum(local_error[:, ia], settings["error_floor"]), np.maximum(local_error[:, ib], settings["error_floor"])
        rate = np.log(a / b) / (second - first)
        score = np.full(len(values), settings["finite_penalty"], dtype=float)
        valid = rate > settings["minimum_positive_rate"]
        score[valid] = np.clip(second + np.log(b[valid] / config["epsilon"]) / rate[valid],
                              0., settings["finite_penalty"])
        costs[f"extrapolated_total_{first}_{second}"] = score
    ordered = {name: np.asarray(costs[name], dtype=np.float64) for name in config["methods"]}
    if not all(np.isfinite(value).all() for value in ordered.values()):
        raise ArithmeticError("A reward produced nonfinite scores")
    return ordered


def selection_statistics(times, score, field_index):
    times, score = np.asarray(times, float), np.asarray(score, float)
    if (times.ndim != 1 or score.shape != times.shape or not len(times)
            or not np.isfinite(times).all() or not np.isfinite(score).all() or (times <= 0).any()
            or not 0 <= field_index < len(times)):
        raise ValueError("Selections require finite aligned scores and positive truth times")
    selected, best = int(np.argmin(score)), int(np.argmin(times))
    ratio = float(times[selected] / times[best])
    return {"selected_index": selected, "selected_time": float(times[selected]),
            "pool_best_index": best, "pool_best_time": float(times[best]),
            "field_time": float(times[field_index]), "ratio_to_pool_best": ratio,
            "regret": ratio - 1., "ratio_to_field": float(times[selected] / times[field_index]),
            "within_5_percent": bool(ratio <= 1.05),
            "reference_scope": "best_in_fixed_128_candidate_pool", "global_optimum_certified": False}


def progressive_screen(block_distances, times, group_seed, config):
    """Truth never enters ranking; it is used only to audit discarded states."""
    blocks, truth = np.asarray(block_distances, float), np.asarray(times, float)
    if blocks.shape != (128, 5, 3) or truth.shape != (128,) or not np.isfinite(blocks).all() or not np.isfinite(truth).all() or (truth <= 0).any():
        raise ValueError("Progressive screening requires 128 aligned candidates")
    errors = blocks.max(axis=-1)
    active = np.arange(128)
    near = set(np.flatnonzero(truth <= 1.05 * truth.min()).tolist())
    stages, last_time = [], np.full(128, 4.)
    for time_value, column, keep in [(4, 2, 64), (8, 3, 32)]:
        last_time[active] = time_value
        active = active[np.argsort(errors[active, column], kind="stable")[:keep]]
        retained = near & set(active.tolist())
        stages.append({"time": time_value, "retained_indices": active.tolist(),
                       "nearbest_retained": len(retained), "nearbest_total": len(near),
                       "nearbest_recall": len(retained) / len(near), "all_nearbest_discarded": not bool(retained)})
    last_time[active] = 16
    selected = int(active[np.argmin(errors[active, 4])])
    discarded = np.setdiff1d(np.arange(128), active)
    audit = np.random.default_rng(group_seed + config["screening"]["reject_audit_seed_offset"]).choice(discarded, size=8, replace=False)
    final_scores = np.full(128, config["extrapolation"]["finite_penalty"])
    final_scores[selected] = -1
    metrics = selection_statistics(truth, final_scores, 3)
    return {**metrics, "stages": stages, "final_survivors": active.tolist(),
            "discarded_indices": discarded.tolist(), "random_reject_audit_indices": audit.tolist(),
            "random_reject_audit": [{"index": int(i), "true_time": float(truth[i]),
                                     "within_5_percent_of_pool_best": int(i) in near} for i in audit],
            "all_nearbest_discarded_before_final": stages[-1]["all_nearbest_discarded"],
            "cost_models": {"observable_timepoint_contractions": 128 + 64 + 32,
                            "all_candidates_at_three_windows": 3 * 128,
                            "all_candidates_only_at_endpoint16": 128,
                            "continued_trajectory_time_units": 128 * 4 + 64 * 4 + 32 * 8,
                            "all_candidates_full_time16": 128 * 16,
                            "random_reject_audit_extra_endpoint_contractions": 8,
                            "random_reject_audit_extra_continued_time_units": float(np.sum(16 - last_time[audit])),
                            "measured_wall_time_saving": False,
                            "note": "Offline all-candidate/all-time features already collected; models exclude target/operator setup. Endpoint-only Heisenberg ranking uses fewer contractions than screening."}}


def choose_primary(development_records, config):
    if not development_records or any(row["split"] != "development" for row in development_records):
        raise ValueError("Only development records may select the primary reward")
    scores = {name: float(np.mean([np.log(row["selections"][name]["ratio_to_pool_best"])
                                  for row in development_records])) for name in config["methods"]}
    if not np.isfinite(list(scores.values())).all():
        raise ValueError("Development selection scores must be finite")
    return {"primary_method": min(config["methods"], key=lambda name: scores[name]),
            "development_mean_log_regret": scores,
            "selection_metric": "mean_log_ratio_to_best_in_fixed_pool",
            "tie_rule": "first_configured_method"}


def _single_reward(observable, theta, method, config):
    """Query only the time points required by this frozen reward.

    States are constructed as normalized pure products. The block basis is
    the already-checked exact Pauli reconstruction owned by this backend.
    """
    rho = density((np.asarray(theta) + np.pi) % (2 * np.pi) - np.pi)
    if method == "moment_stationarity_t0":
        derivative = np.einsum("mij,ji->m", observable.derivative_operators, rho).real
        return float(np.mean(derivative ** 2))
    if method.endswith("t8"):
        indices = [3]
    elif method.endswith("t16"):
        indices = [4]
    elif method == "negative_initial_progress_0_2":
        indices = [0, 1]
    elif method == "extrapolated_total_4_8":
        indices = [2, 3]
    elif method == "extrapolated_total_8_16":
        indices = [3, 4]
    else:
        indices = [2, 3, 4]
    moments = np.einsum("tmij,ji->tm", observable.operators[indices], rho).real
    if method.startswith("site_mse"):
        return float(np.mean((moments[0, :12] - observable.target[:12]) ** 2))
    if method.startswith("local_moment_mse"):
        return float(np.mean((moments[0] - observable.target) ** 2))
    delta = np.einsum("tm,pmij->tpij", moments - observable.target, observable._block_basis)
    errors = (np.abs(np.linalg.eigvalsh(delta)).sum(axis=-1) / 2).max(axis=-1)
    if method.startswith("max_pair_distance"):
        return float(errors[0])
    if method.startswith("window_mean"):
        return float(errors.mean())
    if method.startswith("window_max"):
        return float(errors.max())
    if method == "negative_initial_progress_0_2":
        return float((errors[1] - errors[0]) / 2)
    settings = config["extrapolation"]
    first, second = (config["times"][i] for i in indices)
    a, b = np.maximum(errors, settings["error_floor"])
    rate = np.log(a / b) / (second - first)
    if rate <= settings["minimum_positive_rate"]:
        return float(settings["finite_penalty"])
    return float(np.clip(second + np.log(b / config["epsilon"]) / rate, 0., settings["finite_penalty"]))


def optimize_starts(objective, theta, start_indices, settings):
    """Identical per-start query cap, including the explicit initial query."""
    budget = settings["max_objective_calls_per_start_including_initial"]
    if type(budget) is not int or budget < 2:
        raise ValueError("Optimization budget must include at least two calls")
    runs, cache = [], {}
    started = time.perf_counter()
    for index in start_indices:
        initial = np.asarray(theta[index], float)
        requests = 0
        cache_before = len(cache)
        best_score, best_theta = float("inf"), None
        def value(angles):
            nonlocal requests, best_score, best_theta
            if requests >= budget:
                raise RuntimeError("Optimizer exceeded its declared objective-call budget")
            requests += 1
            wrapped = (np.asarray(angles, float) + np.pi) % (2 * np.pi) - np.pi
            key = tuple(float(x) for x in wrapped)
            if key not in cache:
                score = float(objective(wrapped))
                if not np.isfinite(score):
                    raise ArithmeticError("Nonfinite optimizer objective")
                cache[key] = score
            score = cache[key]
            if score < best_score:
                best_score, best_theta = score, wrapped.copy()
            return score
        initial_score = value(initial)
        simplex = np.tile(initial, (5, 1))
        simplex[1:] += settings["initial_simplex_step"] * np.eye(4)
        result = minimize(value, initial, method="Nelder-Mead", options={
            "maxfev": budget - 1, "maxiter": budget - 1,
            "initial_simplex": simplex, "xatol": settings["xatol"], "fatol": settings["fatol"]})
        runs.append({"start_index": int(index), "initial_theta": initial.tolist(), "initial_score": initial_score,
                     "best_theta": best_theta.tolist(), "best_score": best_score,
                     "optimizer_returned_score": float(result.fun), "success": bool(result.success),
                     "message": str(result.message), "objective_calls_including_initial": requests,
                     "new_objective_evaluations": len(cache) - cache_before,
                     "scipy_nfev": int(result.nfev), "scipy_nit": int(result.nit)})
    return {"runs": runs, "objective_calls": sum(r["objective_calls_including_initial"] for r in runs),
            "unique_objective_evaluations": len(cache), "wall_seconds": time.perf_counter() - started,
            "policy": "Keep best achieved point including each initial seed, regardless of optimizer convergence"}


def _exploitation_case(item, config):
    group_index = int(item["group_id"].rsplit("h", 1)[1])
    beta_index = config["design"]["beta_values"].index(item["parameters"]["beta"])
    return (item["split"] == "audit" and group_index in config["exploitation"]["audit_group_indices"]
            and beta_index == group_index % 3)


def evaluate_case(item, config, folder, config_hash, fingerprints, primary_method=None):
    """Compute features and freeze proxy searches before revealing truth times."""
    started = time.perf_counter()
    parameters = item["parameters"]
    t0 = time.perf_counter()
    candidates = make_candidates(parameters, item["group_seed"], config)
    rhos = np.array([density(row) for row in candidates["theta"]])
    candidate_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    problem = build_local_problem(parameters["hx"], parameters["hz_sites"], parameters["beta"])
    build_seconds = time.perf_counter() - t0
    observable = ObservableEvaluator(problem, config["times"])
    t0 = time.perf_counter()
    expectations = observable.expectations_batch(rhos)
    batch_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    derivatives = observable.derivative_expectations_batch(rhos)
    derivative_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    blocks = observable.block_distances(expectations)
    block_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    scores = reward_scores(expectations, derivatives, blocks, observable.target, config)
    score_seconds = time.perf_counter() - t0
    benchmark_count = config["timing"]["direct_backend_candidate_count"]
    t0 = time.perf_counter()
    serial = np.array([observable.expectations(rho) for rho in rhos[:benchmark_count]])
    serial_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    direct = np.array([observable.direct_expectations(rho) for rho in rhos[:benchmark_count]])
    direct_seconds = time.perf_counter() - t0
    agreement = float(max(np.max(np.abs(direct - expectations[:benchmark_count])),
                          np.max(np.abs(serial - expectations[:benchmark_count]))))
    if agreement > config["numerics"]["feature_agreement_tolerance"]:
        raise ArithmeticError("Cached/direct expectation disagreement")
    # Check the optimizer's faster single-state kernel against the batch scores
    # for every fixed reward before it can influence any search.
    fast_kernel_error = 0.
    for method in config["methods"]:
        for index in (0, 3, 32):
            actual = _single_reward(observable, candidates["theta"][index], method, config)
            expected = scores[method][index]
            relative = abs(actual - expected) / max(1., abs(expected))
            fast_kernel_error = max(fast_kernel_error, relative)
    if fast_kernel_error > config["numerics"]["feature_agreement_tolerance"]:
        raise ArithmeticError("Single-query reward kernel disagrees with batch rewards")
    proxy_optimization = None
    if _exploitation_case(item, config):
        if primary_method not in config["methods"]:
            raise ValueError("Audit optimization requires an already-frozen primary reward")
        proxy_optimization = optimize_starts(
            lambda angles: _single_reward(observable, angles, primary_method, config),
            candidates["theta"], config["exploitation"]["start_indices"], config["exploitation"])
        proxy_optimization["selected_proxy_run_index"] = int(np.argmin([r["best_score"] for r in proxy_optimization["runs"]]))
        proxy_optimization["selection_rule"] = "minimum_frozen_reward_then_first_start; no_true_times_used"
        proxy_optimization.update(primary_method=primary_method, id=item["id"],
                                  config_sha256=config_hash, source_fingerprints=fingerprints,
                                  frozen_before_any_case_truth_hitting_time=True)
        write_json(folder / "proxy_optimizations" / (item["id"] + ".json"), proxy_optimization)
    # No actual hitting-time query appears above this line.
    evaluator = _Evaluator(problem, config["epsilon"], 1e-9, 1e-10)
    t0 = time.perf_counter()
    truth = np.array([evaluator.hitting_time(rho) for rho in rhos], dtype=float)
    truth_seconds = time.perf_counter() - t0
    if not np.isfinite(truth).all() or (truth <= 0).any():
        raise ArithmeticError("Truth hitting times must be positive and finite")
    selections = {name: selection_statistics(truth, score, candidates["field_index"]) for name, score in scores.items()}
    screening = progressive_screen(blocks, truth, item["group_seed"], config)
    exploitation = None
    if proxy_optimization is not None:
        t0 = time.perf_counter()
        comparisons = []
        for result in proxy_optimization["runs"]:
            initial_time = float(truth[result["start_index"]])
            final_time = float(evaluator.hitting_time(density(result["best_theta"])))
            tolerance = config["numerics"]["win_relative_tolerance"]
            reward_tolerance = (config["numerics"]["reward_improvement_absolute_tolerance"]
                                + config["numerics"]["reward_improvement_relative_tolerance"] * abs(result["initial_score"]))
            improved = result["best_score"] < result["initial_score"] - reward_tolerance
            worsened = final_time > initial_time + tolerance * max(1., initial_time)
            comparisons.append({"start_index": result["start_index"], "initial_true_time": initial_time,
                                "best_proxy_true_time": final_time, "true_time_ratio": final_time / initial_time,
                                "reward_improved": bool(improved), "true_time_worsened": bool(worsened),
                                "reward_improved_true_worsened": bool(improved and worsened)})
        truth_recheck_seconds = time.perf_counter() - t0
        direct_optimizer = optimize_starts(lambda angles: evaluator.hitting_time(density(angles)),
                                          candidates["theta"], config["exploitation"]["start_indices"], config["exploitation"])
        selected_proxy_run_index = proxy_optimization["selected_proxy_run_index"]
        selected_direct_run_index = int(np.argmin([r["best_score"] for r in direct_optimizer["runs"]]))
        exploitation = {"primary_method": primary_method, "proxy_optimization": proxy_optimization,
                        "post_freeze_truth_comparisons": comparisons,
                        "post_freeze_truth_check_seconds": truth_recheck_seconds,
                        "direct_truth_optimizer_comparator": direct_optimizer,
                        "same_per_start_query_budget": True,
                        "selected_proxy_run_index": selected_proxy_run_index,
                        "selected_proxy_true_time": comparisons[selected_proxy_run_index]["best_proxy_true_time"],
                        "selected_direct_run_index": selected_direct_run_index,
                        "oracle_best_proxy_run_true_time": min(r["best_proxy_true_time"] for r in comparisons),
                        "oracle_best_proxy_run_is_diagnostic_only": True,
                        "best_direct_optimizer_true_time": min(r["best_score"] for r in direct_optimizer["runs"]),
                        "reward_improved_true_worsened_count": sum(r["reward_improved_true_worsened"] for r in comparisons)}
    physical_checks = {}
    t0 = time.perf_counter()
    if item["split"] == "audit":
        indices = {"primary_selected": selections[primary_method]["selected_index"], "pool_best": int(np.argmin(truth))}
        checked = {}
        for label, index in indices.items():
            if index not in checked:
                checked[index] = direct_check(problem, evaluator, candidates["theta"][index], float(truth[index]))
            physical_checks[label] = {"candidate_index": index, **checked[index]}
        if exploitation is not None:
            proxy_run = proxy_optimization["runs"][exploitation["selected_proxy_run_index"]]
            physical_checks["proxy_optimized_selected"] = direct_check(
                problem, evaluator, proxy_run["best_theta"], exploitation["selected_proxy_true_time"])
            direct_run = exploitation["direct_truth_optimizer_comparator"]["runs"][exploitation["selected_direct_run_index"]]
            physical_checks["direct_optimized_selected"] = direct_check(
                problem, evaluator, direct_run["best_theta"], direct_run["best_score"])
        if not all(check["valid"] for check in physical_checks.values()):
            raise ArithmeticError("Audit selected/best candidate failed direct generator verification")
    check_seconds = time.perf_counter() - t0
    arrays = {"theta": candidates["theta"], "candidate_labels": candidates["labels"],
              "expectations": expectations, "derivatives": derivatives, "pair_distances": blocks,
              "target": observable.target, "times": np.asarray(config["times"], float),
              "true_times": truth, "scores": np.column_stack([scores[name] for name in config["methods"]])}
    archive_path = folder / "features" / (item["id"] + ".npz")
    with archive_path.with_suffix(".npz.tmp").open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    archive_path.with_suffix(".npz.tmp").replace(archive_path)
    timing = {"candidate_construction_seconds": candidate_seconds, "generator_build_seconds": build_seconds,
              "observable_precompute_seconds": observable.precompute_seconds,
              "cached_batch_all128_all5times_seconds": batch_seconds,
              "cached_serial_first8_all5times_seconds": serial_seconds,
              "direct_serial_first8_all5times_seconds": direct_seconds,
              "serial_benchmark_candidate_count": benchmark_count,
              "derivative_batch_seconds": derivative_seconds, "pair_distance_batch_seconds": block_seconds,
              "all_reward_scores_seconds": score_seconds, "truth_hitting_all128_seconds": truth_seconds,
              "direct_selected_best_checks_seconds": check_seconds,
              "query_regimes": "Batch128 and serial8 are separate regimes; serial cached/direct use identical states and times, including density validation.",
              "precompute_excluded_from_query_timings": True}
    record = {**item, "status": "scored", "config_sha256": config_hash, "source_fingerprints": fingerprints,
              "features_npz": str(archive_path.relative_to(folder)), "features_npz_sha256": sha(archive_path),
              "candidate_metadata": candidates["metadata"], "candidate_count": len(truth),
              "selections": selections, "progressive_screen": screening,
              "truth": {"reference_scope": "best_in_fixed_candidate_pool_not_global_teacher",
                        "pool_best_index": int(np.argmin(truth)), "pool_best_time": float(truth.min()),
                        "field_index": candidates["field_index"], "field_time": float(truth[candidates["field_index"]])},
              "horizon_diagnostic": {"16_over_pool_best_time": 16 / float(truth.min()),
                                     "16_over_primary_selected_time": None if primary_method is None else 16 / selections[primary_method]["selected_time"],
                                     "used_for_policy": False},
              "physics_diagnostics": problem.diagnostics, "cached_direct_feature_max_error": agreement,
              "single_query_reward_max_relative_error": fast_kernel_error,
              "physical_checks": physical_checks, "exploitation": exploitation,
              "timing": timing, "wall_seconds": time.perf_counter() - started,
              "nn_trained": False, "global_optimum_certified": False}
    write_json(folder / "records" / (item["id"] + ".json"), record)
    print(f"{item['id']}: scored128; poolbest={truth.min():.5g}; wall={record['wall_seconds']:.2f}s", flush=True)
    return record


def describe(values):
    values = np.asarray(values, float)
    return {"mean": float(values.mean()), "median": float(np.median(values)),
            "p90": float(np.quantile(values, .9)), "max": float(values.max()), "min": float(values.min())}


def _aggregate(records, choice, config):
    entries = [row["progressive_screen"] if choice == "progressive_screen" else row["selections"][choice] for row in records]
    ratios = np.array([entry["ratio_to_pool_best"] for entry in entries])
    field = np.array([entry["ratio_to_field"] for entry in entries])
    groups = sorted({row["group_id"] for row in records})
    logs = np.log(ratios)
    group_logs = np.array([np.mean([logs[i] for i, row in enumerate(records) if row["group_id"] == group]) for group in groups])
    boot = config["bootstrap"]
    draws = np.random.default_rng(boot["seed"]).integers(0, len(groups), size=(boot["resamples"], len(groups)))
    samples = np.exp(group_logs[draws].mean(axis=1))
    alpha = (1 - boot["confidence"]) / 2
    return {"cases": len(records), "hamiltonian_groups": len(groups), "regret": describe(ratios - 1),
            "ratio_to_pool_best": describe(ratios), "mean_log_ratio_to_pool_best": float(logs.mean()),
            "geometric_ratio_to_pool_best": float(np.exp(logs.mean())),
            "exploratory_group_bootstrap_geometric_ratio_ci": np.quantile(samples, [alpha, 1 - alpha]).tolist(),
            "within_5_percent_fraction": float(np.mean(ratios <= 1.05)),
            "ratio_to_field": describe(field), "geometric_speedup_over_field": float(np.exp(-np.log(field).mean())),
            "faster_than_field_count": int(np.sum(field < 1 - config["numerics"]["win_relative_tolerance"])),
            "reference_scope": "fixed_candidate_pool_not_global_teacher"}


def summarize(records, selection, config):
    splits = {split: [r for r in records if r["split"] == split] for split in ("development", "audit")}
    methods = {method: {split: _aggregate(rows, method, config) for split, rows in splits.items()} for method in config["methods"]}
    screening = {split: _aggregate(rows, "progressive_screen", config) for split, rows in splits.items()}
    for split, rows in splits.items():
        screening[split].update(all_nearbest_discarded_count=sum(r["progressive_screen"]["all_nearbest_discarded_before_final"] for r in rows),
                                mean_nearbest_recall_after_second_stage=float(np.mean([r["progressive_screen"]["stages"][-1]["nearbest_recall"] for r in rows])))
    exploits = [row for row in splits["audit"] if row["exploitation"] is not None]
    checks = [check for row in splits["audit"] for check in row["physical_checks"].values()]
    timing_keys = [key for key, value in records[0]["timing"].items() if key.endswith("_seconds")]
    costs = {key: describe([row["timing"][key] for row in records]) for key in timing_keys}
    return {"status": "completed", "primary_method": selection["primary_method"], "methods": methods,
            "progressive_screen": screening, "screening_cost_models": records[0]["progressive_screen"]["cost_models"],
            "audit_exploitation": {"case_ids": [row["id"] for row in exploits],
                "cases": len(exploits), "starts": sum(len(row["exploitation"]["post_freeze_truth_comparisons"]) for row in exploits),
                "reward_improved_true_worsened_count": sum(row["exploitation"]["reward_improved_true_worsened_count"] for row in exploits),
                "proxy_selected_over_direct_optimizer_best": describe([row["exploitation"]["selected_proxy_true_time"] / row["exploitation"]["best_direct_optimizer_true_time"] for row in exploits]),
                "proxy_optimization_seconds": sum(row["exploitation"]["proxy_optimization"]["wall_seconds"] for row in exploits),
                "direct_optimizer_seconds": sum(row["exploitation"]["direct_truth_optimizer_comparator"]["wall_seconds"] for row in exploits)},
            "costs": costs, "horizon16_over_audit_pool_best_time": describe([row["horizon_diagnostic"]["16_over_pool_best_time"] for row in splits["audit"]]),
            "physical_checks": {"count": len(checks), "all_valid": all(check["valid"] for check in checks),
                "max_threshold_residual": max(check["threshold_residual"] for check in checks),
                "max_direct_spectral_norm": max(sample["direct_spectral_norm"] for check in checks for sample in check["samples"])},
            "reference_scope": "Finite128candidate pool; no teacher optimum or NN claim",
            "uncertainty_scope": "Exploratory Hamiltonian-group bootstrap conditional on fixed development-selected reward",
            "backend_scope": "Exact dense small-n oracle; target Gibbs and full spectrum preprocessing included separately; no scalable patch implementation",
            "nn_trained": False}


def run(config_path):
    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text())
    validate_config(config)
    folder = (ROOT / config["output_directory"]).resolve()
    if not folder.is_relative_to((ROOT / "results").resolve()) or (folder.exists() and any(folder.iterdir())):
        raise ValueError("Use a new, empty run directory under results/")
    fingerprints, config_hash = source_hashes(), canonical_hash(config)
    design = make_design(config)
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("records", "features", "proxy_optimizations"):
        (folder / name).mkdir(exist_ok=True)
    write_json(folder / "config.json", config)
    write_json(folder / "design.json", design)
    manifest = {"schema_version": 1, "status": "development_evaluating", "experiment": config["experiment"],
                "config_sha256": config_hash, "config_file_sha256": sha(config_path),
                "source_fingerprints": fingerprints, "design_sha256": canonical_hash(design),
                "nn_trained": False, "audit_evaluated": False,
                "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                                "blas_thread_environment": {name: os.environ.get(name) for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")}}}
    write_json(folder / "manifest.json", manifest)
    started, records = time.perf_counter(), []
    try:
        for item in design:
            if item["split"] == "development":
                records.append(evaluate_case(item, config, folder, config_hash, fingerprints))
        selection = {**choose_primary(records, config), "status": "frozen_before_audit_features_or_truth",
                     "config_sha256": config_hash, "design_sha256": manifest["design_sha256"],
                     "source_fingerprints": fingerprints, "development_ids": [r["id"] for r in records],
                     "audit_case_ids": [item["id"] for item in design if _exploitation_case(item, config)],
                     "screening_policy": config["screening"], "exploitation_policy": config["exploitation"]}
        write_json(folder / "selection.json", selection)
        manifest.update(status="selection_frozen_before_audit", selection_sha256=sha(folder / "selection.json"))
        write_json(folder / "manifest.json", manifest)
        print("FROZEN primary reward: " + selection["primary_method"], flush=True)
        for item in design:
            if item["split"] == "audit":
                records.append(evaluate_case(item, config, folder, config_hash, fingerprints, selection["primary_method"]))
        summary = summarize(records, selection, config)
        summary["wall_seconds"] = time.perf_counter() - started
        write_json(folder / "summary.json", summary)
        if (source_hashes() != fingerprints or sha(config_path) != manifest["config_file_sha256"]
                or sha(folder / "selection.json") != manifest["selection_sha256"]):
            raise RuntimeError("Frozen sources/config/selection changed during the study")
        manifest.update(status="completed", audit_evaluated=True, records=len(records),
                        wall_seconds=summary["wall_seconds"], primary_method=selection["primary_method"])
        manifest["artifacts_sha256"] = {str(path.relative_to(folder)): sha(path) for path in sorted(folder.rglob("*"))
                                        if path.is_file() and path.name != "manifest.json" and not path.name.endswith(".tmp")}
        write_json(folder / "manifest.json", manifest)
        print(f"Completed {len(records)} instances; no NN trained; {summary['wall_seconds']:.2f}s", flush=True)
        return summary
    except Exception as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}", completed_records=len(records))
        write_json(folder / "manifest.json", manifest)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/reward_study_v1.json")
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
