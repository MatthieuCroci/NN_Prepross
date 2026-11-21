"""Audited two-angle teachers for four-qubit edge/bulk product preparation.

The objective is the actual trace-distance hitting time. Periodic grids and
multistart local searches provide achieved controls, never a global certificate.
Every rejected record keeps its available diagnostics and has no training label.
"""

import time

import numpy as np
from scipy.optimize import minimize

from ..physics import build_problem
from ..teacher import search_periodic
from .controls import _AngleEvaluator, check_physics, finite_real, verify_state, wrap_angles


def _distance(left, right):
    return float(np.max(np.abs(wrap_angles(np.asarray(left) - np.asarray(right)))))


def _deduplicate(candidates, tolerance=1e-5):
    result = []
    for item in sorted(candidates, key=lambda candidate: (candidate["value"], *candidate["theta"])):
        if all(_distance(item["theta"], other["theta"]) > tolerance for other in result):
            result.append(item)
    return result


def search_torus(objective, intervals, extra_angles=(), angle_tolerance=1e-7,
                 function_tolerance=1e-9, max_iterations=300, max_evaluations=3000):
    """Scan a periodic square and refine all detected eight-neighbor minima.

    Powell searches are unbounded in the unwrapped coordinates. The objective
    receives wrapped angles, so a minimum at either seam is an ordinary basin.
    Failed refinements remain achieved candidates; acceptance later requires a
    converged, locally checked final winner, not convergence of every attempt.
    """
    if (isinstance(intervals, bool) or not isinstance(intervals, (int, np.integer))
            or intervals < 4):
        raise ValueError("intervals must be an integer >= 4")
    if (not np.isfinite([angle_tolerance, function_tolerance]).all()
            or min(angle_tolerance, function_tolerance) <= 0):
        raise ValueError("Refinement tolerances must be finite and positive")
    if any(isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0
           for value in (max_iterations, max_evaluations)):
        raise ValueError("Refinement limits must be positive integers")
    cache = {}

    def value(theta):
        theta = wrap_angles(theta)
        if theta.shape != (2,):
            raise ValueError("Torus objective requires two angles")
        key = tuple(float(angle) for angle in theta)
        if key not in cache:
            evaluated = float(objective(theta))
            if not np.isfinite(evaluated):
                raise ArithmeticError("Torus objective returned a nonfinite value")
            cache[key] = evaluated
        return cache[key]

    step = 2 * np.pi / intervals
    grid = -np.pi + step * np.arange(intervals)
    values = np.array([[value([edge, bulk]) for bulk in grid] for edge in grid])
    neighbors = [np.roll(values, shift=(i, j), axis=(0, 1))
                 for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]
    local = np.logical_and.reduce([values <= neighbor for neighbor in neighbors])
    strict = np.logical_or.reduce([values < neighbor for neighbor in neighbors])
    indices = np.argwhere(local & strict)
    if not len(indices):
        indices = np.array([np.unravel_index(np.argmin(values), values.shape)])
    seeds = [{"theta": [float(grid[i]), float(grid[j])], "source": "grid_local_minimum",
              "grid_index": [int(i), int(j)]} for i, j in indices]
    for angles in extra_angles:
        angles = wrap_angles(angles)
        if angles.shape != (2,):
            raise ValueError("extra_angles must contain two-angle vectors")
        if all(_distance(angles, item["theta"]) > 1e-7 for item in seeds):
            seeds.append({"theta": angles.tolist(), "source": "explicit_candidate", "grid_index": None})
    attempts, candidates = [], []
    grid_best = np.unravel_index(np.argmin(values), values.shape)
    candidates.append({"theta": [float(grid[grid_best[0]]), float(grid[grid_best[1]])],
                       "value": float(values[grid_best]), "source": "best_grid_point"})

    def refine(seed, direction_step):
        initial = np.asarray(seed["theta"])
        initial_value = value(initial)
        result = minimize(value, initial, method="Powell", options={
            "xtol": angle_tolerance, "ftol": function_tolerance,
            "maxiter": int(max_iterations), "maxfev": int(max_evaluations),
            "direc": direction_step * np.eye(2),
        })
        theta = wrap_angles(result.x)
        final_value = value(theta)
        local_tolerance = 1e-8 * max(1.0, abs(final_value))
        offsets = [step / 32, step / 128]
        probe_values = [value(theta + offset * np.array([i, j]))
                        for offset in offsets for i in (-1, 0, 1)
                        for j in (-1, 0, 1) if i or j]
        local_check = final_value <= min(probe_values) + local_tolerance
        attempt = {
            "seed_theta": initial.tolist(), "source": seed["source"],
            "grid_index": seed.get("grid_index"), "seed_value": initial_value,
            "theta": theta.tolist(), "value": final_value,
            "success": bool(result.success), "message": str(result.message),
            "evaluations": int(result.nfev), "iterations": int(result.nit),
            "initial_direction_step": float(direction_step),
            "local_probe_offsets": offsets, "local_probe_minimum_value": min(probe_values),
            "local_probe_value_tolerance": local_tolerance,
            "local_probe_minimum_check": bool(local_check),
            "verified_local_minimum": bool(result.success and local_check),
        }
        attempts.append(attempt)
        candidates.extend([
            {"theta": initial.tolist(), "value": initial_value, "source": "evaluated_seed"},
            {"theta": theta.tolist(), "value": final_value,
             "source": "local_refinement", "refinement_success": bool(result.success)},
        ])

    def choose():
        # Retain the best of every objective call, including probes and points
        # visited inside an unsuccessful optimizer, not only its returned point.
        key, evaluated = min(cache.items(), key=lambda item: (item[1], *item[0]))
        achieved = {"theta": list(key), "value": evaluated, "source": "best_evaluated_point"}
        tie_tolerance = 1e-9 * max(1.0, abs(achieved["value"]))
        verified = [item for item in attempts if item["verified_local_minimum"]
                    and item["value"] <= achieved["value"] + tie_tolerance]
        # Resolve numerical ties deterministically, preferring a verified local
        # minimum over an unrefined seed with an indistinguishable root value.
        winner = min(verified, key=lambda item: tuple(item["theta"])) if verified else achieved
        return winner, achieved, bool(verified), tie_tolerance

    for seed in seeds:
        refine(seed, step)
    winner, achieved, verified, tie_tolerance = choose()
    if not verified:
        refine({"theta": achieved["theta"], "source": "winning_candidate_retry"}, step / 4)
        winner, achieved, verified, tie_tolerance = choose()
    minima = _deduplicate([
        {"theta": item["theta"], "value": item["value"], "source": item["source"]}
        for item in attempts if item["verified_local_minimum"]])
    return {
        "intervals": int(intervals), "theta_star": list(winner["theta"]),
        "value_star": float(winner["value"]), "best_source": winner["source"],
        "best_achieved_candidate": achieved, "numeric_tie_tolerance": tie_tolerance,
        "winner_is_refined_minimum": verified, "minima": minima,
        "refinements": attempts, "achieved_candidates": candidates,
        "all_refinements_successful": all(item["success"] for item in attempts),
        "failed_refinement_count": sum(not item["success"] for item in attempts),
        "objective_evaluations": len(cache), "grid_angles": grid.tolist(),
        "grid_values": values.tolist(), "global_optimum_certified": False,
    }


def _check_specification(parameters, config):
    names = ("hx_over_J", "hz_over_J", "beta_J")
    if not isinstance(parameters, dict) or set(parameters) != set(names):
        raise ValueError("parameters must contain exactly hx_over_J, hz_over_J, beta_J")
    array = finite_real([parameters[name] for name in names], "parameters")
    parsed = dict(zip(names, array.tolist()))
    if parsed["beta_J"] <= 0:
        raise ValueError("beta_J must be positive")
    epsilon = check_physics(config["physics"])
    if config["control"].get("ansatz") != "edge_bulk_Ry_n4":
        raise ValueError("Teacher requires edge_bulk_Ry_n4")
    if config["control"].get("initial_state") != "all_zero_pure_product":
        raise ValueError("Teacher requires the all-zero initial state")
    if config["control"].get("site_angle_indices", [0, 1, 1, 0]) != [0, 1, 1, 0]:
        raise ValueError("Edge/bulk sites must be ordered [edge, bulk, bulk, edge]")
    if config["teacher"].get("objective") != "actual_trace_distance_hitting_time":
        raise ValueError("Teacher must optimize actual trace-distance hitting time")
    for key, value in parsed.items():
        bounds = finite_real(config["input_bounds"][key], "input_bounds")
        if bounds.shape != (2,) or bounds[0] > bounds[1]:
            raise ValueError("Invalid input bounds: " + key)
        if not bounds[0] - 1e-12 <= value <= bounds[1] + 1e-12:
            raise ValueError("Parameter outside configured input bounds: " + key)
    return parsed, epsilon


def _grids(settings, names, defaults):
    values = [settings.get(name, default) for name, default in zip(names, defaults)]
    if (any(isinstance(value, bool) or not isinstance(value, int) or value < 4 for value in values)
            or any(left >= right for left, right in zip(values[:-1], values[1:]))):
        raise ValueError("Search grids must be strictly increasing integers >= 4")
    return values


def _comparison(previous, current, agreement):
    difference = abs(current["value_star"] - previous["value_star"])
    threshold = agreement * max(1.0, current["value_star"])
    return {"previous_intervals": previous["intervals"], "current_intervals": current["intervals"],
            "absolute_time_difference": difference, "allowed_difference": threshold,
            "agrees": bool(difference <= threshold)}


def _winner_provenance(search_runs):
    """Keep exact successful-refinement evidence for a carried candidate.

    A finer search can retain an earlier, better candidate while its own new
    refinement stops at a nearby angle. That does not invalidate the earlier
    convergence/local-probe check. Inherited evidence requires identical angle
    coordinates and objective value; no angular or time tolerance is enlarged.
    The last stage's original verification flag is retained separately.
    """
    final = search_runs[-1]
    theta, value = np.asarray(final["theta_star"]), final["value_star"]
    evidence = []
    for run_index, run in enumerate(search_runs):
        for attempt_index, attempt in enumerate(run["refinements"]):
            if (attempt["verified_local_minimum"]
                    and np.array_equal(np.asarray(attempt["theta"]), theta)
                    and attempt["value"] == value):
                evidence.append({"search_run_index": run_index,
                                 "intervals": run["intervals"],
                                 "refinement_index": attempt_index,
                                 "theta": attempt["theta"], "t_epsilon": attempt["value"]})
    current = bool(final["winner_is_refined_minimum"])
    return {"verified": bool(current or evidence),
            "last_search_winner_is_refined_minimum": current,
            "exact_matching_verified_refinements": evidence,
            "inherited_verification_used": bool(not current and evidence)}


def solve_instance(parameters, config):
    """Return a complete JSON-compatible accepted/rejected record, without I/O."""
    started = time.perf_counter()
    record = {
        "status": "rejected", "rejection_reasons": [], "parameters": {},
        "theta_star": None, "t_star": None, "shared_time": None,
        "global_optimum_certified": False, "search_runs": [], "shared_search_runs": [],
        "quality": {}, "alternative_minima": [], "alternatives": [], "stage": "specification",
    }
    try:
        parsed, epsilon = _check_specification(parameters, config)
        record["parameters"], record["epsilon"] = parsed, epsilon
        settings = config["teacher"]
        grids = _grids(settings, ("grid_intervals", "audit_grid_intervals", "fallback_grid_intervals"),
                       (24, 48, 96))
        shared_grids = _grids(settings, ("shared_grid_intervals", "shared_audit_grid_intervals"), (360, 720))
        shared_grids.append(2 * shared_grids[-1])
        agreement = float(settings.get("time_agreement_tolerance_times_max_one_t", 1e-4))
        alternative_tolerance = float(settings.get("retain_alternative_minima_relative_time_tolerance", 0.01))
        angle_tolerance = float(settings.get("refinement_angle_tolerance", 1e-7))
        function_tolerance = float(settings.get("refinement_function_tolerance", 1e-9))
        root_xtol = float(settings.get("time_root_absolute_tolerance", 1e-9))
        root_rtol = float(settings.get("time_root_relative_tolerance", 1e-10))
        distance_tolerance = float(settings.get("verification_distance_tolerance", 1e-7))
        evolution_tolerance = float(settings.get("verification_evolution_tolerance", 1e-7))
        tolerances = [agreement, alternative_tolerance, angle_tolerance, function_tolerance,
                      root_xtol, root_rtol, distance_tolerance, evolution_tolerance]
        if (not np.isfinite(tolerances).all() or min(tolerances) < 0
                or min(agreement, angle_tolerance, function_tolerance, root_xtol,
                       distance_tolerance, evolution_tolerance) <= 0
                or root_rtol < 4 * np.finfo(float).eps):
            raise ValueError("Invalid numerical audit tolerances")
        record["quality"]["tolerances"] = {
            "grid_time_agreement_times_max_one_t": agreement,
            "alternative_minima_relative_time": alternative_tolerance,
            "refinement_angle": angle_tolerance, "refinement_function": function_tolerance,
            "hitting_time_absolute": root_xtol, "hitting_time_relative": root_rtol,
            "independent_distance": distance_tolerance,
            "independent_evolution_frobenius": evolution_tolerance,
            "nearby_time_relative_offset": 1e-3, "nearby_time_absolute_floor": 1e-6,
        }
        record["stage"] = "physics"
        problem = build_problem(n=4, hx=parsed["hx_over_J"], hz=parsed["hz_over_J"], beta=parsed["beta_J"])
        record["diagnostics"] = dict(problem.diagnostics)
        record["min_gibbs_eigenvalue"] = float(problem.gibbs_eigenvalues.min())
        evaluator = _AngleEvaluator(problem, epsilon, root_xtol, root_rtol)
        field = float(np.arctan2(parsed["hx_over_J"], parsed["hz_over_J"]))
        shared_extras = [0.0, np.pi / 2, np.pi, field]
        record["stage"] = "shared_angle_reference"
        shared_comparisons = []
        for intervals in shared_grids:
            shared = search_periodic(evaluator.shared_time, intervals, shared_extras,
                                     min(angle_tolerance, 1e-9))
            record["shared_search_runs"].append(shared)
            shared_extras += [item["theta"] for item in shared["minima"]] + [shared["theta_star"]]
            shared_provenance = _winner_provenance(record["shared_search_runs"])
            if len(record["shared_search_runs"]) > 1:
                comparison = _comparison(record["shared_search_runs"][-2], shared, agreement)
                shared_comparisons.append(comparison)
                if comparison["agrees"] and shared_provenance["verified"]:
                    break
        shared_stable = shared_comparisons[-1]["agrees"]
        record["shared_angle_reference"] = {
            "theta": shared["theta_star"], "t_epsilon": shared["value_star"],
            "last_two_grids_agree": shared_stable,
            "winner_is_refined_minimum": shared_provenance["verified"],
            "verification_provenance": shared_provenance,
            "global_optimum_certified": False,
        }
        record["shared_time"] = shared["value_star"]
        record["quality"]["shared_grid_comparisons"] = shared_comparisons
        if not shared_stable:
            record["rejection_reasons"].append("Finest shared-angle scans disagree beyond tolerance")
        if not shared_provenance["verified"]:
            record["rejection_reasons"].append("Shared-angle winning candidate lacks a converged local refinement")
        extras = [[theta, theta] for theta in (0.0, np.pi / 2, np.pi, field, shared["theta_star"])]
        # Boundary-aware product-energy direction is only a starting candidate;
        # the actual optimization still uses relaxation time.
        extras.append([float(np.arctan2(parsed["hx_over_J"], parsed["hz_over_J"] + degree))
                       for degree in (1, 2)])
        record["stage"] = "two_angle_periodic_search"
        comparisons = []
        for intervals in grids:
            search = search_torus(
                evaluator.time, intervals, extras, angle_tolerance, function_tolerance,
                settings.get("refinement_max_iterations", 300),
                settings.get("refinement_max_evaluations", 3000))
            record["search_runs"].append(search)
            extras += [item["theta"] for item in search["minima"]] + [search["theta_star"]]
            winner_provenance = _winner_provenance(record["search_runs"])
            if len(record["search_runs"]) > 1:
                comparison = _comparison(record["search_runs"][-2], search, agreement)
                comparisons.append(comparison)
                if comparison["agrees"] and winner_provenance["verified"]:
                    break
        stable = comparisons[-1]["agrees"]
        theta, elapsed = search["theta_star"], search["value_star"]
        record["provisional_candidate"] = {"theta": theta, "t_epsilon": elapsed}
        record["grid_curve"] = {"angles": search["grid_angles"], "times": search["grid_values"],
                                "intervals": search["intervals"]}
        record["quality"].update({
            "grid_comparisons": comparisons, "last_two_grids_agree": stable,
            "carry_forward_candidates": True,
            "winner_is_refined_minimum": winner_provenance["verified"],
            "winner_verification_provenance": winner_provenance,
            "all_refinements_successful": all(run["all_refinements_successful"] for run in record["search_runs"]),
            "failed_refinement_count": sum(run["failed_refinement_count"] for run in record["search_runs"]),
            "teacher_minus_shared_time": float(elapsed - shared["value_star"]),
            "shared_to_two_angle_time_ratio": float(shared["value_star"] / elapsed) if elapsed > 0 else None,
        })
        if not stable:
            record["rejection_reasons"].append("Finest two-angle scans disagree beyond tolerance")
        if not winner_provenance["verified"]:
            record["rejection_reasons"].append("Two-angle winning candidate lacks a converged checked local refinement")
        if elapsed > shared["value_star"] + agreement * max(1.0, elapsed):
            record["rejection_reasons"].append("Two-angle label is worse than its explicit shared-angle candidate")
        minima = _deduplicate([item for run in record["search_runs"] for item in run["minima"]])
        record["all_refined_minima"] = [{"theta": item["theta"], "t_epsilon": item["value"]} for item in minima]
        record["alternative_minima"] = [
            {"theta": item["theta"], "t_epsilon": item["value"]} for item in minima
            if item["value"] <= elapsed * (1 + alternative_tolerance)
            and _distance(item["theta"], theta) > 1e-5]
        record["alternatives"] = list(record["alternative_minima"])
        record["stage"] = "independent_verification"
        shared_verification = verify_state(
            problem, evaluator, [shared["theta_star"], shared["theta_star"]], shared["value_star"],
            distance_tolerance, evolution_tolerance, nearby=True)
        record["shared_independent_verification"] = shared_verification
        if not shared_verification["valid"]:
            record["rejection_reasons"].append("Independent original-generator shared-reference check failed")
        verification = verify_state(problem, evaluator, theta, elapsed,
                                    distance_tolerance, evolution_tolerance, nearby=True)
        record["independent_verification"] = verification
        if not verification["valid"]:
            record["rejection_reasons"].append("Independent original-generator threshold/evolution check failed")
        record["evaluation_counts"] = {
            "distinct_two_angle_evaluations": len(evaluator.two_angle_cache),
            "state_hitting_time_evaluations": evaluator.state_evaluations,
            "spectral_distance_evaluations": evaluator.distance_evaluations,
        }
        if not record["rejection_reasons"]:
            record.update(status="accepted", theta_star=theta, t_star=elapsed, stage="complete")
    except (ValueError, ArithmeticError, RuntimeError, KeyError, TypeError, np.linalg.LinAlgError) as exc:
        record["rejection_reasons"].append(type(exc).__name__ + ": " + str(exc))
    record["wall_time_seconds"] = float(time.perf_counter() - started)
    return record
