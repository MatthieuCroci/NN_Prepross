"""Separate, bounded refinement of unresolved frozen edge/bulk teachers.

Original records and source files are never modified. Extra periodic grids and
joint-angle Nelder-Mead searches use the same physical objective and acceptance
tolerances. Agreement is a numerical resolution audit, not a global certificate.
"""

import copy
import hashlib
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize

from ..physics import build_problem
from .controls import _AngleEvaluator, verify_state, wrap_angles
from .data import canonical_hash
from .generate_data import SOURCE_NAMES as BASE_SOURCE_NAMES
from .teacher import (_check_specification, _comparison, _deduplicate, _distance,
                      _winner_provenance, search_torus)


ROOT = Path(__file__).resolve().parents[2]
SOURCE_NAMES = (*BASE_SOURCE_NAMES, "warmstart/edge_bulk/refine_teacher.py")
DEFAULT_EXTENSION_CONFIG = {
    "schema_version": 1,
    "additional_grid_intervals": [192, 384],
    "stop_when_adjacent_grids_agree_and_winner_verified": True,
    "acceptance_tolerances": "unchanged_from_base_config",
    "supplementary_refinement": {
        "method": "Nelder-Mead", "best_distinct_seed_count": 5,
        "seed_separation_radians": 0.001, "initial_simplex_step_radians": 0.02,
        "max_iterations": 1500, "max_evaluations": 4000,
        "angle_tolerance_from_base": True, "function_tolerance_from_base": True,
        "before_first_grid": True, "after_each_grid": True,
    },
}
_REFINABLE_REASONS = {
    "Finest two-angle scans disagree beyond tolerance",
    "Two-angle winning candidate lacks a converged checked local refinement",
}


def source_hashes():
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCE_NAMES}


def _candidate_records(runs):
    candidates = []
    for run in runs:
        candidates.append({"theta": run["theta_star"], "value": run["value_star"]})
        candidates.extend(run["minima"])
        if "best_achieved_candidate" in run:
            candidates.append(run["best_achieved_candidate"])
    return _deduplicate(candidates, tolerance=1e-7)


def _supplementary(evaluator, candidates, intervals, settings, policy):
    """Joint-angle refinement helps follow narrow valleys between grid lines."""
    selected = []
    for candidate in sorted(candidates, key=lambda item: (item["value"], *item["theta"])):
        if all(_distance(candidate["theta"], seed["theta"]) > policy["seed_separation_radians"]
               for seed in selected):
            selected.append(candidate)
        if len(selected) == policy["best_distinct_seed_count"]:
            break
    attempts = []
    for seed in selected:
        initial = wrap_angles(seed["theta"])
        initial_value = evaluator.time(initial)
        simplex_step = policy["initial_simplex_step_radians"]
        simplex = np.vstack([initial, initial + [simplex_step, 0], initial + [0, simplex_step]])
        result = minimize(evaluator.time, initial, method="Nelder-Mead", options={
            "initial_simplex": simplex,
            "xatol": float(settings.get("refinement_angle_tolerance", 1e-7)),
            "fatol": float(settings.get("refinement_function_tolerance", 1e-9)),
            "maxiter": policy["max_iterations"], "maxfev": policy["max_evaluations"],
        })
        theta = wrap_angles(result.x)
        value = evaluator.time(theta)
        offsets = [2 * np.pi / intervals / 32, 2 * np.pi / intervals / 128]
        probe_values = [evaluator.time(theta + offset * np.array([i, j]))
                        for offset in offsets for i in (-1, 0, 1)
                        for j in (-1, 0, 1) if i or j]
        tolerance = 1e-8 * max(1.0, abs(value))
        locally_checked = value <= min(probe_values) + tolerance
        attempts.append({
            "source": "extension_nelder_mead", "method": "Nelder-Mead",
            "seed_theta": initial.tolist(), "seed_value": initial_value,
            "theta": theta.tolist(), "value": value,
            "success": bool(result.success), "message": str(result.message),
            "evaluations": int(result.nfev), "iterations": int(result.nit),
            "initial_simplex": simplex.tolist(), "local_probe_offsets": offsets,
            "local_probe_minimum_value": min(probe_values),
            "local_probe_value_tolerance": tolerance,
            "local_probe_minimum_check": bool(locally_checked),
            "verified_local_minimum": bool(result.success and locally_checked),
        })
    return attempts


def _augment_search(search, supplementary, evaluator):
    """Combine achieved points using exactly the frozen search's tie tolerance."""
    search["before_supplementary_refinement"] = {
        name: copy.deepcopy(search[name]) for name in
        ("theta_star", "value_star", "winner_is_refined_minimum", "best_achieved_candidate", "minima")}
    search["supplementary_refinements"] = copy.deepcopy(supplementary)
    search["refinements"].extend(supplementary)
    for attempt in supplementary:
        search["achieved_candidates"].extend([
            {"theta": attempt["seed_theta"], "value": attempt["seed_value"], "source": "supplementary_seed"},
            {"theta": attempt["theta"], "value": attempt["value"], "source": "extension_nelder_mead"},
        ])
    key, value = min(evaluator.two_angle_cache.items(), key=lambda item: (item[1], *item[0]))
    best = {"theta": list(key), "value": value, "source": "best_evaluated_point"}
    tolerance = 1e-9 * max(1.0, abs(value))
    verified = [attempt for attempt in search["refinements"]
                if attempt["verified_local_minimum"] and attempt["value"] <= value + tolerance]
    winner = min(verified, key=lambda item: tuple(item["theta"])) if verified else best
    search.update(
        theta_star=list(winner["theta"]), value_star=float(winner["value"]),
        best_source=winner["source"], best_achieved_candidate=best,
        numeric_tie_tolerance=tolerance, winner_is_refined_minimum=bool(verified),
        minima=_deduplicate([{"theta": attempt["theta"], "value": attempt["value"],
                              "source": attempt["source"]}
                             for attempt in search["refinements"] if attempt["verified_local_minimum"]]),
        all_refinements_successful=all(attempt["success"] for attempt in search["refinements"]),
        failed_refinement_count=sum(not attempt["success"] for attempt in search["refinements"]))


def _validate_base(record, config, extension_config, fingerprints):
    if extension_config != DEFAULT_EXTENSION_CONFIG:
        raise ValueError("Unsupported refinement policy; approved maximum grid is 384")
    if record.get("status") != "rejected" or "refinement_extension" in record:
        raise ValueError("Refinement requires an original rejected record without a previous extension")
    reasons = record.get("rejection_reasons")
    if not reasons or not set(reasons) <= _REFINABLE_REASONS:
        raise ValueError("Only unresolved two-angle search convergence can be extended by this protocol")
    if record.get("config_sha256") != canonical_hash(config):
        raise ValueError("Base record configuration hash differs from the supplied original configuration")
    expected_sources = {name: fingerprints[name] for name in BASE_SOURCE_NAMES}
    if record.get("source_fingerprints") != expected_sources:
        raise ValueError("Base record source fingerprints differ from the frozen source bytes")
    parsed, epsilon = _check_specification(record["parameters"], config)
    if record.get("n") != 4 or record.get("epsilon") != epsilon:
        raise ValueError("Base record size/tolerance differs from the original configuration")
    if (not record["search_runs"] or record["search_runs"][-1]["intervals"] != 96
            or not record["shared_angle_reference"]["last_two_grids_agree"]
            or not record["shared_angle_reference"]["winner_is_refined_minimum"]
            or not record["independent_verification"]["valid"]
            or not record["shared_independent_verification"]["valid"]):
        raise ValueError("Require a completed 96-grid search and valid baseline physical/shared-reference audits")
    return parsed, epsilon


def refine_record(record, config, extension_config=None):
    """Return a new complete record while preserving the original argument.

    ``config`` is the original generation configuration, not an assembled v2
    dataset's metadata. The returned IDs, base configuration hash and source
    fingerprints remain unchanged. Assembly owns any subsequent dataset hashes.
    ``base_record_canonical_sha256`` hashes the parsed dictionary; it is not a
    hash of source-file bytes, which only the assembler can preserve separately.
    """
    started = time.perf_counter()
    original = copy.deepcopy(record)
    result = copy.deepcopy(record)
    policy = copy.deepcopy(DEFAULT_EXTENSION_CONFIG if extension_config is None else extension_config)
    fingerprints = source_hashes()
    metadata = {
        "base_record_canonical_sha256": canonical_hash(original),
        "base_record_snapshot": original,
        "extension_config": policy, "extension_config_sha256": canonical_hash(policy),
        "source_fingerprints": fingerprints, "added_grid_intervals": [],
        "grid_comparisons": [], "supplementary_before_first_grid": [],
        "global_optimum_certified": False,
    }
    result["refinement_extension"] = metadata
    result.update(status="rejected", theta_star=None, t_star=None, rejection_reasons=[],
                  stage="extension_specification")
    try:
        parsed, epsilon = _validate_base(original, config, policy, fingerprints)
        settings = config["teacher"]
        agreement = float(settings["time_agreement_tolerance_times_max_one_t"])
        alternative_tolerance = float(settings["retain_alternative_minima_relative_time_tolerance"])
        distance_tolerance = float(settings.get("verification_distance_tolerance", 1e-7))
        evolution_tolerance = float(settings.get("verification_evolution_tolerance", 1e-7))
        problem = build_problem(n=4, hx=parsed["hx_over_J"], hz=parsed["hz_over_J"], beta=parsed["beta_J"])
        metadata["rebuilt_physics_diagnostics"] = dict(problem.diagnostics)
        evaluator = _AngleEvaluator(problem, epsilon,
                                    float(settings.get("time_root_absolute_tolerance", 1e-9)),
                                    float(settings.get("time_root_relative_tolerance", 1e-10)))
        candidates = _candidate_records(result["search_runs"])
        shared = result["shared_angle_reference"]
        candidates.append({"theta": [shared["theta"], shared["theta"]], "value": shared["t_epsilon"]})
        pre = _supplementary(evaluator, candidates, policy["additional_grid_intervals"][0],
                             settings, policy["supplementary_refinement"])
        metadata["supplementary_before_first_grid"] = copy.deepcopy(pre)
        extras = [candidate["theta"] for candidate in candidates] + [attempt["theta"] for attempt in pre]
        pending_supplementary = list(pre)
        for intervals in policy["additional_grid_intervals"]:
            result["stage"] = "extension_periodic_search"
            search = search_torus(
                evaluator.time, intervals, extras,
                float(settings.get("refinement_angle_tolerance", 1e-7)),
                float(settings.get("refinement_function_tolerance", 1e-9)),
                settings.get("refinement_max_iterations", 300), settings.get("refinement_max_evaluations", 3000))
            post = _supplementary(evaluator, _candidate_records([search]), intervals,
                                  settings, policy["supplementary_refinement"])
            _augment_search(search, pending_supplementary + post, evaluator)
            pending_supplementary = []
            previous = result["search_runs"][-1]
            result["search_runs"].append(search)
            metadata["added_grid_intervals"].append(intervals)
            comparison = _comparison(previous, search, agreement)
            metadata["grid_comparisons"].append(comparison)
            result["quality"]["grid_comparisons"].append(comparison)
            provenance = _winner_provenance(result["search_runs"])
            extras += [item["theta"] for item in search["minima"]] + [search["theta_star"]]
            if comparison["agrees"] and provenance["verified"]:
                break
        theta, elapsed = search["theta_star"], search["value_star"]
        stable = comparison["agrees"]
        result["provisional_candidate"] = {"theta": theta, "t_epsilon": elapsed}
        result["grid_curve"] = {"angles": search["grid_angles"], "times": search["grid_values"],
                                "intervals": search["intervals"]}
        result["quality"].update(
            last_two_grids_agree=stable, winner_is_refined_minimum=provenance["verified"],
            winner_verification_provenance=provenance, carry_forward_candidates=True,
            all_refinements_successful=all(run["all_refinements_successful"] for run in result["search_runs"]),
            failed_refinement_count=sum(run["failed_refinement_count"] for run in result["search_runs"]),
            teacher_minus_shared_time=float(elapsed - shared["t_epsilon"]),
            shared_to_two_angle_time_ratio=float(shared["t_epsilon"] / elapsed) if elapsed > 0 else None)
        if not stable:
            result["rejection_reasons"].append("Finest two-angle scans disagree beyond tolerance")
        if not provenance["verified"]:
            result["rejection_reasons"].append("Two-angle winning candidate lacks a converged checked local refinement")
        if elapsed > shared["t_epsilon"] + agreement * max(1.0, elapsed):
            result["rejection_reasons"].append("Two-angle label is worse than its explicit shared-angle candidate")
        minima = _deduplicate([item for run in result["search_runs"] for item in run["minima"]])
        result["all_refined_minima"] = [{"theta": item["theta"], "t_epsilon": item["value"]} for item in minima]
        result["alternative_minima"] = [{"theta": item["theta"], "t_epsilon": item["value"]}
            for item in minima if item["value"] <= elapsed * (1 + alternative_tolerance)
            and _distance(item["theta"], theta) > 1e-5]
        result["alternatives"] = copy.deepcopy(result["alternative_minima"])
        result["stage"] = "extension_independent_verification"
        result["shared_independent_verification"] = verify_state(
            problem, evaluator, [shared["theta"], shared["theta"]], shared["t_epsilon"],
            distance_tolerance, evolution_tolerance, nearby=True)
        result["independent_verification"] = verify_state(
            problem, evaluator, theta, elapsed, distance_tolerance, evolution_tolerance, nearby=True)
        if not result["shared_independent_verification"]["valid"]:
            result["rejection_reasons"].append("Independent original-generator shared-reference check failed")
        if not result["independent_verification"]["valid"]:
            result["rejection_reasons"].append("Independent original-generator threshold/evolution check failed")
        metadata["evaluation_counts"] = {
            "distinct_two_angle_evaluations": len(evaluator.two_angle_cache),
            "state_hitting_time_evaluations": evaluator.state_evaluations,
            "spectral_distance_evaluations": evaluator.distance_evaluations}
        if source_hashes() != fingerprints or canonical_hash(record) != metadata["base_record_canonical_sha256"]:
            raise RuntimeError("Frozen sources or original record changed during refinement")
        if not result["rejection_reasons"]:
            result.update(status="accepted", theta_star=theta, t_star=elapsed, stage="extension_complete")
    except (ValueError, ArithmeticError, RuntimeError, KeyError, TypeError, np.linalg.LinAlgError) as error:
        result["rejection_reasons"].append(type(error).__name__ + ": " + str(error))
    metadata["wall_time_seconds"] = float(time.perf_counter() - started)
    result["wall_time_seconds"] = float(original.get("wall_time_seconds", 0.0) + metadata["wall_time_seconds"])
    return result
