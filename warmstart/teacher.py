"""Audited small-system labels for one shared Ry preparation angle.

The teacher minimizes actual trace-distance hitting time. A periodic scan and
local refinement give an achieved control, not a certified global optimum.
Rejected instances retain their diagnostics and must not become training labels.
All state vectors and generators used here are classical reference calculations.
"""

import time

import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq, minimize, minimize_scalar

from .physics import build_problem, product_density


def wrap_angle(theta):
    """Canonical representative in [-pi, pi)."""
    return float((float(theta) + np.pi) % (2 * np.pi) - np.pi)


def _angle_distance(left, right):
    return abs(wrap_angle(left - right))


def _unique_candidates(candidates, angle_tolerance=1e-6):
    unique = []
    for candidate in sorted(candidates, key=lambda item: (item["value"], item["theta"])):
        if all(_angle_distance(candidate["theta"], other["theta"]) > angle_tolerance
               for other in unique):
            unique.append(candidate)
    return unique


def search_periodic(objective, intervals, extra_angles=(0.0, np.pi / 2, np.pi),
                    angle_tolerance=1e-9):
    """Scan the full circle and refine every detected minimum, including the seam.

    ``objective`` is a finite real scalar function of a periodic angle. Bounded
    refinements use unwrapped brackets; the objective always receives a wrapped
    angle. Explicit candidates are evaluated and refined too, so a failed or
    inferior refinement cannot discard an already achieved control. All attempts
    are recorded. Agreement between grids is a resolution audit, not a proof of
    global optimality or of unimodality inside each refinement bracket.
    """
    if isinstance(intervals, bool) or not isinstance(intervals, (int, np.integer)) or intervals < 4:
        raise ValueError("intervals must be an integer >= 4")
    if not np.isfinite(angle_tolerance) or angle_tolerance <= 0:
        raise ValueError("angle_tolerance must be finite and positive")
    cache = {}

    def value(theta):
        theta = wrap_angle(theta)
        if theta not in cache:
            result = float(objective(theta))
            if not np.isfinite(result):
                raise ArithmeticError("Periodic objective returned a nonfinite value")
            cache[theta] = result
        return cache[theta]

    step = 2 * np.pi / intervals
    angles = -np.pi + step * np.arange(intervals)
    values = np.array([value(theta) for theta in angles])
    left, right = np.roll(values, 1), np.roll(values, -1)
    indices = np.flatnonzero((values <= left) & (values <= right)
                             & ((values < left) | (values < right)))
    # A constant grid still has a valid achieved candidate. Refinement does not
    # establish that the continuous function is constant between grid points.
    if not len(indices):
        indices = np.array([int(np.argmin(values))])
    seeds = [{"theta": float(angles[i]), "source": "grid_local_minimum",
              "grid_index": int(i)} for i in indices]
    for theta in extra_angles:
        if not np.isfinite(theta):
            raise ValueError("extra_angles must be finite")
        theta = wrap_angle(theta)
        if not any(_angle_distance(theta, seed["theta"]) < 1e-12 for seed in seeds):
            seeds.append({"theta": theta, "source": "explicit_candidate", "grid_index": None})

    attempts, candidates = [], []
    for seed in seeds:
        center = seed["theta"]
        initial_value = value(center)
        result = minimize_scalar(value, bounds=(center - step, center + step),
                                 method="bounded",
                                 options={"xatol": angle_tolerance, "maxiter": 200})
        theta = wrap_angle(result.x)
        refined_value = value(theta)
        # An explicit seed can lie on a monotone part of the curve: the bounded
        # optimizer then stops at its artificial bracket edge. Retain that
        # achieved candidate, but do not call it an alternative local minimum.
        probe = step / 16
        local_tolerance = 1e-9 * max(1.0, abs(refined_value))
        locally_minimal = (refined_value <= value(theta - probe) + local_tolerance
                           and refined_value <= value(theta + probe) + local_tolerance)
        attempt = {"seed_theta": center, "source": seed["source"],
                   "grid_index": seed["grid_index"],
                   "unwrapped_bracket": [center - step, center + step],
                   "seed_value": initial_value, "theta": theta,
                   "value": refined_value, "success": bool(result.success),
                   "message": str(result.message), "evaluations": int(result.nfev),
                   "local_probe_minimum_check": bool(locally_minimal),
                   "verified_local_minimum": bool(result.success and locally_minimal),
                   "local_probe_offset": probe, "local_probe_value_tolerance": local_tolerance}
        attempts.append(attempt)
        candidates.append({"theta": center, "value": initial_value,
                           "source": "evaluated_seed", "refinement_success": bool(result.success)})
        if result.success:
            candidates.append({"theta": theta, "value": refined_value,
                               "source": "local_refinement", "refinement_success": True})
    best_grid = int(np.argmin(values))
    candidates.append({"theta": wrap_angle(angles[best_grid]),
                       "value": float(values[best_grid]), "source": "best_grid_point",
                       "refinement_success": None})
    best = min(candidates, key=lambda item: (item["value"], item["theta"]))
    refined_minima = _unique_candidates([
        {"theta": item["theta"], "value": item["value"], "source": item["source"]}
        for item in attempts if item["success"] and item["local_probe_minimum_check"]])
    winner_is_refined_minimum = any(
        _angle_distance(best["theta"], item["theta"]) <= 1e-6
        and abs(best["value"] - item["value"]) <= 1e-8 * max(1.0, abs(best["value"]))
        for item in refined_minima)
    return {"intervals": int(intervals), "theta_star": best["theta"],
            "value_star": best["value"], "best_source": best["source"],
            "winner_is_refined_minimum": bool(winner_is_refined_minimum),
            "minima": refined_minima, "refinements": attempts,
            "all_refinements_successful": all(item["success"] for item in attempts),
            "objective_evaluations": len(cache), "grid_angles": angles.tolist(),
            "grid_values": values.tolist(), "angle_tolerance": float(angle_tolerance),
            "global_optimum_certified": False}


class _Evaluator:
    """Cache coefficients per state and shared-angle evaluations across grid audits."""

    def __init__(self, problem, epsilon, xtol, rtol):
        self.problem, self.epsilon = problem, epsilon
        self.xtol, self.rtol = xtol, rtol
        self.scaled_modes = problem.scale.reshape(-1, 1) * problem.modes
        self.angle_cache = {}
        self.distance_evaluations = 0
        self.state_evaluations = 0

    def energy_delta(self, coefficients, elapsed):
        return (self.scaled_modes @ (np.exp(-elapsed * self.problem.decay_rates)
                                     * coefficients)).reshape(2 ** self.problem.n, -1)

    def distance(self, coefficients, elapsed):
        self.distance_evaluations += 1
        delta = self.energy_delta(coefficients, elapsed)
        hermitian_error = np.linalg.norm(delta - delta.conj().T)
        if not np.isfinite(delta).all() or hermitian_error > 1e-8:
            raise ArithmeticError("Spectral evolution produced a nonfinite/non-Hermitian residual")
        return float(np.abs(np.linalg.eigvalsh((delta + delta.conj().T) / 2)).sum() / 2)

    def hitting_time(self, rho):
        self.state_evaluations += 1
        coefficients = self.problem.coefficients(rho)
        if self.distance(coefficients, 0) <= self.epsilon:
            return 0.0
        upper = 1.0 / self.problem.gap
        for _ in range(40):
            if self.distance(coefficients, upper) <= self.epsilon:
                root = brentq(lambda elapsed: self.distance(coefficients, elapsed) - self.epsilon,
                              0.0, upper, xtol=self.xtol, rtol=self.rtol)
                return float(root)
            upper *= 2
        raise ArithmeticError("Could not bracket trace-distance hitting time")

    def shared_rho(self, theta):
        return product_density(np.tile([wrap_angle(theta), 0.0], (self.problem.n, 1)))

    def shared_time(self, theta):
        theta = wrap_angle(theta)
        if theta not in self.angle_cache:
            self.angle_cache[theta] = self.hitting_time(self.shared_rho(theta))
        return self.angle_cache[theta]


def _mean_field(problem, seed):
    """Seven-start product-energy minimization, distinct from the time objective.

    Individual real Ry angles are allowed here: this practical pure-state
    baseline is not restricted to the teacher's single shared angle.
    """
    n, hx, hz = problem.n, problem.hx, problem.hz
    field_angle = np.arctan2(hx, hz)
    degree = np.full(n, 2.0)
    degree[0] -= 1
    degree[-1] -= 1
    rng = np.random.default_rng(seed)
    starts = [np.zeros(n), np.full(n, np.pi), np.full(n, np.pi / 2),
              np.full(n, field_angle), np.arctan2(hx, hz + degree),
              rng.uniform(-np.pi, np.pi, n), rng.uniform(-np.pi, np.pi, n)]

    def energy_gradient(theta):
        sine, cosine = np.sin(theta), np.cos(theta)
        energy = -np.dot(cosine[:-1], cosine[1:]) - hx * sine.sum() - hz * cosine.sum()
        neighbors = np.r_[0.0, cosine[:-1]] + np.r_[cosine[1:], 0.0]
        gradient = sine * (neighbors + hz) - hx * cosine
        return float(energy), gradient

    runs = []
    for initial in starts:
        result = minimize(energy_gradient, initial, jac=True, method="L-BFGS-B",
                          options={"maxiter": 300, "ftol": 1e-13, "gtol": 1e-9})
        # Keep an achieved initial state if a local optimization does worse.
        initial_energy = energy_gradient(initial)[0]
        theta = result.x if np.isfinite(result.fun) and result.fun <= initial_energy else initial
        theta = np.array([wrap_angle(angle) for angle in theta])
        runs.append({"angles": theta.tolist(), "energy": energy_gradient(theta)[0],
                     "initial_energy": initial_energy, "success": bool(result.success),
                     "message": str(result.message), "evaluations": int(result.nfev)})
    best = min(runs, key=lambda item: item["energy"])
    theta = np.asarray(best["angles"])
    rho = product_density(np.column_stack([theta, np.zeros(n)]))
    return rho, {"method": "seven_start_individual_Ry_product_energy_minimization",
                 "global_optimum_certified": False, "runs": runs,
                 "energy": best["energy"], "angles": best["angles"],
                 "at_least_one_optimizer_converged": any(run["success"] for run in runs)}


def _baseline_records(problem, evaluator, seed):
    n, hx, hz, beta = problem.n, problem.hx, problem.hz, problem.beta
    field_angle = float(np.arctan2(hx, hz))
    records = {}
    for name, theta in [("zero", 0.0), ("plus", np.pi / 2),
                        ("one", np.pi), ("field_aligned", field_angle)]:
        records[name] = {"category": "pure", "within_shared_ry_ansatz": True,
                         "theta": wrap_angle(theta), "t_epsilon": evaluator.shared_time(theta)}
    zero, one = evaluator.shared_rho(0.0), evaluator.shared_rho(np.pi)
    field_norm = float(np.hypot(hx, hz))
    local = np.eye(2, dtype=complex) / 2
    if field_norm > 0:
        x = np.array([[0, 1], [1, 0]], dtype=complex)
        z = np.diag([1.0, -1.0])
        local += np.tanh(beta * field_norm) * (hx * x + hz * z) / (2 * field_norm)
    thermal = np.ones((1, 1), dtype=complex)
    for _ in range(n):
        thermal = np.kron(thermal, local)
    for name, rho in [("maximally_mixed", np.eye(2 ** n) / (2 ** n)),
                      ("onsite_thermal", thermal), ("balanced_zeros_ones", (zero + one) / 2)]:
        records[name] = {"category": "mixed", "within_shared_ry_ansatz": False,
                         "t_epsilon": evaluator.hitting_time(rho)}
    mean_field_rho, details = _mean_field(problem, seed)
    records["interacting_meanfield"] = {
        "category": "pure", "within_shared_ry_ansatz": False,
        "t_epsilon": evaluator.hitting_time(mean_field_rho), "optimization": details}
    return records


def _check_specification(parameters, config):
    expected_features = ("hx_over_J", "hz_over_J", "beta_J")
    if set(parameters) != set(expected_features):
        raise ValueError("parameters must contain exactly hx_over_J, hz_over_J, beta_J")
    parsed = {key: float(parameters[key]) for key in expected_features}
    if not np.isfinite(list(parsed.values())).all():
        raise ValueError("parameters must be finite")
    required_physics = {
        "family": "uniform_nearest_neighbor_mixed_field_ising", "boundary": "open",
        "coupling_J": 1.0, "training_n": 3, "sampler": "gaussian_kms_v1",
        "proposal_normalization": "local_xyz_over_sqrt_3n",
        "filter_fhat": "exp(-beta_omega/4-(beta_omega)^2/8)"}
    for key, value in required_physics.items():
        if config["physics"].get(key) != value:
            raise ValueError("Unsupported fixed physics specification: " + key)
    if config["control"].get("ansatz") != "same_Ry_angle_on_every_site":
        raise ValueError("Teacher requires one shared Ry angle")
    if config["control"].get("initial_state") != "all_zero_pure_product":
        raise ValueError("Teacher requires all-zero initial state")
    if config["teacher"].get("objective") != "actual_trace_distance_hitting_time":
        raise ValueError("Teacher must optimize actual trace-distance hitting time")
    for key, value in parsed.items():
        lower, upper = config["input_bounds"][key]
        if not lower - 1e-12 <= value <= upper + 1e-12:
            raise ValueError("Parameter outside configured input bounds: " + key)
    return parsed


def solve_instance(parameters, config):
    """Return a JSON-serializable accepted/rejected teacher record.

    The caller assigns sample IDs and split membership. This function never
    writes files, changes the sampler, or silently substitutes a failed label.
    Numerical failures return status='rejected' with reasons and available audit
    data. Coarse-grid candidates are retained in finer scans so a known achieved
    control cannot be lost; refinement/scan stability does not certify optimality.
    """
    started = time.perf_counter()
    record = {"status": "rejected", "rejection_reasons": [],
              "parameters": {}, "theta_star": None, "t_star": None,
              "global_optimum_certified": False, "search_runs": [],
              "alternative_minima": [], "quality": {}, "stage": "specification"}
    try:
        parsed = _check_specification(parameters, config)
        record["parameters"] = parsed
        physics, settings = config["physics"], config["teacher"]
        epsilon = float(physics["trace_distance_epsilon"])
        if not 0 < epsilon < 1:
            raise ValueError("trace_distance_epsilon must be between zero and one")
        coarse = settings["grid_intervals"]
        fine = settings["audit_grid_intervals"]
        if (isinstance(coarse, bool) or isinstance(fine, bool)
                or not isinstance(coarse, int) or not isinstance(fine, int)
                or not 4 <= coarse < fine):
            raise ValueError("Require integer 4 <= grid_intervals < audit_grid_intervals")
        agreement = float(settings["time_agreement_tolerance_times_max_one_t"])
        alternatives_relative = float(settings["retain_alternative_minima_relative_time_tolerance"])
        angle_tolerance = float(settings.get("refinement_angle_tolerance", 1e-9))
        root_xtol = float(settings.get("time_root_absolute_tolerance", 1e-9))
        root_rtol = float(settings.get("time_root_relative_tolerance", 1e-10))
        distance_tolerance = float(settings.get("verification_distance_tolerance", 1e-7))
        evolution_tolerance = float(settings.get("verification_evolution_tolerance", 1e-7))
        if (not np.isfinite([agreement, alternatives_relative, angle_tolerance, root_xtol,
                             root_rtol, distance_tolerance, evolution_tolerance]).all()
                or min(agreement, angle_tolerance, root_xtol, distance_tolerance,
                       evolution_tolerance) <= 0 or alternatives_relative < 0
                or root_rtol < 4 * np.finfo(float).eps):
            raise ValueError("Invalid numerical audit tolerances")
        record["quality"]["tolerances"] = {
            "grid_time_agreement_times_max_one_t": agreement,
            "alternative_minima_relative_time": alternatives_relative,
            "refinement_angle": angle_tolerance, "hitting_time_absolute": root_xtol,
            "hitting_time_relative": root_rtol, "independent_distance": distance_tolerance,
            "independent_evolution_frobenius": evolution_tolerance,
            "nearby_time_relative_offset": 1e-3, "nearby_time_absolute_floor": 1e-6}
        record["epsilon"] = epsilon
        record["stage"] = "physics"
        problem = build_problem(n=physics["training_n"], hx=parsed["hx_over_J"],
                                hz=parsed["hz_over_J"], beta=parsed["beta_J"])
        record["diagnostics"] = dict(problem.diagnostics)
        record["min_gibbs_eigenvalue"] = float(problem.gibbs_eigenvalues.min())
        evaluator = _Evaluator(problem, epsilon, root_xtol, root_rtol)
        extras = [0.0, np.pi / 2, np.pi,
                  float(np.arctan2(parsed["hx_over_J"], parsed["hz_over_J"]))]
        record["stage"] = "periodic_search"
        previous = None
        stable = False
        comparisons = []
        for intervals in (coarse, fine, 2 * fine):
            search = search_periodic(evaluator.shared_time, intervals, extras, angle_tolerance)
            record["search_runs"].append(search)
            # Include all known refined minima and the best achieved point as
            # explicit candidates in the next scan, without hiding the history.
            extras = extras + [item["theta"] for item in search["minima"]] + [search["theta_star"]]
            if previous is not None:
                difference = abs(search["value_star"] - previous["value_star"])
                threshold = agreement * max(1.0, search["value_star"])
                stable = difference <= threshold
                comparisons.append({"previous_intervals": previous["intervals"],
                                    "current_intervals": intervals, "absolute_time_difference": difference,
                                    "allowed_difference": threshold, "agrees": bool(stable)})
                if stable:
                    break
            previous = search
        record["quality"].update({"grid_comparisons": comparisons,
                                  "last_two_grids_agree": bool(stable),
                                  "carry_forward_candidates": True,
                                  "winner_is_refined_minimum": search["winner_is_refined_minimum"],
                                  "all_refinements_successful": all(
                                      run["all_refinements_successful"] for run in record["search_runs"])})
        if not stable:
            record["rejection_reasons"].append("Finest two periodic scans disagree beyond tolerance")
        if not record["quality"]["all_refinements_successful"]:
            record["rejection_reasons"].append("At least one periodic local refinement did not converge")
        theta, best_time = search["theta_star"], search["value_star"]
        record["provisional_candidate"] = {"theta": theta, "t_epsilon": best_time}
        record["grid_curve"] = {"angles": search["grid_angles"], "times": search["grid_values"],
                                "intervals": search["intervals"]}
        minima = _unique_candidates([candidate for run in record["search_runs"]
                                    for candidate in run["minima"]])
        record["all_refined_minima"] = [{"theta": item["theta"], "t_epsilon": item["value"]}
                                        for item in minima]
        for item in minima:
            if (item["value"] <= best_time * (1 + alternatives_relative)
                    and _angle_distance(item["theta"], theta) > 1e-6):
                record["alternative_minima"].append({"theta": item["theta"], "t_epsilon": item["value"]})

        record["stage"] = "baselines"
        record["baselines"] = _baseline_records(problem, evaluator, int(config.get("seed", 0)))
        eligible = [item["t_epsilon"] for item in record["baselines"].values()
                    if item["within_shared_ry_ansatz"]]
        baseline_margin = best_time - min(eligible)
        record["quality"]["teacher_minus_best_explicit_shared_baseline"] = baseline_margin
        if baseline_margin > agreement * max(1.0, best_time):
            record["rejection_reasons"].append("Teacher is worse than an explicitly evaluated shared-angle baseline")

        record["stage"] = "independent_verification"
        rho = evaluator.shared_rho(theta)
        coefficients = problem.coefficients(rho)
        energy_rho = problem.energy_vectors.conj().T @ rho @ problem.energy_vectors
        sigma = np.diag(problem.gibbs_eigenvalues)
        offset = max(1e-6, 1e-3 * max(1.0, best_time))
        samples = []
        for label, elapsed in [("before", max(0.0, best_time - offset)),
                               ("at", best_time), ("after", best_time + offset)]:
            direct = (expm(elapsed * problem.liouvillian) @ energy_rho.reshape(-1)).reshape(sigma.shape)
            direct_hermitian = (direct + direct.conj().T) / 2
            distance = float(np.abs(np.linalg.eigvalsh(direct_hermitian - sigma)).sum() / 2)
            spectral = sigma + evaluator.energy_delta(coefficients, elapsed)
            samples.append({"position": label, "time": elapsed, "trace_distance": distance,
                            "direct_vs_spectral_frobenius_error": float(np.linalg.norm(direct - spectral)),
                            "trace_error": float(abs(np.trace(direct) - 1)),
                            "hermiticity_error": float(np.linalg.norm(direct - direct.conj().T)),
                            "minimum_eigenvalue": float(np.linalg.eigvalsh(direct_hermitian).min())})
        before, at, after = samples
        threshold_check = (at["trace_distance"] <= epsilon + distance_tolerance if best_time == 0
                           else abs(at["trace_distance"] - epsilon) <= distance_tolerance)
        bracket_check = ((best_time == 0 or before["trace_distance"] >= epsilon - distance_tolerance)
                         and after["trace_distance"] <= epsilon + distance_tolerance)
        evolution_check = all(item["direct_vs_spectral_frobenius_error"] <= evolution_tolerance
                              and item["trace_error"] <= evolution_tolerance
                              and item["hermiticity_error"] <= evolution_tolerance
                              and item["minimum_eigenvalue"] >= -evolution_tolerance
                              for item in samples)
        record["independent_verification"] = {
            "method": "expm_of_original_schrodinger_generator_in_energy_basis",
            "samples": samples, "threshold_matches": bool(threshold_check),
            "nearby_threshold_bracket_matches": bool(bracket_check),
            "evolution_and_state_checks_pass": bool(evolution_check)}
        if not (threshold_check and bracket_check and evolution_check):
            record["rejection_reasons"].append("Independent original-generator threshold/evolution check failed")
        record["quality"]["mean_field_baseline_has_converged_run"] = record["baselines"][
            "interacting_meanfield"]["optimization"]["at_least_one_optimizer_converged"]
        if not record["quality"]["mean_field_baseline_has_converged_run"]:
            record["rejection_reasons"].append("No mean-field baseline optimization converged")
        record["evaluation_counts"] = {"distinct_shared_angle_evaluations": len(evaluator.angle_cache),
                                       "state_hitting_time_evaluations": evaluator.state_evaluations,
                                       "spectral_distance_evaluations": evaluator.distance_evaluations}
        if not record["rejection_reasons"]:
            record.update(status="accepted", theta_star=theta, t_star=best_time, stage="complete")
    except (ValueError, ArithmeticError, RuntimeError, KeyError, TypeError, np.linalg.LinAlgError) as exc:
        record["rejection_reasons"].append(type(exc).__name__ + ": " + str(exc))
    record["wall_time_seconds"] = float(time.perf_counter() - started)
    return record
