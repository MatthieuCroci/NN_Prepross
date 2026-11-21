"""Frozen finite-pool audit of buffered local rewards; no network or fit.

All time values use a fixed rate per site. Patch Gibbs targets are deployable
approximations; exact-target/feature substitutions are diagnostic oracles.
The long-chain measurements have no exact accuracy or mixing-time reference.
"""
from __future__ import annotations
import os
for _thread_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_thread_var] = "1"
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy
from scipy.optimize import brentq, minimize
from scipy.stats import kendalltau, qmc, spearmanr
from ..physics import product_density
from ..teacher import _Evaluator
from .backend import PatchObservableEvaluator, RATE_NORMALIZATION, build_problem

ROOT = Path(__file__).resolve().parents[2]
SOURCE_NAMES = ("warmstart/patch_study/benchmark.py", "warmstart/patch_study/backend.py",
                "warmstart/physics.py", "warmstart/teacher.py")
VARIANTS = ("deployable", "exact_target_diagnostic", "exact_features_diagnostic")


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def source_hashes():
    return {name: sha(ROOT / name) for name in SOURCE_NAMES}


def validate_config(config):
    if (config.get("schema_version") != 1 or config.get("beta") != .75 or config.get("tau") != 4.
            or config.get("epsilon") != .01 or config.get("buffers") != [0, 1, 2]
            or config.get("rate_normalization") != RATE_NORMALIZATION
            or config.get("candidate_counts") != {"physical": 8, "shared_grid": 24, "positive_sobol": 64, "broad_sobol": 32}
            or set(config["exact_counts"]) != {"4", "5", "6"}
            or any(type(x) is not int or x < 1 for x in config["exact_counts"].values())
            or config.get("scaling_sizes") != [10, 20, 40] or config.get("scaling_buffer") != 1
            or config.get("top_count") != 13):
        raise ValueError("Unsupported patch-study protocol")


def make_design(config):
    validate_config(config)
    design = []
    for n in [4, 5, 6, *config["scaling_sizes"]]:
        exact = n <= 6
        count = config["exact_counts"][str(n)] if exact else 1
        lower = [config["bounds"]["hx"][0]] + [config["bounds"]["hz_sites"][0]] * n
        upper = [config["bounds"]["hx"][1]] + [config["bounds"]["hz_sites"][1]] * n
        values = qmc.scale(qmc.LatinHypercube(n + 1, seed=config["seed"] + n).random(count), lower, upper)
        for index, values_row in enumerate(values):
            design.append({"id": f"n{n:02d}_h{index:03d}", "n": n,
                           "scope": "exact_audit" if exact else "scaling_only",
                           "seed": config["seed"] + 10000 * n + index,
                           "parameters": {"hx": float(values_row[0]), "hz_sites": values_row[1:].tolist(),
                                          "beta": config["beta"]}})
    return design


def make_candidates(parameters, seed):
    """128 physical/grid/Sobol states; neither Gibbs targets nor dynamics used."""
    hx, hz = float(parameters["hx"]), np.asarray(parameters["hz_sites"], float)
    n = len(hz)
    if n < 2 or not np.isfinite(hz).all() or not np.isfinite(hx):
        raise ValueError("Require finite site fields and at least two sites")
    degree = np.full(n, 2.); degree[[0, -1]] = 1.
    field = np.arctan2(hx, hz)
    def energy_gradient(theta):
        sine, cosine = np.sin(theta), np.cos(theta)
        neighbors = np.r_[0., cosine[:-1]] + np.r_[cosine[1:], 0.]
        return (float(-np.dot(cosine[:-1], cosine[1:]) - hx * sine.sum() - hz @ cosine),
                sine * (neighbors + hz) - hx * cosine)
    options, runs = [], []
    for initial in (np.zeros(n), field, np.arctan2(hx, hz + degree)):
        options.append((energy_gradient(initial)[0], initial.copy()))
        result = minimize(energy_gradient, initial, jac=True, method="L-BFGS-B",
                          options={"maxiter": 200, "ftol": 1e-12, "gtol": 1e-9})
        if np.isfinite(result.fun) and np.isfinite(result.x).all():
            options.append((float(result.fun), result.x.copy()))
        runs.append({"success": bool(result.success), "nfev": int(result.nfev), "message": str(result.message)})
    energy, meanfield = min(options, key=lambda x: x[0])
    angles = [np.zeros(n), np.full(n, np.pi / 2), np.full(n, np.pi), field,
              np.arctan2(hx, hz + degree), meanfield, np.full(n, np.arctan2(hx, hz.mean())), field[::-1]]
    labels = ["zero", "plus", "one", "field_aligned", "degree_aligned", "interacting_meanfield",
              "uniform_field_aligned", "reversed_field_aligned"]
    grid = -np.pi + (np.arange(24) + .5) * (2 * np.pi / 24)
    angles.extend(np.repeat(grid[:, None], n, axis=1))
    angles.extend(qmc.Sobol(n, scramble=True, seed=seed + 1).random_base2(6) * (np.pi / 2))
    angles.extend(-np.pi + qmc.Sobol(n, scramble=True, seed=seed + 2).random_base2(5) * (2 * np.pi))
    labels.extend(f"shared_grid_{i:02d}" for i in range(24))
    labels.extend(f"positive_sobol_{i:02d}" for i in range(64))
    labels.extend(f"broad_sobol_{i:02d}" for i in range(32))
    theta = (np.asarray(angles) + np.pi) % (2 * np.pi) - np.pi
    return {"theta": theta, "labels": np.asarray(labels, dtype=str), "field_index": 3,
            "metadata": {"meanfield_energy": energy, "meanfield_runs": runs,
                         "unique_angle_vectors": len({tuple(row) for row in theta}),
                         "beta_used": False, "reference_scope": "fixed_candidate_pool", "global_optimum_certified": False}}


def _matvec(matrix, vector):
    """Preserve complex components without promoting a large real matrix."""
    if np.isrealobj(matrix) and np.iscomplexobj(vector):
        real = matrix @ vector.real
        return real if not np.any(vector.imag) else real + 1j * (matrix @ vector.imag)
    return matrix @ vector


class TruthEvaluator(_Evaluator):
    """Same validated trace-distance evolution, with safe real matvecs."""
    def coefficients(self, rho):
        return _matvec(self.problem.modes.conj().T, self.problem.transformed_residual(rho).reshape(-1))

    def energy_delta(self, coefficients, elapsed):
        return _matvec(self.scaled_modes, np.exp(-elapsed * self.problem.decay_rates) * coefficients).reshape(2 ** self.problem.n, -1)

    def hitting_time(self, rho):
        self.state_evaluations += 1
        coefficients = self.coefficients(rho)
        if self.distance(coefficients, 0) <= self.epsilon:
            return 0.
        upper = 1. / self.problem.gap
        for _ in range(40):
            if self.distance(coefficients, upper) <= self.epsilon:
                return float(brentq(lambda elapsed: self.distance(coefficients, elapsed) - self.epsilon,
                                    0., upper, xtol=self.xtol, rtol=self.rtol))
            upper *= 2
        raise ArithmeticError("Could not bracket hitting time")


def feature_errors(exact_features, exact_target, patch_features, patch_target):
    errors = {"features": np.asarray(patch_features) - exact_features,
              "targets": np.asarray(patch_target) - exact_target,
              "residuals": (np.asarray(patch_features) - patch_target) - (exact_features - exact_target)}
    return {name: {"rmse": float(np.sqrt(np.mean(value ** 2))), "max_abs": float(np.max(np.abs(value)))}
            for name, value in errors.items()}


def compare_rewards(exact_reward, approximate_reward, true_times, config):
    """Scores choose a fixed-pool state; truth times enter diagnostics only."""
    exact, approximate, truth = [np.asarray(x, float) for x in (exact_reward, approximate_reward, true_times)]
    if (exact.ndim != 1 or len(exact) < 4 or approximate.shape != exact.shape or truth.shape != exact.shape
            or not all(np.isfinite(x).all() for x in (exact, approximate, truth))
            or (exact < 0).any() or (approximate < 0).any() or (truth <= 0).any()):
        raise ValueError("Require aligned finite rewards and strictly positive hitting times")
    top = min(config["top_count"], len(exact))
    exact_order, approximate_order = np.argsort(exact, kind="stable"), np.argsort(approximate, kind="stable")
    best, selected = int(exact_order[0]), int(approximate_order[0])
    first, second = np.triu_indices(len(exact), 1)
    de, da = exact[first] - exact[second], approximate[first] - approximate[second]
    tolerance = config["numerics"]
    et = tolerance["reward_abs_tie"] + tolerance["reward_rel_tie"] * np.maximum(np.abs(exact[first]), np.abs(exact[second]))
    at = tolerance["reward_abs_tie"] + tolerance["reward_rel_tie"] * np.maximum(np.abs(approximate[first]), np.abs(approximate[second]))
    exact_nontie, approximate_nontie = np.abs(de) > et, np.abs(da) > at
    comparable = exact_nontie & approximate_nontie
    inversions = int(np.count_nonzero(comparable & (np.sign(de) != np.sign(da))))
    nonconstant = bool(np.ptp(exact) > 0 and np.ptp(approximate) > 0)
    spearman = float(spearmanr(exact, approximate).statistic) if nonconstant else None
    kendall = float(kendalltau(exact, approximate).statistic) if nonconstant else None
    excess = float(exact[selected] - exact[best])
    eta = float(np.max(np.abs(exact - approximate)))
    numerical_slack = tolerance["reward_abs_tie"] + tolerance["reward_rel_tie"] * max(float(exact.max()), float(approximate.max()))
    if excess > 2 * eta + numerical_slack:
        raise ArithmeticError("Finite-pool uniform reward-error inequality failed")
    resolved = bool(exact[best] > tolerance["ratio_denominator_floor"])
    return {"selected_index": selected, "exact_reward_winner_index": best,
            "spearman": spearman, "kendall": kendall, "correlation_resolved": nonconstant,
            "top_overlap": len(set(exact_order[:top]) & set(approximate_order[:top])) / top,
            "top_count": top, "pairwise_inversion_count": inversions,
            "pairwise_comparable_count": int(comparable.sum()),
            "pairwise_inversion_fraction": inversions / int(comparable.sum()) if comparable.any() else None,
            "approximate_tie_fraction_among_exact_nonties": float(np.mean(~approximate_nontie[exact_nontie])) if exact_nontie.any() else None,
            "selected_exact_reward": float(exact[selected]), "best_exact_reward": float(exact[best]),
            "selected_exact_reward_ratio": float(exact[selected] / exact[best]) if resolved else None,
            "reward_ratio_resolved": resolved, "selected_exact_reward_excess": excess,
            "within_five_percent_exact_reward": bool(excess <= .05 * exact[best] + tolerance["reward_abs_tie"]),
            "reward_max_abs_error_eta_pool": eta, "finite_pool_2eta_bound_valid": True,
            "selected_true_time": float(truth[selected]), "exact_reward_winner_true_time": float(truth[best]),
            "true_time_over_exact_reward_winner": float(truth[selected] / truth[best]),
            "true_time_over_best_pool": float(truth[selected] / truth.min()),
            "true_time_over_field_aligned": float(truth[selected] / truth[3]),
            "reference_scope": "fixed_candidate_pool", "global_optimum_certified": False}


def _distribution(values):
    values = np.asarray(values, float)
    return {"mean": float(values.mean()), "median": float(np.median(values)),
            "p90": float(np.quantile(values, .9)), "max": float(values.max()), "min": float(values.min())}


def evaluate_case(design, config, folder):
    started = time.perf_counter()
    parameters, n = design["parameters"], design["n"]
    candidate_started = time.perf_counter()
    candidates = make_candidates(parameters, design["seed"])
    candidate_seconds = time.perf_counter() - candidate_started
    theta = candidates["theta"]
    arrays = {"theta": theta, "candidate_labels": candidates["labels"]}
    record = {**design, "candidate_metadata": candidates["metadata"], "candidate_generation_seconds": candidate_seconds,
              "tau": config["tau"], "old_total_rate_time_equivalent": n * config["tau"],
              "rate_normalization": RATE_NORMALIZATION, "buffers": {}}
    if design["scope"] == "scaling_only":
        # Intentionally NO custom factory/cache: spectra are released per interval.
        evaluator = PatchObservableEvaluator(**parameters, tau=config["tau"], buffer=config["scaling_buffer"])
        features = evaluator.expectations_batch(theta)
        arrays.update(features_b1=features, target_b1=evaluator.target,
                      reward_b1=np.mean((features - evaluator.target) ** 2, axis=1))
        record["buffers"]["1"] = {"costs": evaluator.diagnostics()}
        record.update(exact_reference_available=False, accuracy_claim=False, global_density_allocated=False)
    else:
        cache = {}
        def factory(first, last):
            key = (first, last)
            if key not in cache:
                cache[key] = build_problem(parameters["hx"], parameters["hz_sites"][first:last + 1], parameters["beta"])
            return cache[key]
        exact_evaluator = PatchObservableEvaluator(**parameters, tau=config["tau"], buffer=None, problem_factory=factory)
        exact_features = exact_evaluator.expectations_batch(theta)
        exact_target = exact_evaluator.target
        exact_reward = np.mean((exact_features - exact_target) ** 2, axis=1)
        arrays.update(exact_features=exact_features, exact_target=exact_target, exact_reward=exact_reward)
        record["exact_costs"] = exact_evaluator.diagnostics()
        for buffer in config["buffers"]:
            evaluator = PatchObservableEvaluator(**parameters, tau=config["tau"], buffer=buffer, problem_factory=factory)
            features = evaluator.expectations_batch(theta)
            target = evaluator.target
            arrays[f"features_b{buffer}"] = features
            arrays[f"target_b{buffer}"] = target
            arrays[f"reward_b{buffer}_deployable"] = np.mean((features - target) ** 2, axis=1)
            arrays[f"reward_b{buffer}_exact_target_diagnostic"] = np.mean((features - exact_target) ** 2, axis=1)
            arrays[f"reward_b{buffer}_exact_features_diagnostic"] = np.mean((exact_features - target) ** 2, axis=1)
            record["buffers"][str(buffer)] = {"costs": evaluator.diagnostics(),
                                             "errors": feature_errors(exact_features, exact_target, features, target)}
        # All candidate controls/features fixed before obtaining hitting-time truth.
        truth_started = time.perf_counter()
        truth_evaluator = TruthEvaluator(cache[(0, n - 1)], config["epsilon"], config["numerics"]["root_xtol"], config["numerics"]["root_rtol"])
        truth = np.asarray([truth_evaluator.hitting_time(product_density(np.column_stack((angles, np.zeros(n))))) for angles in theta])
        truth_seconds = time.perf_counter() - truth_started
        arrays["true_times"] = truth
        reference = int(np.argmin(exact_reward))
        record["truth"] = {"wall_seconds": truth_seconds, "state_evaluations": truth_evaluator.state_evaluations,
                           "distance_evaluations": truth_evaluator.distance_evaluations,
                           "exact_reward_winner_index": reference, "best_pool_time": float(truth.min()),
                           "field_aligned_time": float(truth[3]), "exact_reward_winner_time": float(truth[reference]),
                           "exact_reward_winner_over_best_pool": float(truth[reference] / truth.min()),
                           "tau_over_exact_reward_winner_time": float(config["tau"] / truth[reference]),
                           "cache_problem_count": len(cache),
                           "cache_problem_array_bytes": sum(sum(x.nbytes for x in vars(problem).values() if isinstance(x, np.ndarray)) for problem in cache.values()),
                           "evaluator_scaled_modes_bytes": truth_evaluator.scaled_modes.nbytes,
                           "time_units": "per_site_rate", "global_optimum_certified": False}
        for buffer in config["buffers"]:
            record["buffers"][str(buffer)]["variants"] = {
                variant: compare_rewards(exact_reward, arrays[f"reward_b{buffer}_{variant}"], truth, config)
                for variant in VARIANTS}
        record.update(exact_reference_available=True, all_physics_checks_passed=True)
    record["wall_seconds"] = time.perf_counter() - started
    np.savez_compressed(folder / f"{design['id']}.npz", **arrays)
    write_json(folder / f"{design['id']}.json", record)
    return record


def aggregate(records, config):
    summary = {"exact": {}, "scaling": [], "no_nn_trained": True, "all_physics_checks_passed": True,
               "acceptance_gates_are": "predeclared exploratory empirical thresholds, not a statistical or asymptotic certificate",
               "reference_scope": "fixed_candidate_pool", "global_optimum_certified": False}
    thresholds = config["gates"]
    for n in (4, 5, 6):
        subset = [r for r in records if r["n"] == n]
        row = {"instance_count": len(subset), "buffers": {},
               "exact_reward_winner_over_best_pool": _distribution([r["truth"]["exact_reward_winner_over_best_pool"] for r in subset])}
        for buffer in config["buffers"]:
            variants = {}
            for variant in VARIANTS:
                values = [r["buffers"][str(buffer)]["variants"][variant] for r in subset]
                metrics = {name: _distribution([r[name] for r in values]) for name in (
                    "top_overlap", "selected_exact_reward_excess", "true_time_over_exact_reward_winner", "true_time_over_best_pool")}
                for name in ("spearman", "kendall", "selected_exact_reward_ratio", "pairwise_inversion_fraction"):
                    resolved = [r[name] for r in values if r[name] is not None]
                    metrics[name] = _distribution(resolved) if resolved else None
                    metrics[f"{name}_resolved_count"] = len(resolved)
                metrics["within_five_percent_exact_reward_fraction"] = float(np.mean([r["within_five_percent_exact_reward"] for r in values]))
                variants[variant] = metrics
            primary = variants["deployable"]
            conditions = {
                "mean_spearman": primary["spearman_resolved_count"] == len(subset) and primary["spearman"]["mean"] >= thresholds["mean_spearman_min"],
                "mean_top_overlap": primary["top_overlap"]["mean"] >= thresholds["mean_top_overlap_min"],
                "mean_true_time_ratio": primary["true_time_over_exact_reward_winner"]["mean"] <= thresholds["mean_true_time_ratio_max"],
                "worst_true_time_ratio": primary["true_time_over_exact_reward_winner"]["max"] <= thresholds["worst_true_time_ratio_max"]}
            row["buffers"][str(buffer)] = {"variants": variants, "gate_conditions": conditions, "all_gates_pass": all(conditions.values()),
                                          "mean_full_chain_observable_fraction": float(np.mean([r["buffers"][str(buffer)]["costs"]["full_chain_observable_fraction"] for r in subset]))}
        summary["exact"][str(n)] = row
    summary["scaling"] = [{"id": r["id"], "n": r["n"], "costs": r["buffers"]["1"]["costs"]}
                          for r in records if r["scope"] == "scaling_only"]
    return summary


def run(config_path):
    config_path = Path(config_path)
    config = json.loads(config_path.read_text())
    validate_config(config)
    output = ROOT / config["output_directory"]
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing existing nonempty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    folder = output / "records"; folder.mkdir()
    sources, design = source_hashes(), make_design(config)
    write_json(output / "config.json", config)
    write_json(output / "design.json", design)
    manifest = {"schema_version": 1, "status": "running", "config_sha256": canonical_hash(config),
                "design_sha256": canonical_hash(design), "source_fingerprints": sources,
                "predeclared_before_production": True, "model_selection": False, "nn_trained": False,
                "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}}
    write_json(output / "manifest.json", manifest)
    started, records = time.perf_counter(), []
    for item in design:
        print(f"Starting {item['id']} ({item['scope']})", flush=True)
        record = evaluate_case(item, config, folder)
        records.append(record)
        print(f"Completed {item['id']} in {record['wall_seconds']:.2f}s", flush=True)
    summary = aggregate(records, config)
    summary["wall_seconds"] = time.perf_counter() - started
    write_json(output / "summary.json", summary)
    if source_hashes() != sources or canonical_hash(json.loads(config_path.read_text())) != canonical_hash(config):
        raise RuntimeError("Source/config changed during frozen production run")
    manifest.update(status="completed", wall_seconds=summary["wall_seconds"], record_count=len(records),
                    artifacts_sha256={str(path.relative_to(output)): sha(path) for path in sorted(output.rglob("*"))
                                      if path.is_file() and path.name != "manifest.json"})
    write_json(output / "manifest.json", manifest)
    print(f"Completed patch study: {output}", flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs/patch_study_v1.json"))
    args = parser.parse_args()
    run(args.config)
