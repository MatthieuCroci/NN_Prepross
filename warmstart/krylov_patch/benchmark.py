"""Predeclared Krylov-dynamics / larger-thermal-patch finite-pool audit.

No fitting or neural network. All clocks are per-site rates. Small-system
references use one full spectral problem per Hamiltonian; larger chains have
resource measurements only and no exact performance claim.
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
from scipy.stats import qmc
from ..physics import product_density
from ..patch_study.backend import PatchObservableEvaluator, build_problem as build_dense_problem, RATE_NORMALIZATION
from ..patch_study.benchmark import (TruthEvaluator, canonical_hash, compare_rewards, feature_errors,
                                    make_candidates, sha, write_json, _distribution)
from .backend import DynamicsEvaluator, build_problem, thermal_targets

ROOT = Path(__file__).resolve().parents[2]
SOURCE_NAMES = ("warmstart/krylov_patch/benchmark.py", "warmstart/krylov_patch/backend.py",
                "warmstart/patch_study/benchmark.py", "warmstart/patch_study/backend.py",
                "warmstart/physics.py", "warmstart/teacher.py")
VARIANTS = ("deployable", "exact_target_diagnostic", "exact_features_diagnostic")


def source_hashes():
    return {name: sha(ROOT / name) for name in SOURCE_NAMES}


def method_specifications(config):
    """Return the protocol's fixed ordered variants; there is no selection."""
    methods = config["methods"]
    if (not methods or len({m["name"] for m in methods}) != len(methods)
            or any(m["name"] != f"d{m['dynamics_buffer']}_t{m['thermal_buffer']}"
                   or m["dynamics_buffer"] not in (1, 2, 3)
                   or m["thermal_buffer"] not in (m["dynamics_buffer"], 3, 4) for m in methods)):
        raise ValueError("Invalid or duplicate fixed dynamics/thermal variants")
    return [dict(method) for method in methods]


def validate_config(config):
    method_specifications(config)
    if (config.get("schema_version") != 1 or config.get("beta") != .75 or config.get("tau") != 4.
            or config.get("epsilon") != .01 or config.get("rate_normalization") != RATE_NORMALIZATION
            or set(config["exact_counts"]) != {"4", "5", "6"}
            or any(type(value) is not int or value < 1 for value in config["exact_counts"].values())
            or config.get("top_count") != 13 or config.get("scaling_sizes") != [10, 20, 40]
            or config.get("scaling_method") != {"dynamics_buffer": 2, "thermal_buffer": 4}):
        raise ValueError("Unsupported Krylov/thermal-patch protocol")


def make_design(config):
    validate_config(config)
    design = []
    for n in [4, 5, 6, *config["scaling_sizes"]]:
        scope = "exact_audit" if n <= 6 else "scaling_only"
        count = config["exact_counts"][str(n)] if n <= 6 else 1
        lower = [config["bounds"]["hx"][0]] + [config["bounds"]["hz_sites"][0]] * n
        upper = [config["bounds"]["hx"][1]] + [config["bounds"]["hz_sites"][1]] * n
        fields = qmc.scale(qmc.LatinHypercube(n + 1, seed=config["seed"] + n).random(count), lower, upper)
        for index, field in enumerate(fields):
            design.append({"id": f"n{n:02d}_h{index:03d}", "n": n, "scope": scope,
                           "seed": config["seed"] + 10000 * n + index,
                           "parameters": {"hx": float(field[0]), "hz_sites": field[1:].tolist(), "beta": config["beta"]}})
    return design


def evaluate_case(design, config, folder):
    started = time.perf_counter()
    parameters, n = design["parameters"], design["n"]
    candidates_started = time.perf_counter()
    candidates = make_candidates(parameters, design["seed"])
    candidate_seconds = time.perf_counter() - candidates_started
    theta = candidates["theta"]
    arrays = {"theta": theta, "candidate_labels": candidates["labels"]}
    record = {**design, "candidate_metadata": candidates["metadata"], "candidate_generation_seconds": candidate_seconds,
              "rate_normalization": RATE_NORMALIZATION, "tau": config["tau"],
              "old_total_rate_time_equivalent": n * config["tau"], "dynamics": {}, "thermal": {}, "methods": {}}
    exact = design["scope"] == "exact_audit"
    methods = method_specifications(config) if exact else [{"name": "d2_t4", **config["scaling_method"]}]
    dynamic_buffers = sorted({m["dynamics_buffer"] for m in methods})
    thermal_buffers = sorted({m["thermal_buffer"] for m in methods})
    dense_cache, matrix_free_cache = {}, {}
    def dense_factory(first, last):
        if (first, last) not in dense_cache:
            dense_cache[first, last] = build_dense_problem(parameters["hx"], parameters["hz_sites"][first:last + 1], parameters["beta"])
        return dense_cache[first, last]
    def local_factory(first, last):
        if (first, last) not in matrix_free_cache:
            matrix_free_cache[first, last] = build_problem(parameters["hx"], parameters["hz_sites"][first:last + 1], parameters["beta"], max_sites=8)
        return matrix_free_cache[first, last]
    if exact:
        evaluator = PatchObservableEvaluator(**parameters, tau=config["tau"], buffer=None, problem_factory=dense_factory)
        arrays["exact_features"] = evaluator.expectations_batch(theta)
        arrays["exact_target"] = evaluator.target
        arrays["exact_reward"] = np.mean((arrays["exact_features"] - arrays["exact_target"]) ** 2, axis=1)
        record["exact_costs"] = evaluator.diagnostics()
    for buffer in dynamic_buffers:
        # Long chains deliberately have no external cache retaining local spectra.
        kwargs = {"problem_factory": local_factory} if exact else {}
        evaluator = DynamicsEvaluator(**parameters, tau=config["tau"], buffer=buffer,
                                      krylov_options=config["krylov"], **kwargs)
        arrays[f"features_d{buffer}"] = evaluator.expectations_batch(theta)
        arrays[f"dynamic_patch_target_d{buffer}"] = evaluator.target
        record["dynamics"][str(buffer)] = {"costs": evaluator.diagnostics()}
        if exact:
            old = PatchObservableEvaluator(**parameters, tau=config["tau"], buffer=buffer, problem_factory=dense_factory)
            old_features = old.expectations_batch(theta)
            arrays[f"spectral_features_d{buffer}"] = old_features
            arrays[f"spectral_target_d{buffer}"] = old.target
            differences = {"features_max_abs": float(np.max(np.abs(old_features - arrays[f"features_d{buffer}"]))),
                           "targets_max_abs": float(np.max(np.abs(old.target - evaluator.target)))}
            tolerance = config["numerics"]["spectral_agreement_atol"]
            if max(differences.values()) > tolerance:
                raise ArithmeticError(f"Krylov / spectral same-patch agreement failed: {differences}")
            record["dynamics"][str(buffer)].update(spectral_agreement={**differences, "valid": True},
                                                    spectral_reference_costs=old.diagnostics())
    for buffer in thermal_buffers:
        target_evaluator = thermal_targets(**parameters, buffer=buffer)
        arrays[f"target_t{buffer}"] = target_evaluator.target
        record["thermal"][str(buffer)] = {"costs": target_evaluator.diagnostics()}
        if exact and f"spectral_target_d{buffer}" in arrays:
            difference = float(np.max(np.abs(target_evaluator.target - arrays[f"spectral_target_d{buffer}"])))
            if difference > config["numerics"]["spectral_agreement_atol"]:
                raise ArithmeticError("Independent thermal target disagrees with the same-patch spectral reference")
            record["thermal"][str(buffer)]["spectral_agreement"] = {"max_abs": difference, "valid": True}
    for method in methods:
        name, bd, bt = method["name"], method["dynamics_buffer"], method["thermal_buffer"]
        features, target = arrays[f"features_d{bd}"], arrays[f"target_t{bt}"]
        arrays[f"reward_{name}_deployable"] = np.mean((features - target) ** 2, axis=1)
        record["methods"][name] = {**method, "deployable": True}
        if exact:
            arrays[f"reward_{name}_exact_target_diagnostic"] = np.mean((features - arrays["exact_target"]) ** 2, axis=1)
            arrays[f"reward_{name}_exact_features_diagnostic"] = np.mean((arrays["exact_features"] - target) ** 2, axis=1)
            record["methods"][name]["errors"] = feature_errors(arrays["exact_features"], arrays["exact_target"], features, target)
    if exact:
        # Candidate pool, all features and all deployable scores precede truth.
        truth_started = time.perf_counter()
        truth_evaluator = TruthEvaluator(dense_cache[0, n - 1], config["epsilon"], config["numerics"]["root_xtol"], config["numerics"]["root_rtol"])
        truth = np.asarray([truth_evaluator.hitting_time(product_density(np.column_stack((angles, np.zeros(n))))) for angles in theta])
        arrays["true_times"] = truth
        truth_seconds = time.perf_counter() - truth_started
        best = int(np.argmin(arrays["exact_reward"]))
        record["truth"] = {"wall_seconds": truth_seconds, "state_evaluations": truth_evaluator.state_evaluations,
                           "distance_evaluations": truth_evaluator.distance_evaluations,
                           "best_pool_time": float(truth.min()), "exact_reward_winner_index": best,
                           "exact_reward_winner_time": float(truth[best]), "field_aligned_time": float(truth[3]),
                           "exact_reward_winner_over_best_pool": float(truth[best] / truth.min()),
                           "tau_over_exact_reward_winner_time": float(config["tau"] / truth[best]),
                           "dense_cache_array_bytes": sum(sum(v.nbytes for v in vars(p).values() if isinstance(v, np.ndarray)) for p in dense_cache.values()),
                           "evaluator_scaled_modes_bytes": truth_evaluator.scaled_modes.nbytes,
                           "time_units": "per_site_rate", "reference_scope": "fixed_candidate_pool"}
        for name in record["methods"]:
            record["methods"][name]["variants"] = {variant: compare_rewards(arrays["exact_reward"], arrays[f"reward_{name}_{variant}"], truth, config)
                                                     for variant in VARIANTS}
    record.update(exact_reference_available=exact, accuracy_claim=exact,
                  all_physics_checks_passed=True, no_nn_trained=True, global_optimum_certified=False,
                  wall_seconds=time.perf_counter() - started)
    np.savez_compressed(folder / f"{design['id']}.npz", **arrays)
    write_json(folder / f"{design['id']}.json", record)
    return record


def aggregate(records, config):
    summary = {"exact": {}, "scaling": [], "all_physics_checks_passed": True, "no_nn_trained": True,
               "reference_scope": "fixed_candidate_pool", "global_optimum_certified": False,
               "gate_interpretation": "predeclared practical empirical thresholds; no asymptotic or statistical certificate"}
    thresholds = config["gates"]
    for n in (4, 5, 6):
        subset = [r for r in records if r["n"] == n]
        row = {"instance_count": len(subset), "methods": {},
               "exact_reward_winner_over_best_pool": _distribution([r["truth"]["exact_reward_winner_over_best_pool"] for r in subset])}
        for method in method_specifications(config):
            name = method["name"]
            variants = {}
            for variant in VARIANTS:
                values = [r["methods"][name]["variants"][variant] for r in subset]
                metrics = {key: _distribution([r[key] for r in values]) for key in (
                    "top_overlap", "selected_exact_reward_excess", "true_time_over_exact_reward_winner", "true_time_over_best_pool")}
                for key in ("spearman", "kendall", "selected_exact_reward_ratio", "pairwise_inversion_fraction"):
                    resolved = [r[key] for r in values if r[key] is not None]
                    metrics[key] = _distribution(resolved) if resolved else None
                    metrics[f"{key}_resolved_count"] = len(resolved)
                metrics["within_five_percent_exact_reward_fraction"] = float(np.mean([r["within_five_percent_exact_reward"] for r in values]))
                variants[variant] = metrics
            primary = variants["deployable"]
            conditions = {"mean_spearman": primary["spearman_resolved_count"] == len(subset) and primary["spearman"]["mean"] >= thresholds["mean_spearman_min"],
                          "mean_top_overlap": primary["top_overlap"]["mean"] >= thresholds["mean_top_overlap_min"],
                          "mean_true_time_ratio": primary["true_time_over_exact_reward_winner"]["mean"] <= thresholds["mean_true_time_ratio_max"],
                          "worst_true_time_ratio": primary["true_time_over_exact_reward_winner"]["max"] <= thresholds["worst_true_time_ratio_max"]}
            row["methods"][name] = {**method, "variants": variants, "gate_conditions": conditions, "all_gates_pass": all(conditions.values())}
        summary["exact"][str(n)] = row
    summary["scaling"] = [{"id": r["id"], "n": r["n"], "dynamics": r["dynamics"], "thermal": r["thermal"], "wall_seconds": r["wall_seconds"]}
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
        raise RuntimeError("Source/config changed during frozen run")
    manifest.update(status="completed", record_count=len(records), wall_seconds=summary["wall_seconds"],
                    artifacts_sha256={str(path.relative_to(output)): sha(path) for path in sorted(output.rglob("*"))
                                      if path.is_file() and path.name != "manifest.json"})
    write_json(output / "manifest.json", manifest)
    print(f"Completed Krylov/thermal patch study: {output}", flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs/krylov_patch_v1.json"))
    run(parser.parse_args().config)
