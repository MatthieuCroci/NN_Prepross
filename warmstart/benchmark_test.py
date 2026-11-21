"""Frozen held-out comparison. Validation choices are saved before test scoring.

Run: python3 -m warmstart.benchmark_test --config configs/test_v1.json
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.linalg import expm
import torch

from .comparison_states import make_simple_states
from .data import audit_dataset, load_split
from .evaluate import CachedPhysicalEvaluator
from .interpolation import CircularInterpolator
from .model import load_model, predict_angles
from .physics import product_density

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, content):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def describe(values):
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty finite vector")
    return {"mean": float(x.mean()), "median": float(np.median(x)),
            "p90": float(np.quantile(x, 0.9)), "max": float(x.max()), "min": float(x.min())}


def paired_statistics(baseline, nn_times, groups, *, seed=20261113, resamples=5000,
                      confidence=0.95, win_tolerance=1e-6):
    """Group bootstrap for geometric-mean paired speedup, not mean speedup."""
    baseline, nn_times = np.asarray(baseline, float), np.asarray(nn_times, float)
    groups = np.asarray(groups)
    if (baseline.ndim != 1 or baseline.shape != nn_times.shape
            or groups.shape != baseline.shape or not len(groups)
            or not np.isfinite(baseline).all() or not np.isfinite(nn_times).all()
            or np.any(baseline <= 0) or np.any(nn_times <= 0)):
        raise ValueError("Paired times must be positive finite aligned vectors")
    if not 0 < confidence < 1 or type(resamples) is not int or resamples < 1:
        raise ValueError("Invalid bootstrap specification")
    if not np.isfinite(win_tolerance) or win_tolerance < 0:
        raise ValueError("Invalid win tolerance")
    names, counts = np.unique(groups, return_counts=True)
    if len(set(counts.tolist())) != 1:
        raise ValueError("This protocol requires equally sized field-pair groups")
    log_speedup = np.log(baseline / nn_times)
    group_means = np.array([log_speedup[groups == name].mean() for name in names])
    draws = np.random.default_rng(seed).integers(0, len(names), size=(resamples, len(names)))
    boot = np.exp(group_means[draws].mean(axis=1))
    alpha = (1 - confidence) / 2
    low, high = np.quantile(boot, [alpha, 1 - alpha])
    tolerance = win_tolerance * np.maximum(1, np.maximum(baseline, nn_times))
    faster, slower = baseline - nn_times > tolerance, nn_times - baseline > tolerance
    return {
        "geometric_mean_speedup": float(np.exp(log_speedup.mean())),
        "exploratory_group_bootstrap_ci": [float(low), float(high)],
        "mean_fraction_time_saved": float(np.mean(1 - nn_times / baseline)),
        "median_speedup": float(np.median(baseline / nn_times)),
        "nn_faster": int(faster.sum()), "nn_slower": int(slower.sum()),
        "ties": int((~faster & ~slower).sum()), "count": len(baseline),
        "field_groups": len(names),
    }


def verify_state(problem, rho, elapsed, epsilon, tolerance):
    energy = problem.energy_vectors.conj().T @ rho @ problem.energy_vectors
    direct = (expm(elapsed * problem.liouvillian) @ energy.reshape(-1)).reshape(energy.shape)
    hermitian = (direct + direct.conj().T) / 2
    distance = float(np.abs(np.linalg.eigvalsh(
        hermitian - np.diag(problem.gibbs_eigenvalues))).sum() / 2)
    spectral = problem.evolve(rho, elapsed)
    direct_lab = problem.energy_vectors @ direct @ problem.energy_vectors.conj().T
    residual = abs(distance - epsilon) if elapsed > 0 else max(0, distance - epsilon)
    mismatch = float(np.linalg.norm(direct_lab - spectral))
    trace_error = float(abs(np.trace(direct) - 1))
    hermitian_error = float(np.linalg.norm(direct - direct.conj().T))
    min_eigenvalue = float(np.linalg.eigvalsh(hermitian).min())
    valid = (np.isfinite([distance, mismatch, trace_error, hermitian_error, min_eigenvalue]).all()
             and residual <= tolerance and mismatch <= tolerance
             and trace_error <= tolerance and hermitian_error <= tolerance
             and min_eigenvalue >= -tolerance)
    return {"valid": bool(valid), "threshold_residual": residual,
            "direct_spectral_norm": mismatch, "trace_error": trace_error,
            "hermiticity_error": hermitian_error, "minimum_eigenvalue": min_eigenvalue}


def simple_evaluation(features, evaluator, config, verify=False):
    times = {name: [] for name in config["simple_methods"]}
    details, checks = [], []
    for i, row in enumerate(features):
        states = make_simple_states(row, n=3, meanfield_seed=config["meanfield_seed"])
        details.append({name: {key: value for key, value in record.items() if key != "rho"}
                        for name, record in states.items()})
        for name in times:
            rho = states[name]["rho"]
            elapsed = evaluator.problems[i].hitting_time(rho, evaluator.epsilon)
            if not np.isfinite(elapsed) or elapsed <= 0:
                raise ArithmeticError("This benchmark expects positive finite baseline times")
            times[name].append(float(elapsed))
            if verify:
                check = verify_state(evaluator.problems[i], rho, elapsed, evaluator.epsilon,
                                     config["physical_check_tolerance"])
                checks.append({"index": i, "method": name, **check})
    return {name: np.array(value) for name, value in times.items()}, details, checks


def timing(predictor, features, settings):
    for _ in range(settings["warmup_calls"]):
        predictor(features)
    singles = []
    for index in range(settings["single_repeats"]):
        row = features[index % len(features):index % len(features)+1]
        start = time.perf_counter_ns()
        predictor(row)
        singles.append((time.perf_counter_ns() - start) / 1e6)
    batches = []
    for _ in range(settings["batch_repeats"]):
        start = time.perf_counter_ns()
        predictor(features)
        batches.append((time.perf_counter_ns() - start) / 1e6)
    return {"single_input_milliseconds": describe(singles),
            "batch_milliseconds": describe(batches), "batch_size": len(features),
            "median_batch_milliseconds_per_input": float(np.median(batches) / len(features)),
            "excludes_loading_fitting_and_physics": True}


def run(config_path):
    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text())
    if config["schema_version"] != 1 or config["selection_metric"] != "validation_mean_time_ratio":
        raise ValueError("Unsupported protocol")
    torch.set_num_threads(config["timing"]["torch_threads"])
    dataset = ROOT / config["dataset"]
    checkpoint = ROOT / config["checkpoint"]
    folder = (ROOT / config["output_directory"]).resolve()
    if not folder.is_relative_to(ROOT / "runs") or folder.exists():
        raise ValueError("Output must be a new run directory under runs/")
    audit_dataset(dataset)
    manifest_path = dataset / "manifest.json"
    data_manifest_sha = sha(manifest_path)
    data_manifest = json.loads(manifest_path.read_text())
    if data_manifest["config_sha256"] != config["expected_dataset_config_sha256"]:
        raise ValueError("Dataset configuration mismatch")
    if sha(checkpoint) != config["expected_checkpoint_sha256"]:
        raise ValueError("Selected NN checkpoint has changed")
    for name, digest in data_manifest["source_fingerprints"].items():
        if sha(ROOT / name) != digest:
            raise ValueError("Frozen teacher source changed: " + name)
    training_manifest = json.loads((checkpoint.parent / "manifest.json").read_text())
    for name, digest in training_manifest["artifacts_sha256"].items():
        if sha(checkpoint.parent / name) != digest:
            raise ValueError("Training artifact mismatch: " + name)
    for name, digest in training_manifest["provenance"]["source_fingerprints"].items():
        if sha(ROOT / name) != digest:
            raise ValueError("Frozen trained-model source changed: " + name)
    source_names = ["warmstart/benchmark_test.py", "warmstart/interpolation.py",
                    "warmstart/comparison_states.py", "warmstart/evaluate.py",
                    "warmstart/model.py", "warmstart/physics.py", "warmstart/data.py"]
    source_hashes = {name: sha(ROOT / name) for name in source_names}
    folder.mkdir(parents=True)
    write_json(folder / "config.json", config)
    status = {"schema_version": 1, "study_date": "2026-11-13",
              "status": "validation_selection", "test_evaluated": False,
              "config_sha256": sha(config_path), "dataset_manifest_sha256": data_manifest_sha,
              "checkpoint_sha256": sha(checkpoint), "source_fingerprints": source_hashes}
    write_json(folder / "manifest.json", status)
    started = time.perf_counter()
    try:
        # Only train/validation are loaded for prediction before selections freeze.
        train = load_split(dataset, "train")
        validation = load_split(dataset, "validation")
        bounds, physics = (data_manifest["config"][key] for key in ("input_bounds", "physics"))
        val_eval = CachedPhysicalEvaluator(validation["features"], validation["teacher_time"], physics)
        model, model_metadata = load_model(checkpoint)
        candidates, predictors = [], {}
        for kernel in config["interpolation"]["kernels"]:
            for smoothing in config["interpolation"]["smoothing"]:
                interp = CircularInterpolator(train["features"], train["theta"], bounds,
                                              method="rbf", kernel=kernel, smoothing=smoothing)
                predicted = interp.predict(validation["features"])
                metrics = val_eval.evaluate(predicted)["summary"]
                candidate = {"kernel": kernel, "smoothing": smoothing, "validation": metrics,
                             "fallback_count": interp.fallback_count}
                candidates.append(candidate)
                predictors[(kernel, smoothing)] = interp
        chosen = min(candidates, key=lambda item: item["validation"]["mean_ratio"])
        rbf = predictors[(chosen["kernel"], chosen["smoothing"])]
        linear = CircularInterpolator(train["features"], train["theta"], bounds, method="linear")
        nearest = CircularInterpolator(train["features"], train["theta"], bounds, method="nearest")
        val_simple_times, _, _ = simple_evaluation(validation["features"], val_eval, config)
        val_simple = {name: describe(value / validation["teacher_time"])
                      for name, value in val_simple_times.items()}
        select = lambda names: min(names, key=lambda name: val_simple[name]["mean"])
        selection = {
            "status": "frozen_before_test_prediction",
            "selected_model": {"seed": model_metadata["seed"], "epoch": model_metadata["epoch"]},
            "rbf_candidates": candidates, "selected_rbf": chosen,
            "simple_validation": val_simple,
            "selected_simple_shared": select(config["simple_shared_methods"]),
            "selected_simple_pure": select(config["simple_pure_methods"]),
            "selected_simple_any": select(config["simple_methods"]),
            "fit_ids": train["id"].tolist(), "selection_ids": validation["id"].tolist(),
            "additional_interpolation_methods": ["linear", "nearest"],
        }
        write_json(folder / "selection.json", selection)
        status.update(status="comparisons_frozen", selection_sha256=sha(folder / "selection.json"))
        write_json(folder / "manifest.json", status)
        print("FROZEN using validation only: RBF " + str((chosen["kernel"], chosen["smoothing"]))
              + "; simple pure " + selection["selected_simple_pure"]
              + "; simple any " + selection["selected_simple_any"], flush=True)

        # No method choice below this line depends on final-test performance.
        test = load_split(dataset, "test")
        status.update(status="test_evaluating")
        write_json(folder / "manifest.json", status)
        evaluator = CachedPhysicalEvaluator(test["features"], test["teacher_time"], physics)
        predict = {"nn": lambda x: predict_angles(model, x),
                   "rbf": rbf.predict, "linear": linear.predict, "nearest": nearest.predict}
        angles = {"teacher": test["theta"].copy()}
        fallback_counts = {}
        for name, fn in predict.items():
            angles[name] = fn(test["features"])
            if name != "nn":
                fallback_counts[name] = {"rbf": rbf, "linear": linear, "nearest": nearest}[name].fallback_count
        times = {"teacher": test["teacher_time"].copy()}
        checks = []
        for name, values in angles.items():
            result = evaluator.evaluate(values)
            if name == "teacher" and not np.allclose(result["times"], times["teacher"],
                                                     rtol=1e-8, atol=1e-8):
                raise ArithmeticError("Stored teacher times do not reproduce")
            times[name] = np.array(result["times"])
            verified = evaluator.verify_predictions(values, tolerance=config["physical_check_tolerance"])
            checks.extend({"index": row["index"], "method": name, "valid": row["valid"],
                           "threshold_residual": row["trace_distance_residual"],
                           "direct_spectral_norm": row["direct_spectral_norm"]}
                          for row in verified["rows"])
        simple_times, details, simple_checks = simple_evaluation(test["features"], evaluator, config, verify=True)
        times.update(simple_times)
        checks.extend(simple_checks)
        if not all(row["valid"] for row in checks):
            raise ArithmeticError("A final-test prediction failed direct physical verification")
        teacher_times = test["teacher_time"]
        metrics = {name: {"time": describe(value), "ratio_to_teacher": describe(value / teacher_times)}
                   for name, value in times.items()}
        boot = config["bootstrap"]
        comparisons = {name: paired_statistics(value, times["nn"], test["group_id"],
                        seed=boot["seed"], resamples=boot["resamples"],
                        confidence=boot["confidence"],
                        win_tolerance=config["win_tolerance_times_max_one_time"])
                       for name, value in times.items() if name != "nn"}
        prediction_timing = {name: timing(fn, test["features"], config["timing"])
                             for name, fn in predict.items()}
        recheck = []
        for name in ["nn", "rbf", "linear", "nearest", *config["simple_shared_methods"]]:
            for i in np.flatnonzero(times[name] < teacher_times * (1-config["teacher_improvement_relative_threshold"])):
                recheck.append({"id": str(test["id"][i]), "method": name,
                                "ratio": float(times[name][i]/teacher_times[i])})
        # Preserve the achieved values even if the teacher needs later review.
        arrays = {key: test[key] for key in ["id", "group_id", "features"]}
        arrays.update({"time_"+name: value for name, value in times.items()})
        arrays.update({"theta_"+name: value for name, value in angles.items()})
        np.savez_compressed(folder / "predictions.npz", **arrays)
        with (folder / "predictions.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["id", "group_id", "hx_over_J", "hz_over_J", "beta_J",
                             *["time_"+name for name in times], *["theta_"+name for name in angles]])
            for i in range(len(test["id"])):
                writer.writerow([test["id"][i], test["group_id"][i], *test["features"][i],
                                 *[value[i] for value in times.values()],
                                 *[value[i] for value in angles.values()]])
        write_json(folder / "simple_state_details.json", details)
        write_json(folder / "physical_checks.json", checks)
        summary = {
            "status": "completed_frozen_test", "instances": len(test["id"]),
            "field_pair_groups": len(set(test["group_id"])), "epsilon": evaluator.epsilon,
            "selected_model": selection["selected_model"],
            "selected_rbf": {"kernel": chosen["kernel"], "smoothing": chosen["smoothing"]},
            "validation_selected_simple": {key: selection[key] for key in
                ["selected_simple_shared", "selected_simple_pure", "selected_simple_any"]},
            "metrics": metrics, "paired_comparisons_nn": comparisons,
            "interpolation_fallback_counts": fallback_counts,
            "inference_timing": prediction_timing, "teacher_recheck_cases": recheck,
            "physical_checks": {"count": len(checks), "all_passed": True,
                "max_threshold_residual": max(row["threshold_residual"] for row in checks),
                "max_direct_spectral_norm": max(row["direct_spectral_norm"] for row in checks)},
            "validation_targets_on_test": {
                "median_ratio_at_most_1_05": metrics["nn"]["ratio_to_teacher"]["median"] <= 1.05,
                "p90_ratio_at_most_1_15": metrics["nn"]["ratio_to_teacher"]["p90"] <= 1.15},
            "test_performance_now_observed": True,
            "uncertainty_scope": "Exploratory group bootstrap conditional on fixed selected methods;16 field groups; no training uncertainty",
            "wall_seconds": time.perf_counter() - started,
        }
        write_json(folder / "summary.json", summary)
        audit_dataset(dataset)
        if sha(manifest_path) != data_manifest_sha or sha(checkpoint) != config["expected_checkpoint_sha256"]:
            raise RuntimeError("Frozen data or model changed during evaluation")
        if sha(folder / "selection.json") != status["selection_sha256"]:
            raise RuntimeError("Selection changed after test scoring")
        for name, expected in source_hashes.items():
            if sha(ROOT / name) != expected:
                raise RuntimeError("Evaluation code changed during run")
        status.update(status="completed_frozen_test", test_evaluated=True,
                      wall_seconds=summary["wall_seconds"])
        status["artifacts_sha256"] = {str(path.relative_to(folder)): sha(path)
            for path in sorted(folder.rglob("*")) if path.is_file() and path.name != "manifest.json"}
        write_json(folder / "manifest.json", status)
        print("COMPLETED 64 reserved examples; mean ratios: " +
              str({name: round(item["ratio_to_teacher"]["mean"], 6) for name, item in metrics.items()}),
              flush=True)
        return summary
    except Exception as error:
        status.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json(folder / "manifest.json", status)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/test_v1.json")
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
