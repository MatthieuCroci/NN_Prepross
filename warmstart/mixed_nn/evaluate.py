"""Frozen mixed-size reward comparison; global hitting times only at n=6,8.

The n>=12 reward is an approximate local diagnostic, not a certificate of
global Gibbs preparation. The tau=6 supplement changes the horizon only.
"""
from __future__ import annotations
import os
for _thread_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_thread_var] = "1"
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import json
from pathlib import Path
import time
import numpy as np
from scipy.interpolate import RBFInterpolator
from .data import ROOT, CaseStore, generate_test, load_split, sha
from .model import load_model, predict_angles
from .objective import AnalyticPatchCase
from ..angle_study.benchmark import make_starts
from ..krylov_patch.backend import DynamicsEvaluator, build_problem
from ..patch_nn.evaluate import checked_trajectory, _paired, _prediction_timing
from ..patch_study.benchmark import canonical_hash, write_json, _distribution

METHODS = ("nn", "legacy_nn", "rbf", "patch_teacher", "shared_angle", "field_aligned", "meanfield", "zero", "plus")
_STORE = None


class SameSizeRBF:
    """Fixed train-only interpolation with exact reflection symmetrization."""
    def __init__(self, features, angles, config):
        started = time.perf_counter()
        features, angles = np.asarray(features, float), np.asarray(angles, float)
        self.n = features.shape[1] - 1 if features.ndim == 2 else 0
        if (self.n not in config["sizes"] or angles.shape != (len(features), self.n)
                or not len(features) or not np.isfinite(features).all() or not np.isfinite(angles).all()):
            raise ValueError("Require finite aligned same-size training features and angles")
        self.config, self.choice = config, dict(config["interpolation"])
        if (self.choice["kernel"] != "linear" or self.choice["smoothing"] != .01
                or not self.choice["reflection_augmentation"] or not self.choice["reflection_symmetrized_inference"]):
            raise ValueError("Only the predeclared reflected linear RBF, smoothing .01, is supported")
        reflected = features.copy(); reflected[:, 1:] = reflected[:, :0:-1]
        self.nodes = np.concatenate((features, reflected))
        labels = np.concatenate((angles, angles[:, ::-1]))
        self.targets = np.concatenate((np.cos(labels), np.sin(labels)), axis=1)
        self.interpolator = RBFInterpolator(self.normalize(self.nodes), self.targets,
                                            kernel="linear", smoothing=.01, degree=0)
        self.fit_seconds = time.perf_counter() - started
        self.fallback_components = 0

    def normalize(self, features):
        values = np.asarray(features, float)
        bounds = self.config["input_bounds"]
        lower = np.asarray([bounds["hx"][0]] + [bounds["hz_sites"][0]] * self.n)
        upper = np.asarray([bounds["hx"][1]] + [bounds["hz_sites"][1]] * self.n)
        if (values.ndim != 2 or values.shape[1] != self.n + 1 or not np.isfinite(values).all()
                or np.any(values < lower) or np.any(values > upper)):
            raise ValueError("RBF inputs must have the fitted size and lie within declared bounds")
        return 2 * (values - lower) / (upper - lower) - 1

    def predict(self, features):
        features = np.asarray(features, float)
        direct = self.interpolator(self.normalize(features))
        mirror_features = features.copy(); mirror_features[:, 1:] = mirror_features[:, :0:-1]
        mirror = self.interpolator(self.normalize(mirror_features))
        mirror = np.concatenate((mirror[:, :self.n][:, ::-1], mirror[:, self.n:][:, ::-1]), axis=1)
        values = (direct + mirror) / 2
        theta = np.arctan2(values[:, self.n:], values[:, :self.n])
        ambiguous = np.hypot(values[:, :self.n], values[:, self.n:]) <= 1e-12
        field = np.arctan2(features[:, :1], features[:, 1:])
        theta[ambiguous] = field[ambiguous]
        self.fallback_components += int(ambiguous.sum())
        return theta

    def diagnostics(self):
        retained = [v for v in vars(self.interpolator).values() if isinstance(v, np.ndarray)]
        return {"n": self.n, "choice": self.choice, "training_count": len(self.nodes)//2,
                "augmented_nodes": len(self.nodes), "fit_seconds": self.fit_seconds,
                "retained_array_payload_bytes": self.nodes.nbytes+self.targets.nbytes+sum(v.nbytes for v in retained),
                "dense_fit_matrix_payload_estimate_bytes": 8*(len(self.nodes)+1)**2,
                "fallback_angle_components": self.fallback_components,
                "fallback_rule": "field_angle_if_symmetrized_phasor_norm_at_most1e-12",
                "memory_scope": "array payload estimates, not peak RSS",
                "fit_scope": "same-size training labels only; fixed settings; no validation or test tuning"}


def legacy_predict(model, features):
    import torch
    values = np.asarray(features, np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Invalid chain features")
    with torch.no_grad():
        result = model.forward_chain(torch.from_numpy(values[:, 0].copy()), torch.from_numpy(values[:, 1:].copy()))
    result = result.cpu().numpy().copy()
    if result.shape != (len(values), values.shape[1]-1) or not np.isfinite(result).all():
        raise ArithmeticError("Invalid frozen legacy prediction")
    return result


def prepare_predictions(rows, model, legacy, interpolators, config):
    """No objective or trajectory access: all controls are fixed from metadata."""
    outputs, timings = {}, {}
    for n in config["sizes"]:
        group = [row for row in rows if row["n"] == n]
        features = np.asarray([row["features"] for row in group], float)
        theta = np.empty((len(group), len(METHODS), n))
        functions = {"nn": lambda x: predict_angles(model, x),
                     "legacy_nn": lambda x: legacy_predict(legacy, x), "rbf": interpolators[n].predict}
        timings[str(n)] = {name: _prediction_timing(function, features) for name, function in functions.items()}
        for index, name in enumerate(METHODS[:3]): theta[:, index] = functions[name](features)
        for index, row in enumerate(group):
            theta[index, 3] = row["teacher_angles"]
            theta[index, 4] = row["shared_angles"]
            starts = make_starts(row["parameters"], row["seed"])
            theta[index, 5:] = starts["theta"][:4]
        if not np.isfinite(theta).all(): raise ArithmeticError("Nonfinite frozen control")
        outputs[n] = {"ids": np.asarray([row["id"] for row in group]), "features": features,
                      "theta": theta, "methods": np.asarray(METHODS)}
    return outputs, timings


def evaluate_controls(case, theta, config):
    """Evaluate fixed controls. Full-chain allocations are forbidden above n8."""
    started = time.perf_counter()
    theta = np.asarray(theta, float)
    n = int(case["n"])
    if theta.shape != (len(METHODS), n) or not np.isfinite(theta).all():
        raise ValueError("Controls must align with the declared method list")
    objective = AnalyticPatchCase(case)
    features = np.asarray([objective.features(row) for row in theta])
    target = np.asarray(case["target"])
    rewards = np.mean((features-target)**2, axis=1)
    expected = {3: float(case["teacher_reward"]), 4: float(case["shared_reward"]), 5: float(case["field_reward"])}
    for index, value in expected.items():
        if abs(rewards[index]-value) > 1e-12 + 1e-8*abs(value):
            raise ArithmeticError("Frozen baseline reward does not replay from cached operators")
    arrays = {"theta": theta, "patch_features": features, "patch_target": target, "rewards": rewards}
    record = {"id": case["id"], "n": n, "methods": list(METHODS), "actual_time_evaluated": False,
              "reward_scope": "fixed_buffer3_dynamics_buffer4_thermal_tau4_local_moment_MSE",
              "global_convergence_certified": False, "rewards": dict(zip(METHODS, rewards.tolist()))}
    if n in config["evaluation"]["actual_time_sizes"]:
        if n not in (6, 8): raise ValueError("Full-system verification is restricted to n6/n8")
        row = np.asarray(case["features"])
        problem = build_problem(row[0], row[1:], config["beta"], J=config["J"], max_sites=8)
        full = DynamicsEvaluator(row[0], row[1:], config["beta"], buffer=None, tau=config["tau"],
                                 J=config["J"], krylov_options=config["krylov"],
                                 problem_factory=lambda _start, _end: problem)
        expected_features = full.expectations_batch(theta)
        times, checks, endpoints = [], [], []
        for name, angles, expected_endpoint in zip(METHODS, theta, expected_features):
            physical = checked_trajectory(problem, angles, config)
            endpoint = np.asarray(physical.pop("endpoint_moments"))
            error = float(np.max(np.abs(endpoint-expected_endpoint)))
            if not physical["all_checks_valid"] or error > config["ode"]["endpoint_agreement_atol"]:
                raise ArithmeticError("Original-generator trajectory disagrees with full Krylov endpoint")
            physical.update(method=name, endpoint_feature_max_abs_error=error)
            times.append(physical["hitting_time"]); checks.append(physical); endpoints.append(endpoint)
        arrays.update(times=np.asarray(times), full_features=expected_features, full_target=full.target,
                      direct_endpoint_features=np.asarray(endpoints))
        record.update(actual_time_evaluated=True, times=dict(zip(METHODS, times)), physical_checks=checks,
                      full_reference=full.diagnostics())
    record["wall_seconds"] = time.perf_counter()-started
    return record, arrays


def _initialize_worker(dataset, cache_bytes):
    global _STORE
    _STORE = CaseStore(dataset, cache_bytes=cache_bytes, allow_test=True)


def _case_job(payload):
    identifier, theta, config, folder, prediction_hash = payload
    folder = Path(folder)
    marker = folder/f"{identifier}.manifest.json"
    if marker.exists():
        manifest = json.loads(marker.read_text())
        if manifest["prediction_freeze_sha256"] != prediction_hash:
            raise ValueError("Completed case belongs to another prediction freeze")
        for name, digest in manifest["artifacts_sha256"].items():
            if sha(folder/name) != digest: raise ValueError("Completed evaluation case changed")
        return json.loads((folder/f"{identifier}.json").read_text())
    case = _STORE.get_case(identifier)
    record, arrays = evaluate_controls(case, theta, config)
    record["prediction_freeze_sha256"] = prediction_hash
    np.savez_compressed(folder/f"{identifier}.npz", **arrays)
    write_json(folder/f"{identifier}.json", record)
    write_json(marker, {"status": "completed", "id": identifier,
                       "prediction_freeze_sha256": prediction_hash,
                       "artifacts_sha256": {f"{identifier}.{suffix}": sha(folder/f"{identifier}.{suffix}") for suffix in ("json", "npz")}})
    print(f"Test {identifier}; n={record['n']}; actual times={record['actual_time_evaluated']}; {record['wall_seconds']:.2f}s", flush=True)
    return record


def summarize(records, config):
    """Equal-size reward summaries and separately scoped small-system times."""
    by_size, time_sizes = {}, {}
    for n in config["sizes"]:
        group = [row for row in records if row["n"] == n]
        reward = np.asarray([[row["rewards"][method] for method in METHODS] for row in group])
        if len(group) != config["splits"][str(n)]["test"] or not np.isfinite(reward).all() or np.any(reward < 0):
            raise ValueError("Incomplete or invalid held-out reward matrix")
        normalized = reward / np.maximum(reward[:, [5]], config["field_reward_floor"])
        teacher = reward / np.maximum(reward[:, [3]], config["field_reward_floor"])
        methods = {name: {"raw_reward": _distribution(reward[:, j]), "reward_over_field": _distribution(normalized[:, j]),
                          "reward_over_patch_teacher": _distribution(teacher[:, j])} for j, name in enumerate(METHODS)}
        paired = {}
        for j, name in enumerate(METHODS[1:], 1):
            margin = config["field_reward_floor"] + config["comparison_relative_tie"]*np.maximum(reward[:, 0], reward[:, j])
            difference = reward[:, 0]-reward[:, j]
            paired[name] = {"nn_wins": int(np.sum(difference < -margin)), "other_wins": int(np.sum(difference > margin)),
                            "ties": int(np.sum(np.abs(difference) <= margin)),
                            "mean_normalized_reward_difference_nn_minus_other": float(np.mean(normalized[:, 0]-normalized[:, j]))}
        by_size[str(n)] = {"count": len(group), "methods": methods, "paired_nn_reward": paired}
        if n in config["evaluation"]["actual_time_sizes"]:
            times = np.asarray([[row["times"][name] for name in METHODS] for row in group])
            if not all(row["actual_time_evaluated"] for row in group) or not np.isfinite(times).all() or np.any(times <= 0):
                raise ValueError("Invalid small-system physical evaluation")
            time_sizes[str(n)] = {"count": len(group), "methods": {name: {"time": _distribution(times[:, j]),
                "time_over_patch_teacher": _distribution(times[:, j]/times[:, 3])} for j, name in enumerate(METHODS)},
                "paired_nn_time": {name: _paired(times[:, 0], times[:, j], config["comparison_relative_tie"], config["seed"]+n*100+j)
                                   for j, name in enumerate(METHODS[1:], 1)}}
        elif any(row["actual_time_evaluated"] for row in group):
            raise ValueError("Unexpected large-system trace-distance calculation")
    return {"instances": len(records), "methods": list(METHODS), "reward_by_size": by_size,
            "equal_size_mean_reward_over_field": {name: float(np.mean([by_size[str(n)]["methods"][name]["reward_over_field"]["mean"]
                                                                      for n in config["sizes"]])) for name in METHODS},
            "actual_time_by_size": time_sizes,
            "actual_trajectory_count": sum(len(row.get("physical_checks", [])) for row in records),
            "scope": "Approximate local reward at all sizes; global trace-distance hitting times only at n6/n8",
            "reference_scope": "Eight-start best-visited patch optimizer and shared-angle search; neither is globally certified",
            "allocation_note": "The mixed NN pools all sizes; each fixed RBF uses same-size training labels only",
            "causal_note": "Both architecture and training distribution differ from the frozen legacy n6 NN",
            "reward_ratio_denominator_floor": config["field_reward_floor"],
            "reward_tie_margin": "1e-12 + relative_tie*max(Q_first,Q_second)",
            "global_convergence_certified_at_large_n": False}


def _verify_training(config, dataset, run):
    manifest = json.loads((run/"manifest.json").read_text())
    provenance = manifest["provenance"]
    if (manifest["status"] != "completed" or provenance["config_sha256"] != canonical_hash(config)
            or provenance["dataset_manifest_sha256"] != sha(dataset/"manifest.json")):
        raise ValueError("Require a completed matching training run")
    for name, digest in provenance["source_fingerprints"].items():
        if sha(ROOT/name) != digest: raise ValueError(f"Frozen training source changed: {name}")
    for name, digest in manifest["artifacts_sha256"].items():
        if sha(run/name) != digest: raise ValueError(f"Frozen training artifact changed: {name}")
    selection = json.loads((run/"selection.json").read_text())
    checkpoint = Path(selection["checkpoint_path"])
    if (selection["status"] != "checkpoint_selected" or sha(checkpoint) != selection["checkpoint_sha256"]
            or selection["training_manifest_sha256"] != sha(dataset/"manifest.json")
            or selection["config_sha256"] != canonical_hash(config)):
        raise ValueError("Selected checkpoint provenance mismatch")
    return manifest, selection, checkpoint


def evaluate(config_path, workers=2, resume=False):
    """Freeze choices, unlock test caches, freeze controls, then compare them."""
    import torch
    from ..patch_nn.model import load_model as load_legacy
    torch.set_num_threads(1)
    if type(workers) is not int or workers < 1: raise ValueError("workers must be positive")
    config_path = Path(config_path).resolve(); config = json.loads(config_path.read_text())
    if tuple(config["evaluation"]["methods"]) != METHODS or config["evaluation"]["actual_time_sizes"] != [6, 8]:
        raise ValueError("Unexpected frozen final-comparison methods or actual-time scope")
    dataset, run, output = [ROOT/config[key] for key in ("dataset_directory", "run_directory", "test_directory")]
    training_manifest, selection, checkpoint = _verify_training(config, dataset, run)
    legacy_path = ROOT/config["legacy_checkpoint"]
    if sha(legacy_path) != config["legacy_checkpoint_sha256"]: raise ValueError("Legacy checkpoint changed")
    sources = dict(training_manifest["provenance"]["source_fingerprints"])
    for name in ("warmstart/mixed_nn/evaluate.py", "warmstart/patch_nn/evaluate.py", "warmstart/patch_nn/model.py"):
        sources[name] = sha(ROOT/name)
    provenance = {"config_sha256": canonical_hash(config), "config_file_sha256": sha(config_path),
                  "training_manifest_sha256": sha(run/"manifest.json"), "dataset_manifest_sha256": sha(dataset/"manifest.json"),
                  "source_fingerprints": sources, "legacy_checkpoint_sha256": sha(legacy_path)}
    marker = output/"manifest.json"
    if output.exists() and any(output.iterdir()):
        if not resume or not marker.exists(): raise FileExistsError("Final output exists; use --resume for identical protocol")
        manifest = json.loads(marker.read_text())
        if manifest["provenance"] != provenance: raise ValueError("Resume provenance changed")
        if manifest["status"] == "completed":
            for name, digest in manifest["artifacts_sha256"].items():
                if sha(output/name) != digest: raise ValueError("Completed test artifact changed")
            return json.loads((output/"summary.json").read_text())
    else:
        output.mkdir(parents=True, exist_ok=True)
        manifest = {"schema_version": 1, "status": "preparing", "provenance": provenance, "active_wall_seconds": 0.}
        write_json(output/"config.json", config); write_json(marker, manifest)
    started = time.perf_counter()
    try:
        frozen = {"schema_version": 1, "status": "choices_frozen", "choices_frozen_before_test": True,
                  "checkpoint_path": str(checkpoint.resolve()), "checkpoint_sha256": sha(checkpoint),
                  "rbf_choice": config["interpolation"], "rbf_choice_sha256": canonical_hash(config["interpolation"]),
                  "config_sha256": canonical_hash(config), "training_manifest_sha256": sha(dataset/"manifest.json"),
                  "training_selection_sha256": sha(run/"selection.json"), "legacy_checkpoint_sha256": sha(legacy_path),
                  "methods": list(METHODS), "actual_time_sizes": [6, 8],
                  "horizon_diagnostic": config["evaluation"]["horizon_diagnostic"]}
        choice_path = output/"selection.json"
        if choice_path.exists():
            if json.loads(choice_path.read_text()) != frozen: raise ValueError("Frozen choices changed on resume")
        else: write_json(choice_path, frozen)
        # This call is the only unlock; it verifies all hashes before test physics.
        generate_test(dataset, choice_path, workers=workers, resume=resume)
        rows = load_split(dataset, "test")
        prediction_path = output/"prediction_freeze.json"
        if prediction_path.exists():
            freeze = json.loads(prediction_path.read_text())
            if freeze["selection_sha256"] != sha(choice_path): raise ValueError("Prediction selection changed")
            for name, digest in freeze["artifacts_sha256"].items():
                if sha(output/name) != digest: raise ValueError("Frozen predictions changed")
        else:
            model, _ = load_model(checkpoint); legacy, _ = load_legacy(legacy_path)
            train = load_split(dataset, "train")
            interpolators = {n: SameSizeRBF([row["features"] for row in train if row["n"] == n],
                                            [row["teacher_angles"] for row in train if row["n"] == n], config) for n in config["sizes"]}
            outputs, timings = prepare_predictions(rows, model, legacy, interpolators, config)
            for n, arrays in outputs.items(): np.savez_compressed(output/f"predictions_n{n:02d}.npz", **arrays)
            write_json(output/"inference.json", {"timings": timings, "rbf": {str(n): obj.diagnostics() for n, obj in interpolators.items()}})
            horizon = config["evaluation"]["horizon_diagnostic"]
            freeze = {"status": "all_controls_frozen_before_comparison", "selection_sha256": sha(choice_path),
                      "test_manifest_sha256": sha(dataset/"test_manifest.json"), "methods": list(METHODS),
                      "horizon_ids": [row["id"] for row in rows if row["n"] == horizon["n"]][:horizon["first_test_cases"]],
                      "artifacts_sha256": {path.name: sha(path) for path in [*[output/f"predictions_n{n:02d}.npz" for n in config["sizes"]], output/"inference.json"]}}
            write_json(prediction_path, freeze)
        if freeze["test_manifest_sha256"] != sha(dataset/"test_manifest.json"): raise ValueError("Test cache manifest changed")
        predictions = {}
        for n in config["sizes"]:
            with np.load(output/f"predictions_n{n:02d}.npz", allow_pickle=False) as arrays:
                if arrays["methods"].tolist() != list(METHODS): raise ValueError("Frozen method order changed")
                predictions.update(zip(arrays["ids"].tolist(), arrays["theta"].copy()))
        if set(predictions) != {row["id"] for row in rows}: raise ValueError("Frozen prediction IDs differ from test design")
        records_folder = output/"records"; records_folder.mkdir(exist_ok=True)
        jobs = [(row["id"], predictions[row["id"]], config, str(records_folder), sha(prediction_path)) for row in rows]
        manifest.update(status="evaluating", selection_sha256=sha(choice_path), prediction_freeze_sha256=sha(prediction_path))
        write_json(marker, manifest)
        if workers == 1:
            _initialize_worker(str(dataset), config["training"]["cache_bytes"])
            try: records = [_case_job(job) for job in jobs]
            finally: _STORE.close()
        else:
            with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_initialize_worker,
                                     initargs=(str(dataset), config["training"]["cache_bytes"])) as pool:
                records = list(pool.map(_case_job, jobs))
        horizon_records = []
        supplement = output/"horizon"; supplement.mkdir(exist_ok=True)
        store = CaseStore(dataset, cache_bytes=config["training"]["cache_bytes"], allow_test=True)
        try:
            for identifier in freeze["horizon_ids"]:
                path = supplement/f"{identifier}.json"
                sidecar = supplement/f"{identifier}.manifest.json"
                if sidecar.exists():
                    saved = json.loads(sidecar.read_text())
                    if saved["prediction_freeze_sha256"] != sha(prediction_path): raise ValueError("Horizon prediction freeze changed")
                    for name, digest in saved["artifacts_sha256"].items():
                        if sha(supplement/name) != digest: raise ValueError("Horizon artifact changed")
                    horizon_records.append(json.loads(path.read_text())); continue
                case = store.get_case(identifier); row = case["features"]
                dynamics = DynamicsEvaluator(row[0], row[1:], config["beta"], buffer=config["dynamics_buffer"],
                    tau=config["evaluation"]["horizon_diagnostic"]["tau"], J=config["J"], krylov_options=config["krylov"])
                features = dynamics.expectations_batch(predictions[identifier]); target = case["target"]
                rewards = np.mean((features-target)**2, axis=1)
                item = {"id": identifier, "n": case["n"], "tau": config["evaluation"]["horizon_diagnostic"]["tau"],
                        "rewards": dict(zip(METHODS, rewards.tolist())), "dynamics": dynamics.diagnostics(),
                        "used_for_selection": False, "spatial_error_audit": False,
                        "scope": "Horizon sensitivity on unchanged controls and buffers; no global convergence certificate"}
                np.savez_compressed(supplement/f"{identifier}.npz", features=features, target=target, rewards=rewards, theta=predictions[identifier])
                write_json(path, item)
                write_json(sidecar, {"prediction_freeze_sha256": sha(prediction_path), "artifacts_sha256": {
                    f"{identifier}.{suffix}": sha(supplement/f"{identifier}.{suffix}") for suffix in ("json", "npz")}})
                horizon_records.append(item)
        finally: store.close()
        summary = summarize(records, config)
        summary.update(status="completed", horizon_diagnostic=horizon_records, selected_checkpoint=selection,
                       wall_seconds_this_invocation=time.perf_counter()-started)
        write_json(output/"summary.json", summary)
        if (sha(run/"manifest.json") != provenance["training_manifest_sha256"] or sha(dataset/"manifest.json") != provenance["dataset_manifest_sha256"]
                or sha(config_path) != provenance["config_file_sha256"] or sha(legacy_path) != provenance["legacy_checkpoint_sha256"]
                or any(sha(ROOT/name) != digest for name, digest in sources.items())):
            raise RuntimeError("Frozen sources/config/training changed during evaluation")
        manifest.update(status="completed", active_wall_seconds=manifest["active_wall_seconds"]+time.perf_counter()-started,
                        actual_trajectory_count=summary["actual_trajectory_count"],
                        artifacts_sha256={str(path.relative_to(output)): sha(path) for path in sorted(output.rglob("*"))
                                          if path.is_file() and path != marker and not path.name.endswith(".tmp")})
        write_json(marker, manifest)
        return summary
    except BaseException as error:
        manifest.update(status="interrupted", last_error_type=type(error).__name__, last_error=str(error),
                        active_wall_seconds=manifest["active_wall_seconds"]+time.perf_counter()-started)
        write_json(marker, manifest)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT/"configs/mixed_nn_v1.json"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    evaluate(args.config, workers=args.workers, resume=args.resume)
