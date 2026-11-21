"""Validation-time physical selection and frozen final n6 NN comparison."""
from __future__ import annotations
import os
for _thread_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_thread_var] = "1"
import argparse
import json
from pathlib import Path
import time
import numpy as np
from scipy.interpolate import RBFInterpolator
from ..angle_study.benchmark import make_starts, optimize_run
from ..angle_study.objective import ProductAngleObjective
from ..krylov_patch.backend import DynamicsEvaluator, build_problem
from ..krylov_patch.supplemental import direct_trajectory
from ..patch_study.backend import default_observable_specs
from ..patch_study.benchmark import canonical_hash, sha, write_json, _distribution
from .data import ROOT, load_split, generate_test

METHODS = ("nn", "rbf", "patch_teacher", "full_reward_optimizer", "field_aligned", "meanfield", "zero", "plus", "shared_angle")


def summarize_times(times, teacher_times):
    times, teacher_times = np.asarray(times, float), np.asarray(teacher_times, float)
    if times.shape != teacher_times.shape or not np.isfinite(times).all() or (times <= 0).any() or (teacher_times <= 0).any():
        raise ValueError("Require finite positive aligned physical hitting times")
    ratios = times / teacher_times
    return {"mean_ratio": float(ratios.mean()), "median_ratio": float(np.median(ratios)),
            "p90_ratio": float(np.quantile(ratios, .9)), "max_ratio": float(ratios.max()),
            "mean_time": float(times.mean()), "median_time": float(np.median(times))}


def checked_trajectory(problem, theta, config):
    """Fixed same-state numerical retries; no selection or tolerance relaxation."""
    attempts = []
    for rtol, atol in config["ode_retry_tolerances"]:
        settings = {**config, "ode": {**config["ode"], "rtol": rtol, "atol": atol}}
        started = time.perf_counter()
        try:
            result = direct_trajectory(problem, np.asarray(theta, float), default_observable_specs(problem.n), settings)
        except ArithmeticError as error:
            attempts.append({"rtol": rtol, "atol": atol, "valid": False, "error": str(error), "wall_seconds": time.perf_counter()-started})
            continue
        attempts.append({"rtol": rtol, "atol": atol, "valid": True, "wall_seconds": time.perf_counter()-started})
        result["retry_attempts"] = attempts
        result["retry_count"] = len(attempts) - 1
        result["total_attempt_wall_seconds"] = sum(item["wall_seconds"] for item in attempts)
        return result
    raise ArithmeticError(f"All fixed-tolerance attempts failed on the unchanged state: {attempts}")


class ValidationEvaluator:
    def __init__(self, dataset_dir, config):
        started = time.perf_counter()
        self.dataset_dir, self.config = Path(dataset_dir), config
        data = load_split(self.dataset_dir, "validation")
        self.features, self.teacher_angles, self.ids = data["features"], data["teacher_angles"], data["ids"]
        del data
        self.problems = [build_problem(row[0], row[1:], config["beta"], max_sites=6) for row in self.features]
        self.teacher_times, self.reference_diagnostics = [], []
        for index, (problem, theta) in enumerate(zip(self.problems, self.teacher_angles)):
            result = checked_trajectory(problem, theta, config)
            result.pop("endpoint_moments")
            self.teacher_times.append(result["hitting_time"]); self.reference_diagnostics.append(result)
            if (index + 1) % 16 == 0:
                print(f"Validation teacher truth {index+1}/{len(self.problems)}", flush=True)
        self.teacher_times = np.asarray(self.teacher_times)
        self.initialization_seconds = time.perf_counter() - started
        self.calls = 0

    def evaluate(self, theta):
        theta = np.asarray(theta, float)
        if theta.shape != (len(self.problems), 6) or not np.isfinite(theta).all():
            raise ValueError("Validation angles must have shape[64,6] and be finite")
        started, times, diagnostics = time.perf_counter(), [], []
        for problem, angles in zip(self.problems, theta):
            result = checked_trajectory(problem, angles, self.config)
            result.pop("endpoint_moments")
            times.append(result["hitting_time"]); diagnostics.append(result)
        times = np.asarray(times); self.calls += 1
        return {"times": times, "ratios": times / self.teacher_times,
                "summary": summarize_times(times, self.teacher_times), "diagnostics": diagnostics,
                "wall_seconds": time.perf_counter() - started}

    def diagnostics(self):
        return {"initialization_seconds": self.initialization_seconds, "evaluation_calls": self.calls,
                "teacher_times": self.teacher_times.tolist(), "reference_diagnostics": self.reference_diagnostics,
                "full_problems_cached": len(self.problems), "no_full_liouvillian_spectrum": True}


class ReflectedRBF:
    """Train-only reflected augmentation plus equivariant cos/sin averaging."""
    def __init__(self, features, angles, choice, config):
        self.config, self.choice = config, dict(choice)
        started = time.perf_counter()
        reflected = np.asarray(features).copy(); reflected[:, 1:] = reflected[:, 1:][:, ::-1]
        self.nodes = np.concatenate((features, reflected))
        labels = np.concatenate((angles, np.asarray(angles)[:, ::-1]))
        self.targets = np.concatenate((np.cos(labels), np.sin(labels)), axis=1)
        self.interpolator = RBFInterpolator(self.normalize(self.nodes), self.targets, kernel=choice["kernel"],
                                            smoothing=choice["smoothing"], degree=1 if choice["kernel"] == "cubic" else 0)
        self.fit_seconds = time.perf_counter() - started
        self.fallback_components = 0

    def normalize(self, features):
        bounds = self.config["input_bounds"]
        lower = np.asarray([bounds["hx"][0]] + [bounds["hz_sites"][0]] * 6)
        upper = np.asarray([bounds["hx"][1]] + [bounds["hz_sites"][1]] * 6)
        return 2 * (np.asarray(features, float) - lower) / (upper - lower) - 1

    def predict(self, features):
        features = np.asarray(features, float)
        reflected = features.copy(); reflected[:, 1:] = reflected[:, 1:][:, ::-1]
        direct, mirror = self.interpolator(self.normalize(features)), self.interpolator(self.normalize(reflected))
        mirror = np.concatenate((mirror[:, :6][:, ::-1], mirror[:, 6:][:, ::-1]), axis=1)
        values = (direct + mirror) / 2
        angles = np.arctan2(values[:, 6:], values[:, :6])
        ambiguous = np.hypot(values[:, :6], values[:, 6:]) <= 1e-12
        field = np.arctan2(features[:, :1], features[:, 1:])
        angles[ambiguous] = field[ambiguous]
        self.fallback_components += int(ambiguous.sum())
        return angles

    def diagnostics(self):
        arrays = [value for value in vars(self.interpolator).values() if isinstance(value, np.ndarray)]
        return {"choice": self.choice, "train_augmented_nodes": len(self.nodes), "fit_seconds": self.fit_seconds,
                "retained_array_bytes": self.nodes.nbytes + self.targets.nbytes + sum(value.nbytes for value in arrays),
                "dense_system_matrix_payload_estimate_bytes": (len(self.nodes) + (8 if self.choice["kernel"] == "cubic" else 1))**2 * 8,
                "fallback_angle_components": self.fallback_components, "fallback_rule": "field_aligned_for_cos_sin_norm_at_most1e-12",
                "memory_note": "Array payload/linear-system estimate, not measured peak RSS"}


class CachedObjective:
    """Small NumPy adapter for inference-only costs and shared-angle baseline."""
    def __init__(self, data, index):
        self.n, self.geometry, self.target = 6, data["geometry"], data["target"][index]
        self.operators = [group[index] for group in data["operators"]]

    def features(self, theta):
        values = np.empty(len(self.target))
        for geometry, operators in zip(self.geometry, self.operators):
            first, last = geometry["interval"]
            ket = np.asarray([1.])
            for angle in np.asarray(theta)[first:last+1]:
                ket = np.kron(ket, [np.cos(angle/2), np.sin(angle/2)])
            values[geometry["indices"]] = np.einsum("i,mij,j->m", ket, operators, ket, optimize=True)
        return values

    def value(self, theta):
        return float(np.mean((self.features(theta)-self.target)**2))


def _prediction_timing(function, features):
    for _ in range(3): function(features)
    started = time.perf_counter()
    for _ in range(20): function(features)
    batch = (time.perf_counter()-started)/20
    started = time.perf_counter()
    for _ in range(100): function(features[:1])
    single = (time.perf_counter()-started)/100
    return {"batch_size": len(features), "batch_seconds": batch, "single_seconds": single,
            "includes_physics": False, "regime": "warmed_CPU_end_to_end_prediction_including_numpy_conversion"}


def _paired(first, second, tolerance, seed):
    ratio = np.asarray(first)/np.asarray(second)
    logs = np.log(ratio)
    samples = np.random.default_rng(seed).integers(0, len(ratio), size=(5000,len(ratio)))
    limits = np.exp(np.quantile(logs[samples].mean(axis=1), [.025,.975]))
    return {"first_wins": int(np.sum(ratio<1-tolerance)), "second_wins": int(np.sum(ratio>1+tolerance)),
            "ties": int(np.sum(np.abs(ratio-1)<=tolerance)), "mean_ratio_first_over_second": float(ratio.mean()),
            "geometric_ratio_first_over_second": float(np.exp(logs.mean())), "paired_bootstrap_95_interval": limits.tolist(),
            "bootstrap_draws": 5000, "bootstrap_seed": seed, "inference": "exploratory_paired_Hamiltonian_bootstrap"}


def final_test(config_path, run_dir=None):
    from .model import load_model, predict_angles
    from .baselines import optimize_shared_angle
    total_started = time.perf_counter()
    config_path = Path(config_path); config = json.loads(config_path.read_text())
    dataset = ROOT / config["dataset_directory"]
    run_dir = Path(run_dir) if run_dir is not None else ROOT / config["run_directory"]
    run_manifest_path = run_dir/"manifest.json"
    run_manifest = json.loads(run_manifest_path.read_text())
    run_manifest_hash = sha(run_manifest_path)
    provenance = run_manifest["provenance"]
    if (run_manifest["status"] != "completed" or provenance["config_sha256"] != canonical_hash(config)
            or provenance["dataset_manifest_sha256"] != sha(dataset/"manifest.json")):
        raise ValueError("Final evaluation requires a completed matching training run")
    for name, digest in provenance["source_fingerprints"].items():
        if sha(ROOT/name) != digest:
            raise ValueError(f"Frozen training source changed: {name}")
    for name, digest in run_manifest["artifacts_sha256"].items():
        if sha(run_dir/name) != digest:
            raise ValueError(f"Training artifact hash mismatch: {name}")
    output = ROOT / config["test_directory"]
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing nonempty final-test output {output}")
    output.mkdir(parents=True, exist_ok=True); (output/"records").mkdir()
    source_names = ["warmstart/patch_nn/evaluate.py", "warmstart/patch_nn/data.py", "warmstart/patch_nn/model.py",
                    "warmstart/patch_nn/objective.py", "warmstart/patch_nn/training.py", "warmstart/patch_nn/baselines.py"]
    training_manifest = json.loads((dataset/"manifest.json").read_text())
    source_names += list(training_manifest["source_fingerprints"])
    source_names += list(provenance["source_fingerprints"])
    sources = {name:sha(ROOT/name) for name in sorted(set(source_names))}
    selection = json.loads((run_dir/"selection.json").read_text())
    checkpoint = Path(selection["checkpoint_path"])
    if not checkpoint.is_absolute(): checkpoint = run_dir/checkpoint
    if (selection["status"] != "checkpoint_selected" or sha(checkpoint) != selection["checkpoint_sha256"]
            or selection["training_manifest_sha256"] != sha(dataset/"manifest.json")
            or selection["config_sha256"] != canonical_hash(config)):
        raise ValueError("Training checkpoint selection/config/dataset provenance mismatch")
    model, _ = load_model(checkpoint)
    rbf_selection_started = time.perf_counter()
    train = load_split(dataset,"train")
    features, labels = train["features"], train["teacher_angles"]
    del train
    validation = ValidationEvaluator(dataset,config)
    candidates = []
    for kernel in config["interpolation"]["kernels"]:
        for smoothing in config["interpolation"]["smoothings"]:
            choice = {"kernel":kernel,"smoothing":smoothing}
            interpolator = ReflectedRBF(features,labels,choice,config)
            predicted = interpolator.predict(validation.features)
            physical = validation.evaluate(predicted)
            candidates.append({"choice":choice,"summary":physical["summary"],"costs":interpolator.diagnostics(),
                               "theta":predicted.tolist(),"times":physical["times"].tolist(),
                               "physical_diagnostics":physical["diagnostics"]})
            print(f"Validation RBF {choice}: mean actual ratio {physical['summary']['mean_ratio']:.6f}",flush=True)
    winner = min(range(len(candidates)),key=lambda i:candidates[i]["summary"]["mean_ratio"])
    rbf_choice = candidates[winner]["choice"]
    write_json(output/"validation_rbf.json",{"candidates":candidates,"selected_index":winner,
                                         "teacher_reference":validation.diagnostics()})
    rbf_selection_seconds = time.perf_counter()-rbf_selection_started
    frozen = {"schema_version":1,"status":"choices_frozen","choices_frozen_before_test":True,
              "checkpoint_path":str(checkpoint.resolve()),"checkpoint_sha256":sha(checkpoint),
              "rbf_choice":rbf_choice,"rbf_choice_sha256":canonical_hash(rbf_choice),
              "config_sha256":canonical_hash(config),"training_manifest_sha256":sha(dataset/"manifest.json"),
              "training_selection_sha256":sha(run_dir/"selection.json"),"methods":list(METHODS),
              "rbf_fit_scope":"train_only_with_known_reflection_augmentation_and_symmetrization"}
    choice_path=output/"selection.json";write_json(choice_path,frozen)
    choice_hash=sha(choice_path)
    del validation
    generation_started=time.perf_counter()
    generate_test(dataset,choice_path)
    test_generation_seconds=time.perf_counter()-generation_started
    prediction_started=time.perf_counter()
    test=load_split(dataset,"test")
    rbf=ReflectedRBF(features,labels,rbf_choice,config)
    predictions=np.empty((len(test["ids"]),len(METHODS),6))
    predictions[:,0]=predict_angles(model,test["features"]);predictions[:,1]=rbf.predict(test["features"])
    predictions[:,2]=test["teacher_angles"]
    design={row["id"]:row for row in json.loads((dataset/"design.json").read_text())}
    problems,full_features,full_targets,baseline_records=[],[],[],[]
    patch_rewards=np.empty(predictions.shape[:2]);full_rewards=np.empty_like(patch_rewards)
    for index,identifier in enumerate(test["ids"].tolist()):
        entry=design[identifier];problem=build_problem(**entry["parameters"],max_sites=6)
        full=DynamicsEvaluator(**entry["parameters"],buffer=None,tau=config["tau"],krylov_options=config["krylov"],
                               problem_factory=lambda first,last,p=problem:p)
        objective=ProductAngleObjective(full,full.target)
        starts=make_starts(entry["parameters"],entry["seed"])
        runs=[optimize_run(objective,theta,config) for theta in starts["theta"]]
        chosen=int(np.argmin([run["best_cost"] for run in runs]))
        predictions[index,3]=runs[chosen]["best_theta"]
        predictions[index,4:8]=starts["theta"][:4]
        cached=CachedObjective(test,index);shared=optimize_shared_angle(cached)
        predictions[index,8]=shared["theta"]
        expected=full.expectations_batch(predictions[index])
        full_features.append(expected);full_targets.append(full.target.copy());problems.append(problem)
        patch_rewards[index]=[cached.value(theta) for theta in predictions[index]]
        full_rewards[index]=np.mean((expected-full.target)**2,axis=1)
        baseline_records.append({"id":identifier,"full_reward_optimizer_selected_run":chosen,
                                 "full_reward_optimizer_runs":[{k:v for k,v in run.items() if k!="history"} for run in runs],
                                 "shared_angle":shared,"full_reference_costs":full.diagnostics()})
        if (index+1)%8==0:print(f"Frozen-method predictions/baselines {index+1}/64",flush=True)
    full_features=np.asarray(full_features);full_targets=np.asarray(full_targets)
    np.savez_compressed(output/"predictions.npz",ids=test["ids"],features=test["features"],methods=np.asarray(METHODS),
                        theta=predictions,patch_reward=patch_rewards,full_reward=full_rewards,
                        full_features=full_features,full_target=full_targets)
    write_json(output/"baselines.json",baseline_records)
    prediction_hash=sha(output/"predictions.npz")
    write_json(output/"prediction_freeze.json",{"selection_sha256":choice_hash,"predictions_sha256":prediction_hash,
                                               "all_predictions_frozen_before_any_test_trajectory":True})
    prediction_seconds=time.perf_counter()-prediction_started
    physical_started=time.perf_counter()
    times=np.empty(predictions.shape[:2]);physical_records=[]
    for index,problem in enumerate(problems):
        checked=[]
        for method,theta in enumerate(predictions[index]):
            result=checked_trajectory(problem,theta,config)
            endpoint=result.pop("endpoint_moments")
            error=float(np.max(np.abs(endpoint-full_features[index,method])))
            if error>config["ode"]["endpoint_agreement_atol"]:
                raise ArithmeticError("Final test direct GKLS/full Krylov endpoint mismatch")
            result["endpoint_krylov_max_abs_error"]=error
            times[index,method]=result["hitting_time"];checked.append(result)
        row={"id":str(test["ids"][index]),"methods":{name:checked[j] for j,name in enumerate(METHODS)}}
        physical_records.append(row);write_json(output/"records"/f"{row['id']}.json",row)
        if (index+1)%8==0:print(f"Final physical evaluation {index+1}/64",flush=True)
    np.savez_compressed(output/"times.npz",ids=test["ids"],methods=np.asarray(METHODS),times=times)
    physical_seconds=time.perf_counter()-physical_started
    summary={"status":"completed","methods":{name:summarize_times(times[:,j],times[:,2]) for j,name in enumerate(METHODS)},
             "nn_vs_rbf":_paired(times[:,0],times[:,1],config["comparison_relative_tie"],config["seed"]+90),
             "nn_vs_baselines":{name:_paired(times[:,0],times[:,j],config["comparison_relative_tie"],config["seed"]+90+j)
                                for j,name in enumerate(METHODS) if j not in (0,1)},
             "all_physical_checks_valid":True,"physical_check_count":int(times.size),"test_count":len(times),
             "reference_scope":"patch_teacher_and_full_reward_optimizer_are_finite_budget_surrogate_references",
             "rbf_choice":rbf_choice,"rbf_costs":rbf.diagnostics(),
             "inference_costs":{"nn":_prediction_timing(lambda x:predict_angles(model,x),test["features"]),
                                "rbf":_prediction_timing(rbf.predict,test["features"])},
             "nn_parameter_count":sum(parameter.numel() for parameter in model.parameters())}
    summary["stage_wall_seconds"]={"rbf_validation_and_selection_including_reference_setup":rbf_selection_seconds,
                                    "test_cache_generation":test_generation_seconds,
                                    "prediction_and_reference_preparation":prediction_seconds,
                                    "physical_test_trajectories":physical_seconds,
                                    "total_final_test_before_manifest_write":time.perf_counter()-total_started}
    write_json(output/"summary.json",summary)
    if (sha(checkpoint)!=frozen["checkpoint_sha256"] or sha(choice_path)!=choice_hash
            or sha(output/"predictions.npz")!=prediction_hash
            or sha(run_manifest_path)!=run_manifest_hash
            or {name:sha(ROOT/name) for name in sources}!=sources):
        raise RuntimeError("Frozen final sources/checkpoint/choices/predictions changed")
    manifest={"status":"completed","config_sha256":canonical_hash(config),"source_fingerprints":sources,
              "training_manifest_sha256":sha(dataset/"manifest.json"),"test_data_manifest_sha256":sha(dataset/"test_manifest.json"),
              "training_run_manifest_sha256":run_manifest_hash,
              "selection_sha256":choice_hash,"checkpoint_sha256":sha(checkpoint),
              "artifacts_sha256":{str(path.relative_to(output)):sha(path) for path in sorted(output.rglob("*")) if path.is_file() and path.name!="manifest.json"}}
    write_json(output/"manifest.json",manifest)
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--config",default=str(ROOT/"configs/patch_nn_n6_v1.json"))
    parser.add_argument("--run-dir");arguments=parser.parse_args();final_test(arguments.config,arguments.run_dir)
