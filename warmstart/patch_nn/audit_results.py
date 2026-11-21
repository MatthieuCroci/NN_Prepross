"""Read-only final artifact/selection/metric audit; no physical simulations."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
for _thread_variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_thread_variable] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def _same(actual,expected,label):
    if not np.allclose(actual,expected,rtol=2e-12,atol=2e-13):
        raise ArithmeticError(f"Numerical mismatch: {label}")


def _summary(times,reference):
    ratio=np.asarray(times)/reference
    return {"mean_ratio":float(ratio.mean()),"median_ratio":float(np.median(ratio)),
            "p90_ratio":float(np.quantile(ratio,.9)),"max_ratio":float(ratio.max()),
            "mean_time":float(np.mean(times)),"median_time":float(np.median(times))}


def _paired(first,second,tolerance,seed):
    ratio=np.asarray(first)/second;logs=np.log(ratio)
    indices=np.random.default_rng(seed).integers(0,len(ratio),size=(5000,len(ratio)))
    return {"first_wins":int(np.sum(ratio<1-tolerance)),"second_wins":int(np.sum(ratio>1+tolerance)),
            "ties":int(np.sum(np.abs(ratio-1)<=tolerance)),"mean_ratio_first_over_second":float(ratio.mean()),
            "geometric_ratio_first_over_second":float(np.exp(logs.mean())),
            "paired_bootstrap_95_interval":np.exp(np.quantile(logs[indices].mean(axis=1),[.025,.975])).tolist()}


def audit(config_path,output_path=None):
    config=json.loads(Path(config_path).read_text())
    dataset=ROOT/config["dataset_directory"];training=ROOT/config["run_directory"];test=ROOT/config["test_directory"]
    consumed={};verified_artifacts=0;verified_sources={}
    def read(path):
        path=Path(path);consumed[str(path.relative_to(ROOT))]=sha(path)
        return json.loads(path.read_text())
    def verify_manifest(folder,name="manifest.json",expected=None):
        nonlocal verified_artifacts
        manifest=read(folder/name)
        if expected is not None and manifest["status"]!=expected:
            raise ValueError(f"Unexpected status in {folder/name}")
        for relative,digest in manifest["artifacts_sha256"].items():
            path=folder/relative
            if sha(path)!=digest:raise ValueError(f"Artifact hash mismatch: {path}")
            verified_artifacts+=1
        fingerprints=manifest.get("source_fingerprints",manifest.get("provenance",{}).get("source_fingerprints",{}))
        for name,digest in fingerprints.items():
            if sha(ROOT/name)!=digest:raise ValueError(f"Frozen source hash mismatch: {name}")
            verified_sources[name]=digest
        return manifest
    data_manifest=verify_manifest(dataset,expected="train_validation_ready")
    test_data_manifest=verify_manifest(dataset,"test_manifest.json","test_data_ready")
    train_manifest=verify_manifest(training,expected="completed")
    final_manifest=verify_manifest(test,expected="completed")
    config_hash=canonical_hash(config)
    if any(m["config_sha256"]!=config_hash for m in (data_manifest,test_data_manifest,final_manifest)):
        raise ValueError("Dataset/final configuration hashes disagree")
    if train_manifest["provenance"]["config_sha256"]!=config_hash:
        raise ValueError("Training configuration hash mismatch")
    if final_manifest["training_run_manifest_sha256"]!=sha(training/"manifest.json"):
        raise ValueError("Final result does not bind the completed training run")
    for value in (train_manifest["provenance"]["dataset_manifest_sha256"],test_data_manifest["training_manifest_sha256"],
                  final_manifest["training_manifest_sha256"]):
        if value!=sha(dataset/"manifest.json"):raise ValueError("Immutable training-data manifest chain failed")
    if final_manifest["test_data_manifest_sha256"]!=sha(dataset/"test_manifest.json"):
        raise ValueError("Final test-data manifest chain failed")
    design=read(dataset/"design.json")
    keys=set();split_ids={name:[] for name in config["splits"]}
    for row in design:
        features=tuple(row["features"]);key=min(features,(features[0],*features[:0:-1]))
        if key in keys:raise ValueError("Hamiltonian/reflection overlap in split design")
        keys.add(key);split_ids[row["split"]].append(row["id"])
    if {k:len(v) for k,v in split_ids.items()}!=config["splits"]:
        raise ValueError("Split count mismatch")
    split_arrays={}
    for split in config["splits"]:
        with np.load(dataset/f"{split}.npz",allow_pickle=False) as arrays:
            split_arrays[split]={key:arrays[key].copy() for key in arrays.files}
        if split_arrays[split]["ids"].tolist()!=split_ids[split]:raise ValueError("Split ID/order mismatch")
    teacher_status={}
    for scope,splits in (("train_validation",("train","validation")),("test",("test",))):
        runs,nonconverged,selected_nonconverged,capped,selected_gradients=0,[],[],[],[]
        for split in splits:
            for identifier in split_ids[split]:
                row=read(dataset/"cache"/f"{identifier}.json")
                best=int(np.argmin([item["best_cost"] for item in row["teacher_runs"]]))
                if row["winner_run_index"]!=best:raise ValueError("Teacher own-cost argmin changed")
                for index,item in enumerate(row["teacher_runs"]):
                    runs+=1
                    if item["best_cost"]>item["initial_cost"]+1e-14:raise ValueError("Teacher lost its included seed")
                    if item["evaluation_count"]>config["optimizer"]["max_evaluations"]:raise ValueError("Teacher exceeded budget")
                    if not item["success"]:nonconverged.append(f"{identifier}:{index}")
                    if item["evaluation_count"]>=config["optimizer"]["max_evaluations"]:capped.append(f"{identifier}:{index}")
                if not row["teacher_runs"][best]["success"]:
                    selected_nonconverged.append(identifier);selected_gradients.append(row["teacher_runs"][best]["best_gradient_norm"])
        teacher_status[scope]={"run_count":runs,"nonconverged_count":len(nonconverged),"nonconverged_runs":nonconverged,
                               "at_budget_cap_count":len(capped),"selected_nonconverged_count":len(selected_nonconverged),
                               "selected_nonconverged_ids":selected_nonconverged,
                               "selected_nonconverged_unscaled_gradient_norms":selected_gradients}
    reference=read(training/"validation_reference.json")
    teacher_times=np.asarray(reference["teacher_times"])
    seed_winners=[];validation_checks=0
    for seed in config["training"]["seeds"]:
        checks=read(training/f"seed_{seed}"/"validation_checks.json")
        for row in checks:
            predicted=np.asarray(row["times"])
            expected=_summary(predicted,teacher_times)
            for key,value in expected.items():_same(row["validation_time"][key],value,f"validation {seed} {key}")
            _same(row["ratios"],predicted/teacher_times,"validation ratios")
            validation_checks+=1
        best=min(checks,key=lambda row:row["validation_time"]["mean_ratio"])
        seed_summary=read(training/f"seed_{seed}"/"summary.json")
        if (seed_summary["best_stage"],seed_summary["best_epoch"])!=(best["stage"],best["epoch"]):
            raise ValueError("Within-seed physical validation selection mismatch")
        seed_winners.append((seed,best))
    winning_seed,winning_row=min(seed_winners,key=lambda pair:pair[1]["validation_time"]["mean_ratio"])
    trained_selection=read(training/"selection.json")
    if (trained_selection["training_manifest_sha256"]!=sha(dataset/"manifest.json")
            or trained_selection["config_sha256"]!=config_hash):
        raise ValueError("Selected checkpoint metadata no longer binds its training dataset/config")
    if (trained_selection["seed"],trained_selection["stage"],trained_selection["epoch"])!=(winning_seed,winning_row["stage"],winning_row["epoch"]):
        raise ValueError("Across-seed physical selection mismatch")
    choices=read(test/"selection.json")
    if (choices["status"]!="choices_frozen" or not choices["choices_frozen_before_test"]
            or choices["config_sha256"]!=config_hash
            or choices["training_manifest_sha256"]!=sha(dataset/"manifest.json")
            or choices["training_selection_sha256"]!=sha(training/"selection.json")
            or choices["checkpoint_sha256"]!=sha(choices["checkpoint_path"])
            or choices["rbf_choice_sha256"]!=canonical_hash(choices["rbf_choice"])):
        raise ValueError("Final checkpoint/RBF selection chain failed")
    for value in (test_data_manifest["frozen_selection_sha256"],final_manifest["selection_sha256"]):
        if value!=sha(test/"selection.json"):raise ValueError("Test data/results do not bind frozen choices")
    if final_manifest["checkpoint_sha256"]!=trained_selection["checkpoint_sha256"]:
        raise ValueError("Final checkpoint differs from training selection")
    rbf_selection=read(test/"validation_rbf.json")
    rbf_reference=np.asarray(rbf_selection["teacher_reference"]["teacher_times"])
    expected_choices=[{"kernel":kernel,"smoothing":smooth} for kernel in config["interpolation"]["kernels"]
                      for smooth in config["interpolation"]["smoothings"]]
    if [row["choice"] for row in rbf_selection["candidates"]]!=expected_choices:
        raise ValueError("Interpolation candidates changed")
    from .evaluate import ReflectedRBF
    fitted=[]
    for candidate in rbf_selection["candidates"]:
        ratios=np.asarray(candidate["times"])/rbf_reference
        _same(candidate["summary"]["mean_ratio"],ratios.mean(),"RBF physical criterion")
        interpolator=ReflectedRBF(split_arrays["train"]["features"],split_arrays["train"]["teacher_angles"],candidate["choice"],config)
        replay=interpolator.predict(split_arrays["validation"]["features"])
        _same(np.exp(1j*replay),np.exp(1j*np.asarray(candidate["theta"])),"train-only RBF validation replay")
        fitted.append(interpolator)
    rbf_index=min(range(6),key=lambda index:rbf_selection["candidates"][index]["summary"]["mean_ratio"])
    if rbf_index!=rbf_selection["selected_index"] or choices["rbf_choice"]!=expected_choices[rbf_index]:
        raise ValueError("Validation-selected RBF choice mismatch")
    freeze=read(test/"prediction_freeze.json")
    if (not freeze["all_predictions_frozen_before_any_test_trajectory"]
            or freeze["selection_sha256"]!=sha(test/"selection.json")
            or freeze["predictions_sha256"]!=sha(test/"predictions.npz")):
        raise ValueError("Frozen prediction chain failed")
    with np.load(test/"predictions.npz",allow_pickle=False) as payload:
        predictions={name:payload[name].copy() for name in payload.files}
    with np.load(test/"times.npz",allow_pickle=False) as payload:
        times=payload["times"].copy();time_ids=payload["ids"].tolist();time_methods=payload["methods"].tolist()
    methods=predictions["methods"].tolist()
    if (methods!=choices["methods"] or time_methods!=methods or predictions["ids"].tolist()!=split_ids["test"]
            or time_ids!=split_ids["test"] or times.shape!=(64,9) or not np.isfinite(times).all() or (times<=0).any()):
        raise ValueError("Final prediction/time shape, ID, method or positivity mismatch")
    _same(predictions["features"],split_arrays["test"]["features"],"test feature identity")
    _same(predictions["theta"][:,methods.index("patch_teacher")],split_arrays["test"]["teacher_angles"],"unchanged test teacher labels")
    from .model import load_model,predict_angles
    model,_=load_model(choices["checkpoint_path"])
    replay=predict_angles(model,split_arrays["test"]["features"])
    _same(np.exp(1j*replay),np.exp(1j*predictions["theta"][:,0]),"frozen NN prediction replay")
    replay=fitted[rbf_index].predict(split_arrays["test"]["features"])
    _same(np.exp(1j*replay),np.exp(1j*predictions["theta"][:,1]),"train-only selected RBF test replay")
    _same(predictions["full_reward"],np.mean((predictions["full_features"]-predictions["full_target"][:,None,:])**2,axis=-1),"full-system observable rewards")
    summary=read(test/"summary.json")
    reconstructed={}
    for index,method in enumerate(methods):
        reconstructed[method]=_summary(times[:,index],times[:,methods.index("patch_teacher")])
        for key,value in reconstructed[method].items():_same(summary["methods"][method][key],value,f"test {method} {key}")
    paired=_paired(times[:,0],times[:,1],config["comparison_relative_tie"],config["seed"]+90)
    for key,value in paired.items():_same(summary["nn_vs_rbf"][key],value,f"paired RBF {key}")
    for index,method in enumerate(methods):
        if index in (0,1):continue
        expected=_paired(times[:,0],times[:,index],config["comparison_relative_tie"],config["seed"]+90+index)
        for key,value in expected.items():_same(summary["nn_vs_baselines"][method][key],value,f"paired {method} {key}")
    checks=0;maximum_endpoint_error=0.;maximum_crossing_error=0.;retry_count=0
    for row_index,identifier in enumerate(split_ids["test"]):
        row=read(test/"records"/f"{identifier}.json")
        for column,method in enumerate(methods):
            result=row["methods"][method]
            if not result["all_checks_valid"]:raise ArithmeticError("Invalid physical trajectory accepted")
            _same(result["hitting_time"],times[row_index,column],"physical record time")
            if result["endpoint_krylov_max_abs_error"]>config["ode"]["endpoint_agreement_atol"]:
                raise ArithmeticError("Physical endpoint check failed")
            if max(result["trace_error"],result["hermiticity_error"],result["crossing_residual"],-result["minimum_eigenvalue"])>config["ode"]["verification_atol"]:
                raise ArithmeticError("Trajectory numerical validation failed")
            expected_tolerances=config["ode_retry_tolerances"][:len(result["retry_attempts"])]
            if [[a["rtol"],a["atol"]] for a in result["retry_attempts"]]!=expected_tolerances or not result["retry_attempts"][-1]["valid"]:
                raise ValueError("Retry sequence differs from fixed numerical protocol")
            checks+=1;retry_count+=result["retry_count"]
            maximum_endpoint_error=max(maximum_endpoint_error,result["endpoint_krylov_max_abs_error"])
            maximum_crossing_error=max(maximum_crossing_error,result["crossing_residual"])
    if checks!=summary["physical_check_count"] or checks!=576:raise ValueError("Physical check count mismatch")
    report={"status":"passed","verified_artifact_count":verified_artifacts,"source_fingerprints":verified_sources,
            "dataset_counts":config["splits"],"reflection_disjoint_hamiltonians":len(keys),"teacher_optimization_status":teacher_status,
            "validation_checkpoint_count":validation_checks,"selected_seed":winning_seed,"selected_stage":winning_row["stage"],
            "selected_epoch":winning_row["epoch"],"rbf_choice":choices["rbf_choice"],"methods":reconstructed,
            "nn_vs_rbf":paired,"physical_checks":checks,"physical_retry_count":retry_count,
            "max_endpoint_error":maximum_endpoint_error,"max_crossing_error":maximum_crossing_error,
            "neural_and_interpolation_predictions_replayed":True,"new_physical_simulations":0,
            "reference_scope":"finite-budget patch/full-observable reward optimizers; no globally optimal time claim",
            "consumed_json_sha256":consumed,"audit_source_sha256":sha(__file__)}
    if output_path is not None:
        output_path=Path(output_path)
        if output_path.exists():raise FileExistsError("Refusing to overwrite an audit report")
        output_path.parent.mkdir(parents=True,exist_ok=True)
        output_path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--config",default=str(ROOT/"configs/patch_nn_n6_v1.json"))
    parser.add_argument("--output",default=str(ROOT/"results/patch_nn_n6_v1_audit/provenance_metrics.json"))
    arguments=parser.parse_args();report=audit(arguments.config,arguments.output)
    print(json.dumps({key:report[key] for key in ("status","verified_artifact_count","validation_checkpoint_count","physical_checks","nn_vs_rbf")},indent=2))
