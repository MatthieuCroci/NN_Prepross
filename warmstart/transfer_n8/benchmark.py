"""Predeclared zero-shot n6->n8 controls, followed by full-system validation.

Learned controls are frozen before any n8 physics. All numerical baseline
controls are frozen before any hitting-time calculation. The RBF transfer uses
three overlapping n6 windows and is explicitly a fixed transfer heuristic.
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
from scipy.stats import qmc
from ..angle_study.benchmark import make_starts, optimize_run
from ..angle_study.objective import ProductAngleObjective
from ..krylov_patch.backend import DynamicsEvaluator, build_problem, thermal_targets
from ..patch_nn.baselines import optimize_shared_angle
from ..patch_nn.evaluate import ReflectedRBF, checked_trajectory, summarize_times, _paired
from ..patch_study.benchmark import canonical_hash, sha, write_json, _distribution

ROOT = Path(__file__).resolve().parents[2]
METHODS = ("nn", "rbf_window", "patch_teacher", "full_reward_optimizer", "shared_angle", "field_aligned", "meanfield", "zero", "plus")
SHARED_SETTINGS = ("beta", "J", "tau", "epsilon", "rate_normalization", "input_bounds", "dynamics_buffer", "thermal_buffer",
                   "krylov", "optimizer", "ode", "ode_retry_tolerances", "comparison_relative_tie")


def _bounds(features, bounds=None):
    values = np.asarray(features, float)
    if values.ndim != 2 or values.shape[1] != 9 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Require finite features[B,9]=hx,hz0,...,hz7")
    bounds = bounds or {"hx": [.2,1.], "hz_sites": [.1,.3]}
    if (np.any(values[:,0] < bounds["hx"][0]) or np.any(values[:,0] > bounds["hx"][1])
            or np.any(values[:,1:] < bounds["hz_sites"][0]) or np.any(values[:,1:] > bounds["hz_sites"][1])):
        raise ValueError("Transfer inputs lie outside the frozen n6 parameter bounds")
    return values


def predict_chain(model, features):
    import torch
    values = _bounds(features, model.input_bounds)
    with torch.no_grad():
        prediction = model.forward_chain(torch.as_tensor(values[:,0].copy(),dtype=torch.float64),
                                         torch.as_tensor(values[:,1:].copy(),dtype=torch.float64))
    result = prediction.detach().cpu().numpy().copy()
    if result.shape != (len(values),8) or not np.isfinite(result).all():
        raise ArithmeticError("Invalid frozen-network chain prediction")
    return result


def predict_window_rbf(rbf, features, return_diagnostics=False):
    values = _bounds(features)
    combined = np.zeros((len(values),8),complex);coverage=np.zeros(8,int)
    before = getattr(rbf,"fallback_components",0)
    for first in range(3):
        window = np.column_stack((values[:,0],values[:,1+first:1+first+6]))
        angles = np.asarray(rbf.predict(window),float)
        if angles.shape != (len(values),6) or not np.isfinite(angles).all():
            raise ArithmeticError("Invalid frozen n6 RBF window prediction")
        combined[:,first:first+6] += np.exp(1j*angles)
        coverage[first:first+6] += 1
    combined /= coverage
    angles = np.angle(combined)
    ambiguous = np.abs(combined) <= 1e-12
    field = np.arctan2(values[:,:1],values[:,1:])
    angles[ambiguous] = field[ambiguous]
    diagnostics = {"coverage":coverage.tolist(),"window_starts":[0,1,2],"window_length":6,
                   "circular_fallback_angle_components":int(ambiguous.sum()),
                   "circular_fallback_by_site":ambiguous.sum(axis=0).tolist(),
                   "n6_rbf_fallback_angle_components":int(getattr(rbf,"fallback_components",0)-before),
                   "fallback_rule":"field_aligned_when_mean_phasor_magnitude_at_most1e-12",
                   "transfer_kind":"fixed_overlapping_window_heuristic_not_native_n8_fit"}
    return (angles,diagnostics) if return_diagnostics else angles


def _key(features):
    row=tuple(float(value) for value in features)
    return min(row,(row[0],*row[:0:-1]))


def make_design(config, prior_parameters=()):
    if (config["n"]!=8 or config["count"]!=32 or config["seed"]!=2026111315
            or config["beta"]!=.75 or config["J"]!=1. or config["tau"]!=4. or config["epsilon"]!=.01
            or config["dynamics_buffer"]!=3 or config["thermal_buffer"]!=4):
        raise ValueError("Unsupported fixed eight-qubit transfer protocol")
    forbidden={_key([row["hx"],*row["hz_sites"]]) for row in prior_parameters if len(row.get("hz_sites",[]))==8}
    bounds=config["input_bounds"]
    values=qmc.scale(qmc.LatinHypercube(9,seed=config["seed"]).random(32),
                     [bounds["hx"][0]]+[bounds["hz_sites"][0]]*8,
                     [bounds["hx"][1]]+[bounds["hz_sites"][1]]*8)
    order=np.random.default_rng(config["seed"]+1).permutation(32)
    result=[];seen=set()
    for index,original in enumerate(order):
        row=values[original];key=_key(row)
        if key in forbidden or key in seen:raise ArithmeticError("Fresh n8 design overlaps a prior/reflected Hamiltonian")
        seen.add(key)
        result.append({"id":f"n08_h{index:03d}","n":8,"features":row.tolist(),"seed":int(config["seed"]+1000+original),
                       "parameters":{"hx":float(row[0]),"hz_sites":row[1:].tolist(),"beta":config["beta"]}})
    return result


def _prior_designs(output):
    parameters=[];fingerprints={}
    for base in ("results","data","datasets"):
        if not (ROOT/base).exists():continue
        for path in sorted((ROOT/base).rglob("design.json")):
            if path.parent.resolve()==output.resolve():continue
            payload=json.loads(path.read_text())
            rows=payload if isinstance(payload,list) else payload.get("instances",payload.get("design",[]))
            found=[row["parameters"] for row in rows if isinstance(row,dict) and "parameters" in row
                   and len(row["parameters"].get("hz_sites",[]))==8]
            if found:parameters.extend(found);fingerprints[str(path.relative_to(ROOT))]=sha(path)
    return parameters,fingerprints


def _verify_manifest(folder, status):
    manifest=json.loads((folder/"manifest.json").read_text())
    if manifest["status"]!=status:raise ValueError(f"Required completed source: {folder}")
    for name,digest in manifest["artifacts_sha256"].items():
        if sha(folder/name)!=digest:raise ValueError(f"Frozen source artifact drift: {folder/name}")
    sources=manifest.get("source_fingerprints",manifest.get("provenance",{}).get("source_fingerprints",{}))
    for name,digest in sources.items():
        if sha(ROOT/name)!=digest:raise ValueError(f"Frozen source code drift: {name}")
    return manifest,sources


def _load_sources(config):
    source_config=json.loads((ROOT/config["source_config"]).read_text())
    for key in SHARED_SETTINGS:
        if config[key]!=source_config[key]:raise ValueError(f"Transfer changed frozen n6 setting {key}")
    dataset=ROOT/config["source_dataset_directory"];training=ROOT/config["source_run_directory"];test=ROOT/config["source_test_directory"]
    dm,ds=_verify_manifest(dataset,"train_validation_ready")
    tm,ts=_verify_manifest(training,"completed")
    fm,fs=_verify_manifest(test,"completed")
    selection=json.loads((test/"selection.json").read_text());train_selection=json.loads((training/"selection.json").read_text())
    checkpoint=ROOT/config["checkpoint"]
    digest=sha(checkpoint)
    if not(digest==config["checkpoint_expected_sha256"]==selection["checkpoint_sha256"]==train_selection["checkpoint_sha256"]):
        raise ValueError("Transfer checkpoint differs from the frozen selected checkpoint")
    if (canonical_hash(source_config)!=dm["config_sha256"] or selection["config_sha256"]!=dm["config_sha256"]
            or fm["selection_sha256"]!=sha(test/"selection.json") or fm["training_run_manifest_sha256"]!=sha(training/"manifest.json")
            or canonical_hash(selection["rbf_choice"])!=selection["rbf_choice_sha256"]):
        raise ValueError("Frozen n6 selection/dataset chain mismatch")
    names=set(ds)|set(ts)|set(fs)|{"warmstart/transfer_n8/benchmark.py","warmstart/transfer_n8/__init__.py"}
    source_hashes={name:sha(ROOT/name) for name in sorted(names)}
    provenance={"checkpoint":str(checkpoint.resolve()),"checkpoint_sha256":digest,
                "source_run_manifest_sha256":sha(training/"manifest.json"),"source_test_manifest_sha256":sha(test/"manifest.json"),
                "source_dataset_manifest_sha256":sha(dataset/"manifest.json"),"source_selection_sha256":sha(test/"selection.json"),
                "source_train_npz_sha256":sha(dataset/"train.npz"),"source_config_sha256":sha(ROOT/config["source_config"]),
                "rbf_choice":selection["rbf_choice"],"no_n8_training_or_choice":True}
    return source_config,source_hashes,provenance


def _write_npz(path, **arrays):
    path=Path(path);temporary=path.with_suffix(path.suffix+".tmp")
    with temporary.open("wb") as stream:np.savez_compressed(stream,**arrays)
    temporary.replace(path)


def _save_case(folder, record, arrays):
    identifier=record["id"]
    _write_npz(folder/f"{identifier}.npz",**arrays);write_json(folder/f"{identifier}.json",record)
    write_json(folder/f"{identifier}.hashes.json",{"id":identifier,"protocol_sha256":record["protocol_sha256"],
                 "json_sha256":sha(folder/f"{identifier}.json"),"npz_sha256":sha(folder/f"{identifier}.npz")})


def _read_case(folder, identifier, protocol_hash):
    hashes_path=folder/f"{identifier}.hashes.json"
    if not hashes_path.exists():return None
    hashes=json.loads(hashes_path.read_text())
    if hashes["id"]!=identifier or hashes["protocol_sha256"]!=protocol_hash:
        raise ValueError("Per-case resume protocol mismatch")
    for extension in ("json","npz"):
        if sha(folder/f"{identifier}.{extension}")!=hashes[f"{extension}_sha256"]:
            raise ValueError("Per-case resume artifact hash mismatch")
    record=json.loads((folder/f"{identifier}.json").read_text())
    with np.load(folder/f"{identifier}.npz",allow_pickle=False) as payload:arrays={name:payload[name].copy() for name in payload.files}
    if record["id"]!=identifier or record["protocol_sha256"]!=protocol_hash:raise ValueError("Per-case identity mismatch")
    return record,arrays


def prepare_case(entry, learned_angles, config, protocol_hash):
    started=time.perf_counter();parameters=entry["parameters"];cache={}
    def factory(first,last):
        if (first,last) not in cache:
            cache[first,last]=build_problem(parameters["hx"],parameters["hz_sites"][first:last+1],parameters["beta"],max_sites=8)
        return cache[first,last]
    full=DynamicsEvaluator(**parameters,buffer=None,tau=config["tau"],krylov_options=config["krylov"],problem_factory=factory)
    patch=DynamicsEvaluator(**parameters,buffer=3,tau=config["tau"],krylov_options=config["krylov"],problem_factory=factory)
    thermal=thermal_targets(**parameters,buffer=4)
    patch_objective=ProductAngleObjective(patch,thermal.target);full_objective=ProductAngleObjective(full,full.target)
    starts=make_starts(parameters,entry["seed"])
    runs={name:[optimize_run(objective,theta,config) for theta in starts["theta"]]
          for name,objective in (("patch",patch_objective),("full",full_objective))}
    winners={name:int(np.argmin([run["best_cost"] for run in values])) for name,values in runs.items()}
    shared=optimize_shared_angle(patch_objective)
    angles=np.asarray([learned_angles[0],learned_angles[1],runs["patch"][winners["patch"]]["best_theta"],
                       runs["full"][winners["full"]]["best_theta"],shared["theta"],*starts["theta"][:4]])
    patch_features=patch.expectations_batch(angles);full_features=full.expectations_batch(angles)
    arrays={"theta":angles,"patch_features":patch_features,"patch_target":thermal.target.copy(),
            "full_features":full_features,"full_target":full.target.copy(),
            "patch_reward":np.mean((patch_features-thermal.target)**2,axis=1),
            "full_reward":np.mean((full_features-full.target)**2,axis=1)}
    record={**entry,"protocol_sha256":protocol_hash,"methods":list(METHODS),"teacher_winner_indices":winners,
            "teacher_runs":{name:[{key:value for key,value in run.items() if key!="history"} for run in values] for name,values in runs.items()},
            "teacher_history_sha256":{name:[canonical_hash(run["history"]) for run in values] for name,values in runs.items()},
            "shared_angle":shared,"full_costs":full.diagnostics(),"patch_costs":patch.diagnostics(),"thermal_costs":thermal.diagnostics(),
            "objective_costs":{"patch":patch_objective.diagnostics(),"full":full_objective.diagnostics()},
            "optimizer_seconds":{name:sum(run["wall_seconds"] for run in values) for name,values in runs.items()},
            "physics_selected_by_own_reward_only":True,"global_optimum_certified":False,
            "wall_seconds":time.perf_counter()-started}
    return record,arrays


def _prepare_worker(payload):return prepare_case(*payload)


def evaluate_case(entry, prepared_arrays, config, protocol_hash, prediction_hash):
    started=time.perf_counter();problem=build_problem(**entry["parameters"],max_sites=8)
    results={};times=[];endpoints=[]
    for index,method in enumerate(METHODS):
        result=checked_trajectory(problem,prepared_arrays["theta"][index],config)
        endpoint=result.pop("endpoint_moments")
        error=float(np.max(np.abs(endpoint-prepared_arrays["full_features"][index])))
        if error>config["ode"]["endpoint_agreement_atol"]:
            raise ArithmeticError("Transfer full Krylov / independent trajectory endpoint mismatch")
        result["endpoint_krylov_max_abs_error"]=error
        results[method]=result;times.append(result["hitting_time"]);endpoints.append(endpoint)
    record={**entry,"protocol_sha256":protocol_hash,"prediction_freeze_sha256":prediction_hash,
            "methods":results,"all_physical_checks_valid":True,"wall_seconds":time.perf_counter()-started}
    return record,{"times":np.asarray(times),"theta":prepared_arrays["theta"],"direct_endpoint_features":np.asarray(endpoints)}


def _evaluate_worker(payload):return evaluate_case(*payload)


def _timing(function, features):
    for _ in range(3):function(features)
    started=time.perf_counter()
    for _ in range(20):function(features)
    batch=(time.perf_counter()-started)/20
    started=time.perf_counter()
    for _ in range(100):function(features[:1])
    return {"batch_size":len(features),"batch_seconds":batch,"single_seconds":(time.perf_counter()-started)/100,
            "regime":"warmed_CPU_prediction_only_no_physics"}


def aggregate(times, prepared, physical, config):
    times=np.asarray(times)
    summary={"methods":{name:summarize_times(times[:,i],times[:,2]) for i,name in enumerate(METHODS)},
             "nn_vs_comparators":{},"all_physical_checks_valid":True,"physical_check_count":int(times.size),
             "case_count":len(times),"no_retraining":True,"no_nn_refinement":True,
             "reference_scope":"finite_budget_surrogate_optimizers_not_global_time_optima",
             "rbf_scope":"fixed_three_window_n6_transfer_heuristic"}
    for index,name in enumerate(METHODS):
        if index==0:continue
        ratio=times[:,0]/times[:,index]
        summary["nn_vs_comparators"][name]={**_paired(times[:,0],times[:,index],config["comparison_relative_tie"],config["seed"]+90+index),
                                              "ratio_distribution":_distribution(ratio),
                                              "slowdown_over_five_percent_count":int(np.sum(ratio>1.05))}
    summary["optimizer_status"]={}
    for name in ("patch","full"):
        runs=[run for record in prepared for run in record["teacher_runs"][name]]
        selected=[record["teacher_runs"][name][record["teacher_winner_indices"][name]] for record in prepared]
        summary["optimizer_status"][name]={"run_count":len(runs),"converged_count":sum(run["success"] for run in runs),
             "at_budget_cap_count":sum(run["evaluation_count"]>=run["budget"] for run in runs),
             "selected_nonconverged_count":sum(not run["success"] for run in selected),
             "evaluation_counts":_distribution([run["evaluation_count"] for run in runs])}
    summary["costs"]={"patch_standalone_setup_seconds":_distribution([r["patch_costs"]["standalone_build_seconds"]+r["patch_costs"]["precompute_seconds"]+r["thermal_costs"]["construction_seconds"] for r in prepared]),
                      "full_standalone_setup_seconds":_distribution([r["full_costs"]["standalone_build_seconds"]+r["full_costs"]["precompute_seconds"] for r in prepared]),
                      "patch_eight_start_optimization_seconds":_distribution([r["optimizer_seconds"]["patch"] for r in prepared]),
                      "full_eight_start_optimization_seconds":_distribution([r["optimizer_seconds"]["full"] for r in prepared]),
                      "shared_angle_optimization_seconds":_distribution([r["shared_angle"]["wall_seconds"] for r in prepared]),
                      "physical_case_seconds":_distribution([r["wall_seconds"] for r in physical])}
    summary["patch_geometry"]={name:{"maximum_patch_sites":max(r[f"{name}_costs"]["max_patch_size"] for r in prepared),
                                      "full_chain_observable_fraction":prepared[0][f"{name}_costs"]["full_chain_observable_fraction"]}
                                for name in ("patch","thermal")}
    return summary


def _parallel(function,payloads,workers):
    if workers==1:
        yield from map(function,payloads)
    else:
        with ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as executor:
            yield from executor.map(function,payloads,chunksize=1)


def run(config_path, workers=2, resume=False):
    config_path=Path(config_path);config=json.loads(config_path.read_text())
    if workers<1:raise ValueError("workers must be positive")
    source_config,sources,provenance=_load_sources(config)
    output=ROOT/config["output_directory"];config_hash=canonical_hash(config)
    protocol_hash=canonical_hash({"config":config,"sources":sources,"provenance":provenance})
    started=time.perf_counter()
    if output.exists() and any(output.iterdir()):
        if not resume:raise FileExistsError("Refusing existing transfer output without --resume")
        manifest=json.loads((output/"manifest.json").read_text())
        if manifest["protocol_sha256"]!=protocol_hash:raise ValueError("Resume config/source/input fingerprints changed")
        if manifest["status"]=="completed":
            _verify_manifest(output,"completed");return json.loads((output/"summary.json").read_text())
        for name,digest in manifest["initial_artifacts_sha256"].items():
            if sha(output/name)!=digest:raise ValueError("Frozen initial transfer artifact changed")
        design=json.loads((output/"design.json").read_text())
        with np.load(output/"learned_predictions.npz",allow_pickle=False) as payload:
            features=payload["features"].copy();learned=payload["theta"].copy()
    else:
        from ..patch_nn.model import load_model
        import torch
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
        model,metadata=load_model(ROOT/config["checkpoint"])
        if metadata["input_bounds"]!=config["input_bounds"]:raise ValueError("Frozen model input bounds differ")
        with np.load(ROOT/config["source_dataset_directory"]/"train.npz",allow_pickle=False) as data:
            rbf=ReflectedRBF(data["features"],data["teacher_angles"],provenance["rbf_choice"],source_config)
        prior,prior_hashes=_prior_designs(output);design=make_design(config,prior)
        features=np.asarray([row["features"] for row in design])
        nn=predict_chain(model,features);rbf_angles,window_diagnostics=predict_window_rbf(rbf,features,True)
        learned=np.stack((nn,rbf_angles),axis=1)
        inference={"nn":_timing(lambda x:predict_chain(model,x),features),
                   "rbf_window":_timing(lambda x:predict_window_rbf(rbf,x),features)}
        output.mkdir(parents=True,exist_ok=True);(output/"prepared").mkdir();(output/"records").mkdir()
        write_json(output/"config.json",config);write_json(output/"design.json",design)
        _write_npz(output/"learned_predictions.npz",features=features,ids=np.asarray([row["id"] for row in design]),theta=learned,methods=np.asarray(METHODS[:2]))
        write_json(output/"learned_freeze.json",{"protocol_sha256":protocol_hash,"predictions_sha256":sha(output/"learned_predictions.npz"),
                   "all_learned_predictions_frozen_before_any_n8_physics":True,"input_provenance":provenance,
                   "window_transfer":window_diagnostics,"inference_costs":inference,"rbf_costs":rbf.diagnostics(),
                   "nn_parameter_count":sum(parameter.numel() for parameter in model.parameters())})
        manifest={"schema_version":1,"status":"preparing","protocol_sha256":protocol_hash,"config_sha256":config_hash,
                  "source_fingerprints":sources,"input_provenance":provenance,"prior_design_fingerprints":prior_hashes,
                  "prior_n8_parameters_checked":len(prior),"no_n8_training_or_tuning":True,
                  "initial_artifacts_sha256":{name:sha(output/name) for name in ("config.json","design.json","learned_predictions.npz","learned_freeze.json")}}
        write_json(output/"manifest.json",manifest)
    preparation_started=time.perf_counter()
    pending=[(row,learned[index],config,protocol_hash) for index,row in enumerate(design)
             if _read_case(output/"prepared",row["id"],protocol_hash) is None]
    for record,arrays in _parallel(_prepare_worker,pending,workers):
        _save_case(output/"prepared",record,arrays)
        print(f"Prepared {record['id']} in {record['wall_seconds']:.2f}s",flush=True)
    prepared=[_read_case(output/"prepared",row["id"],protocol_hash) for row in design]
    for index,(_,arrays) in enumerate(prepared):
        if not np.array_equal(arrays["theta"][:2],learned[index]):raise ValueError("Learned controls changed during baseline preparation")
    prediction_path=output/"predictions.npz"
    if not (output/"prediction_freeze.json").exists():
        _write_npz(prediction_path,features=features,ids=np.asarray([row["id"] for row in design]),methods=np.asarray(METHODS),
                   **{key:np.asarray([arrays[key] for _,arrays in prepared]) for key in prepared[0][1]})
        write_json(output/"prediction_freeze.json",{"protocol_sha256":protocol_hash,"predictions_sha256":sha(prediction_path),
                   "learned_freeze_sha256":sha(output/"learned_freeze.json"),"all_baseline_controls_frozen_before_any_hitting_times":True,
                   "prepared_hashes_sha256":{row["id"]:sha(output/"prepared"/f"{row['id']}.hashes.json") for row in design}})
    frozen=json.loads((output/"prediction_freeze.json").read_text())
    if frozen["protocol_sha256"]!=protocol_hash or frozen["predictions_sha256"]!=sha(prediction_path):raise ValueError("Global prediction freeze changed")
    for row in design:
        if frozen["prepared_hashes_sha256"][row["id"]]!=sha(output/"prepared"/f"{row['id']}.hashes.json"):raise ValueError("Prepared case changed after freeze")
    prediction_hash=sha(output/"prediction_freeze.json")
    if {name:sha(ROOT/name) for name in sources}!=sources:raise RuntimeError("Source changed before physical evaluation")
    manifest.update(status="evaluating",prediction_freeze_sha256=prediction_hash,
                    preparation_stage_seconds=manifest.get("preparation_stage_seconds",0.)+time.perf_counter()-preparation_started)
    write_json(output/"manifest.json",manifest)
    physical_started=time.perf_counter();pending=[]
    for row,(_,arrays) in zip(design,prepared):
        existing=_read_case(output/"records",row["id"],protocol_hash)
        if existing is None:pending.append((row,arrays,config,protocol_hash,prediction_hash))
        elif existing[0]["prediction_freeze_sha256"]!=prediction_hash:raise ValueError("Resumed physical result belongs to different controls")
    for record,arrays in _parallel(_evaluate_worker,pending,workers):
        _save_case(output/"records",record,arrays)
        print(f"Validated {record['id']} in {record['wall_seconds']:.2f}s",flush=True)
    physical=[_read_case(output/"records",row["id"],protocol_hash) for row in design]
    times=np.asarray([arrays["times"] for _,arrays in physical])
    _write_npz(output/"times.npz",ids=np.asarray([row["id"] for row in design]),methods=np.asarray(METHODS),times=times)
    summary=aggregate(times,[row for row,_ in prepared],[row for row,_ in physical],config)
    learned_metadata=json.loads((output/"learned_freeze.json").read_text())
    summary.update(inference_costs=learned_metadata["inference_costs"],window_transfer=learned_metadata["window_transfer"],
                   nn_parameter_count=learned_metadata["nn_parameter_count"],rbf_costs=learned_metadata["rbf_costs"],
                   stage_wall_seconds={"preparation":manifest["preparation_stage_seconds"],"physical_validation_this_session":time.perf_counter()-physical_started,
                                       "total_current_session":time.perf_counter()-started},worker_count=workers)
    write_json(output/"summary.json",summary)
    _,end_sources,end_provenance=_load_sources(config)
    if end_sources!=sources or end_provenance!=provenance or canonical_hash(json.loads(config_path.read_text()))!=config_hash:
        raise RuntimeError("Frozen source/config/checkpoint/selection changed during transfer")
    if sha(output/"prediction_freeze.json")!=prediction_hash:raise RuntimeError("Frozen prediction metadata changed")
    manifest.update(status="completed",case_count=len(design),physical_check_count=int(times.size),
                    artifacts_sha256={str(path.relative_to(output)):sha(path) for path in sorted(output.rglob("*"))
                                      if path.is_file() and path.name!="manifest.json"})
    write_json(output/"manifest.json",manifest)
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--config",default=str(ROOT/"configs/transfer_n8_v1.json"))
    parser.add_argument("--workers",type=int,default=2);parser.add_argument("--resume",action="store_true")
    args=parser.parse_args();run(args.config,args.workers,args.resume)
