"""Replay frozen mixed-size provenance, predictions, statistics, and physics.

    python3 -m warmstart.mixed_nn.audit_results --physical

Without --physical, verify saved artifacts and predictions only. With it, also
run the predeclared independent complex-basis checks on the worst n8 NN/patch
and NN/field cases. Outputs go to a separate audit directory. No production
artifacts, controls, model choices, or optimizer labels are changed.
"""
from __future__ import annotations

import os
for _thread_variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_thread_variable] = "1"

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from .data import CaseStore, audit_dataset, load_split
from .model import load_model, predict_angles
from .evaluate import SameSizeRBF, legacy_predict
from ..patch_nn.model import load_model as load_legacy
from ..patch_nn.audit_physics import replay_case


ROOT = Path(__file__).resolve().parents[2]
METHODS = ("nn", "legacy_nn", "rbf", "patch_teacher", "shared_angle", "field_aligned", "meanfield", "zero", "plus")


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def same(actual, expected):
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and set(actual) == set(expected), "Dictionary fields disagree")
        for key in expected:
            same(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        require(isinstance(actual, (list, tuple, np.ndarray)) and len(actual) == len(expected), "Sequence lengths disagree")
        for one, two in zip(actual, expected):
            same(one, two)
    elif isinstance(expected, (str, bool)) or expected is None:
        require(actual == expected, "Saved categorical value differs")
    else:
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)


def arrays(path):
    with np.load(path, allow_pickle=False) as payload:
        return {name: payload[name].copy() for name in payload.files}


def distribution(values):
    values = np.asarray(values, float)
    return {"mean": float(values.mean()), "median": float(np.median(values)), "p90": float(np.quantile(values, .9)),
            "max": float(values.max()), "min": float(values.min())}


def paired(first, second, tolerance, seed):
    ratios = np.asarray(first) / np.asarray(second)
    logarithms = np.log(ratios)
    indices = np.random.default_rng(seed).integers(0, len(ratios), size=(5000, len(ratios)))
    bounds = np.exp(np.quantile(logarithms[indices].mean(axis=1), [.025, .975]))
    return {"first_wins": int(np.sum(ratios < 1-tolerance)), "second_wins": int(np.sum(ratios > 1+tolerance)),
            "ties": int(np.sum(np.abs(ratios-1) <= tolerance)), "mean_ratio_first_over_second": float(ratios.mean()),
            "geometric_ratio_first_over_second": float(np.exp(logarithms.mean())),
            "paired_bootstrap_95_interval": bounds.tolist(), "bootstrap_draws": 5000, "bootstrap_seed": seed,
            "inference": "exploratory_paired_Hamiltonian_bootstrap"}


def verify_retry_tolerances(attempts, declared):
    """Tolerance policy is exact metadata, not an approximately equal result."""
    require(len(attempts) <= len(declared), "Undeclared numerical retry")
    for attempt, pair in zip(attempts, declared):
        require([attempt["rtol"], attempt["atol"]] == list(pair), "Numerical retry tolerances changed")


def validate_physical_report(report, inputs, selected_ids, expected_times, methods, config):
    """Validate every returned replay row before any passed report is written."""
    require(report.get("status") in ("pending_validation", "passed"), "Invalid physical replay status")
    require(report.get("inputs") == inputs and report.get("selected_ids") == selected_ids,
            "Independent physical replay provenance or case selection differs")
    require(report.get("methods") == methods and report.get("states_replayed") == len(selected_ids)*len(methods),
            "Independent replay state count or method scope differs")
    require(report.get("controls_changed") is False and report.get("used_for_model_selection") is False
            and report.get("selection_rule") == config["evaluation"]["physical_audit"], "Replay changed controls or selection policy")
    rows = report.get("replays")
    require(isinstance(rows, list) and len(rows) == len(selected_ids)
            and [row.get("id") for row in rows] == selected_ids, "Missing or reordered independent replay cases")
    expected_times = np.asarray(expected_times, float)
    require(expected_times.shape == (len(selected_ids), len(methods)) and np.isfinite(expected_times).all()
            and np.all(expected_times > 0), "Invalid expected replay times")
    for index, row in enumerate(rows):
        require(0 <= row["target_max_abs_error"] < 1e-10 and 0 <= row["stationary_residual"] < 1e-10,
                "Independent generator/target verification differs")
        states = row.get("states")
        require(isinstance(states, list) and len(states) == len(methods)
                and [state.get("method") for state in states] == methods, "Missing or reordered physical states")
        for column, state in enumerate(states):
            same(state["hitting_time"], expected_times[index, column])
            numeric = [state[key] for key in ("hitting_time", "endpoint_feature_max_abs_error", "threshold_residual",
                       "maximum_hermiticity_error", "maximum_trace_error", "minimum_density_eigenvalue",
                       "nearby_before_time", "nearby_after_time", "nearby_before_distance", "nearby_after_distance")]
            require(np.isfinite(numeric).all(), "Nonfinite independent replay diagnostic")
            require(0 <= state["endpoint_feature_max_abs_error"] < 1e-7 and 0 <= state["threshold_residual"] < 1e-7
                    and 0 <= state["maximum_hermiticity_error"] < 1e-8 and 0 <= state["maximum_trace_error"] < 1e-8
                    and state["minimum_density_eigenvalue"] > -1e-8
                    and state["nearby_before_time"] < state["hitting_time"] < state["nearby_after_time"]
                    and state["nearby_before_distance"] > config["epsilon"] > state["nearby_after_distance"],
                    "Independent physical replay acceptance check failed")


def verify_cached_features(dataset, test_rows, result_directory, config):
    """Independent local ket/einsum replay, without the training objective."""
    store = CaseStore(dataset, cache_bytes=config["training"]["cache_bytes"], allow_test=True)
    started, maximum_error, states = time.perf_counter(), 0., 0
    try:
        for row in test_rows:
            case = store.get_case(row["id"])
            saved = arrays(result_directory/"records"/f"{row['id']}.npz")
            np.testing.assert_array_equal(saved["patch_target"], case["target"])
            features = np.empty_like(saved["patch_features"])
            for geometry, operators in zip(case["geometry"], case["operators"]):
                start, end = geometry["interval"]
                require(end-start+1 <= 8, "Cached dynamics interval exceeds the declared fixed buffer")
                for index, angles in enumerate(saved["theta"]):
                    ket = np.ones(1)
                    for angle in angles[start:end+1]:
                        ket = np.kron(ket, [np.cos(angle/2), np.sin(angle/2)])
                    features[index, geometry["indices"]] = np.einsum("i,mij,j->m", ket, operators, ket, optimize=True)
            require(np.isfinite(features).all(), "Nonfinite independently replayed cached features")
            np.testing.assert_allclose(features, saved["patch_features"], rtol=1e-11, atol=1e-12)
            maximum_error = max(maximum_error, float(np.max(np.abs(features-saved["patch_features"]))))
            states += len(features)
        return {"states_replayed": states, "maximum_feature_error": maximum_error,
                "unchanged_thermal_targets": True, "maximum_local_sites": 8, "new_simulator_calls": 0,
                "implementation": "independent np.kron product kets and direct np.einsum contractions",
                "wall_seconds": time.perf_counter()-started, "cache": store.diagnostics()}
    finally:
        store.close()


def verify_manifest(folder, status, filename="manifest.json"):
    folder = Path(folder)
    manifest = read(folder / filename)
    require(manifest["status"] == status, f"Incomplete input manifest: {folder/filename}")
    hashes = manifest["artifacts_sha256"]
    require(bool(hashes), "Missing artifact hashes")
    for name, digest in hashes.items():
        path = (folder / name).resolve()
        require(path.is_relative_to(folder.resolve()) and sha(path) == digest, f"Frozen artifact differs: {path}")
    sources = manifest.get("source_fingerprints", manifest.get("provenance", {}).get("source_fingerprints", {}))
    for name, digest in sources.items():
        require(sha(ROOT/name) == digest, f"Frozen source differs: {name}")
    return manifest


def verify_training_selection(run, config, selection):
    candidates = []
    expected_epochs = [0, config["training"]["warmup_epochs"]]
    expected_epochs += [config["training"]["warmup_epochs"]+epoch
                        for epoch in range(config["training"]["validation_every"], config["training"]["physics_epochs"]+1,
                                           config["training"]["validation_every"])]
    for seed in config["training"]["seeds"]:
        folder = run / f"seed_{seed}"
        checks, summary = read(folder/"validation_checks.json"), read(folder/"summary.json")
        require([row["global_epoch"] for row in checks] == expected_epochs, "Validation schedule changed")
        scores = []
        for check in checks:
            by_size = check["validation"]["by_size"]
            require(set(by_size) == set(map(str, config["sizes"])), "Validation size allocation changed")
            score = float(np.mean([by_size[str(n)]["normalized_reward_mean"] for n in config["sizes"]]))
            same(check["validation"]["equal_size_mean_normalized_reward"], score)
            scores.append(score)
        best = int(np.argmin(scores))
        require(summary["best_global_epoch"] == checks[best]["global_epoch"], "Seed checkpoint selection differs")
        same(summary["best_validation_score"], scores[best])
        for n in config["sizes"]:
            saved = arrays(folder/f"validation_predictions_n{n:02d}.npz")
            require(len(saved["ids"]) == config["splits"][str(n)]["validation"], "Wrong validation count")
            same(np.mean(saved["predicted_reward"]/np.maximum(saved["field_reward"], config["field_reward_floor"])),
                 checks[best]["validation"]["by_size"][str(n)]["normalized_reward_mean"])
        candidates.append((scores[best], seed, checks[best]))
    winner = min(candidates, key=lambda entry: entry[0])
    require((selection["seed"], selection["global_epoch"]) == (winner[1], winner[2]["global_epoch"]),
            "Global checkpoint selection or exact tie rule changed")
    same(selection["validation_summary"], winner[2]["validation"])
    require(selection["selection_metric"] == "equal_size_mean_normalized_reward" and not selection["test_evaluated"],
            "Selection metric/test boundary changed")
    best_hash = sha(run/f"seed_{winner[1]}"/"best.pt")
    require(sha(Path(selection["checkpoint_path"])) == sha(run/"selected.pt") == best_hash == selection["checkpoint_sha256"],
            "Selected checkpoint is not byte-identical to the chosen seed's best checkpoint")
    return {"selected_seed": winner[1], "selected_global_epoch": winner[2]["global_epoch"],
            "selected_equal_size_reward": winner[0], "checkpoints_compared": len(expected_epochs)*len(candidates),
            "selected_checkpoint_matches_seed_best_sha256": best_hash}


def audit(config_path, output_dir=None, physical=False):
    started = time.perf_counter()
    torch.set_num_threads(1)
    config_path = Path(config_path).resolve()
    config = read(config_path)
    dataset, run, result = [ROOT/config[key] for key in ("dataset_directory", "run_directory", "test_directory")]
    output = Path(output_dir).resolve() if output_dir else result.with_name(result.name + "_audit")
    require(not output.is_relative_to(result.resolve()) and not output.is_relative_to(dataset.resolve())
            and not output.is_relative_to(run.resolve()), "Audit output must be separate from frozen artifacts")
    require(config["J"] == 1. and config["beta"] == .75 and config["rate_normalization"] == "per_site_xyz_over_sqrt3",
            "Independent replay physics conventions differ")
    final_manifest = verify_manifest(result, "completed")
    training_manifest = verify_manifest(run, "completed")
    data_audit = audit_dataset(dataset, verify_cache_hashes=True, include_test=True)
    base, test_data = read(dataset/"manifest.json"), read(dataset/"test_manifest.json")
    provenance = final_manifest["provenance"]
    require(provenance["config_sha256"] == canonical(config) == base["config_sha256"], "Config hashes disagree")
    require(provenance["config_file_sha256"] == sha(config_path), "Config file changed")
    require(provenance["training_manifest_sha256"] == sha(run/"manifest.json")
            and provenance["dataset_manifest_sha256"] == sha(dataset/"manifest.json"), "Input manifest link changed")
    require(training_manifest["provenance"]["dataset_manifest_sha256"] == sha(dataset/"manifest.json"),
            "Training-data provenance changed")
    training_summary, selection = read(run/"summary.json"), read(run/"selection.json")
    require(not training_summary["test_loaded"] and not training_summary["test_evaluated"], "Training accessed final tests")
    require(selection["status"] == "checkpoint_selected" and selection["training_manifest_sha256"] == sha(dataset/"manifest.json")
            and selection["config_sha256"] == canonical(config), "Selected checkpoint provenance changed")
    checkpoint = Path(selection["checkpoint_path"])
    require(sha(checkpoint) == selection["checkpoint_sha256"], "Selected model changed")
    selection_check = verify_training_selection(run, config, selection)
    frozen, freeze, summary = [read(result/name) for name in ("selection.json", "prediction_freeze.json", "summary.json")]
    require(frozen["status"] == "choices_frozen" and frozen["choices_frozen_before_test"], "Test choices were not frozen")
    require(frozen["checkpoint_sha256"] == sha(checkpoint) and frozen["training_selection_sha256"] == sha(run/"selection.json")
            and frozen["training_manifest_sha256"] == sha(dataset/"manifest.json"), "Final-choice provenance mismatch")
    same(frozen["rbf_choice"], config["interpolation"])
    require(frozen["rbf_choice_sha256"] == canonical(config["interpolation"]), "RBF policy hash differs")
    require(test_data["frozen_selection_sha256"] == sha(result/"selection.json"), "Test generation predates different choices")
    require(freeze["status"] == "all_controls_frozen_before_comparison" and freeze["selection_sha256"] == sha(result/"selection.json")
            and freeze["test_manifest_sha256"] == sha(dataset/"test_manifest.json"), "Prediction freeze chain differs")
    require(final_manifest["prediction_freeze_sha256"] == sha(result/"prediction_freeze.json"), "Final prediction link differs")
    for name, digest in freeze["artifacts_sha256"].items():
        require(sha(result/name) == digest, "Predictions changed after their freeze")
    require(tuple(summary["methods"]) == METHODS == tuple(frozen["methods"]) == tuple(freeze["methods"]), "Method order changed")
    require(summary["status"] == "completed" and not summary["global_convergence_certified_at_large_n"], "Completion/scope differs")

    train, test = load_split(dataset, "train"), load_split(dataset, "test")
    require(not {row["id"] for row in train} & {row["id"] for row in test}, "Train/test overlap")
    model, metadata = load_model(checkpoint)
    require(metadata["training_sizes"] == config["sizes"], "Checkpoint training sizes changed")
    same(metadata["validation_summary"], selection["validation_summary"])
    legacy_path = ROOT/config["legacy_checkpoint"]
    require(sha(legacy_path) == config["legacy_checkpoint_sha256"] == provenance["legacy_checkpoint_sha256"], "Legacy model changed")
    legacy, _ = load_legacy(legacy_path)
    inference = read(result/"inference.json")
    records, per_size, saved_predictions = [], {}, {}
    replay_errors = {"nn": 0., "legacy_nn": 0., "rbf": 0.}
    numerical = {"trace_error": 0., "hermiticity_error": 0., "crossing_residual": 0., "endpoint_error": 0.}
    retry_count = physical_count = 0
    for n in config["sizes"]:
        rows = [row for row in test if row["n"] == n]
        training_rows = [row for row in train if row["n"] == n]
        prediction = arrays(result/f"predictions_n{n:02d}.npz")
        require(prediction["ids"].tolist() == [row["id"] for row in rows] and prediction["methods"].tolist() == list(METHODS),
                "Per-size prediction ID/method order differs")
        features = np.asarray([row["features"] for row in rows], float)
        same(prediction["features"], features)
        rbf = SameSizeRBF([row["features"] for row in training_rows], [row["teacher_angles"] for row in training_rows], config)
        require(inference["rbf"][str(n)]["training_count"] == len(training_rows), "RBF used an undeclared training allocation")
        for column, expected in enumerate((predict_angles(model, features), legacy_predict(legacy, features), rbf.predict(features))):
            difference = np.arctan2(np.sin(prediction["theta"][:, column]-expected), np.cos(prediction["theta"][:, column]-expected))
            error = float(np.max(np.abs(difference)))
            require(error < 1e-11, "Learned prediction replay differs")
            replay_errors[METHODS[column]] = max(replay_errors[METHODS[column]], error)
        group_records = []
        for index, row in enumerate(rows):
            identifier = row["id"]
            entry = read(dataset/"cache"/identifier/"record.json")
            baseline = np.asarray([row["teacher_angles"], row["shared_angles"], *entry["starts"]["theta"][:4]])
            same(prediction["theta"][index, 3:], baseline)
            same(baseline[2], np.arctan2(features[index, 0], features[index, 1:]))
            same(baseline[4], np.zeros(n)); same(baseline[5], np.full(n, np.pi/2))
            require(entry["winner_run_index"] == int(np.argmin([run_["best_cost"] for run_ in entry["teacher_runs"]]))
                    and not entry["global_optimum_certified"], "Teacher selection/global-optimality convention changed")
            record, values = read(result/"records"/f"{identifier}.json"), arrays(result/"records"/f"{identifier}.npz")
            sidecar = read(result/"records"/f"{identifier}.manifest.json")
            require(sidecar["status"] == "completed" and sidecar["prediction_freeze_sha256"] == sha(result/"prediction_freeze.json"),
                    "Per-case completion/freeze changed")
            for name, digest in sidecar["artifacts_sha256"].items():
                require(sha(result/"records"/name) == digest, "Per-case hash differs")
            same(values["theta"], prediction["theta"][index])
            rewards = np.mean((values["patch_features"]-values["patch_target"])**2, axis=1)
            same(values["rewards"], rewards)
            same([record["rewards"][name] for name in METHODS], rewards)
            same(rewards[[3, 4, 5]], [row["teacher_reward"], row["shared_reward"], row["field_reward"]])
            require(record["id"] == identifier and record["n"] == n and not record["global_convergence_certified"], "Case scope differs")
            if n in (6, 8):
                require(record["actual_time_evaluated"] and len(record["physical_checks"]) == len(METHODS), "Missing small-system times")
                same(values["times"], [record["times"][name] for name in METHODS])
                require(np.isfinite(values["times"]).all() and np.all(values["times"] > 0), "Invalid hitting times")
                for column, check in enumerate(record["physical_checks"]):
                    require(check["all_checks_valid"] and check["method"] == METHODS[column], "Physical check failed")
                    same(check["hitting_time"], values["times"][column])
                    for key in ("trace_error", "hermiticity_error", "crossing_residual"):
                        require(check[key] <= config["ode"]["verification_atol"], "Saved physical error exceeds tolerance")
                        numerical[key] = max(numerical[key], check[key])
                    require(check["minimum_eigenvalue"] >= -config["ode"]["verification_atol"], "Density positivity check failed")
                    error = float(np.max(np.abs(values["direct_endpoint_features"][column]-values["full_features"][column])))
                    same(check["endpoint_feature_max_abs_error"], error)
                    require(error <= config["ode"]["endpoint_agreement_atol"], "Full Krylov/direct endpoint mismatch")
                    numerical["endpoint_error"] = max(numerical["endpoint_error"], error)
                    attempts = check["retry_attempts"]
                    require(len(attempts) == check["retry_count"]+1 <= len(config["ode_retry_tolerances"])
                            and attempts[-1]["valid"] and all(not item["valid"] for item in attempts[:-1]), "Invalid retry ledger")
                    verify_retry_tolerances(attempts, config["ode_retry_tolerances"])
                    retry_count += check["retry_count"]; physical_count += 1
            else:
                require(not record["actual_time_evaluated"] and "times" not in record and "times" not in values,
                        "Large-size result improperly contains global hitting times")
            group_records.append(record); records.append(record)
        per_size[n], saved_predictions[n] = group_records, prediction

    cache_replay = verify_cached_features(dataset, test, result, config)
    equal_size = {method: [] for method in METHODS}
    for n, rows in per_size.items():
        require(len(rows) == config["splits"][str(n)]["test"], "Test count differs")
        reward = np.asarray([[row["rewards"][method] for method in METHODS] for row in rows])
        normalized = reward / np.maximum(reward[:, [5]], config["field_reward_floor"])
        teacher_ratio = reward / np.maximum(reward[:, [3]], config["field_reward_floor"])
        saved = summary["reward_by_size"][str(n)]
        require(saved["count"] == len(rows), "Summary count differs")
        for column, method in enumerate(METHODS):
            same(saved["methods"][method], {"raw_reward": distribution(reward[:, column]),
                 "reward_over_field": distribution(normalized[:, column]), "reward_over_patch_teacher": distribution(teacher_ratio[:, column])})
            equal_size[method].append(float(normalized[:, column].mean()))
            if column:
                margin = config["field_reward_floor"]+config["comparison_relative_tie"]*np.maximum(reward[:, 0], reward[:, column])
                difference = reward[:, 0]-reward[:, column]
                same(saved["paired_nn_reward"][method], {"nn_wins": int(np.sum(difference < -margin)),
                     "other_wins": int(np.sum(difference > margin)), "ties": int(np.sum(np.abs(difference) <= margin)),
                     "mean_normalized_reward_difference_nn_minus_other": float(np.mean(normalized[:, 0]-normalized[:, column]))})
        if n in (6, 8):
            times = np.asarray([[row["times"][method] for method in METHODS] for row in rows])
            time_summary = summary["actual_time_by_size"][str(n)]
            for column, method in enumerate(METHODS):
                same(time_summary["methods"][method], {"time": distribution(times[:, column]),
                     "time_over_patch_teacher": distribution(times[:, column]/times[:, 3])})
                if column:
                    same(time_summary["paired_nn_time"][method], paired(times[:, 0], times[:, column],
                         config["comparison_relative_tie"], config["seed"]+n*100+column))
    same(summary["equal_size_mean_reward_over_field"], {method: float(np.mean(values)) for method, values in equal_size.items()})
    expected_count = sum(config["splits"][str(n)]["test"] for n in (6, 8))*len(METHODS)
    require(physical_count == expected_count == summary["actual_trajectory_count"] == final_manifest["actual_trajectory_count"],
            "Actual trajectory count differs")
    require(set(summary["actual_time_by_size"]) == {"6", "8"}, "Time summaries include another size")
    horizon = config["evaluation"]["horizon_diagnostic"]
    horizon_ids = [row["id"] for row in test if row["n"] == horizon["n"]][:horizon["first_test_cases"]]
    require(horizon["n"] == 20 and horizon["tau"] == 6 and horizon["first_test_cases"] == 4
            and freeze["horizon_ids"] == horizon_ids, "Horizon diagnostic selection or scope differs")
    require([row["id"] for row in summary["horizon_diagnostic"]] == horizon_ids, "Horizon summary IDs differ")
    for identifier, summarized in zip(horizon_ids, summary["horizon_diagnostic"]):
        item, values = read(result/"horizon"/f"{identifier}.json"), arrays(result/"horizon"/f"{identifier}.npz")
        same(item, summarized)
        require(item["tau"] == 6 and not item["used_for_selection"] and not item["spatial_error_audit"], "Horizon claim differs")
        index = saved_predictions[20]["ids"].tolist().index(identifier)
        same(values["theta"], saved_predictions[20]["theta"][index])
        same(values["rewards"], np.mean((values["features"]-values["target"])**2, axis=1))
        same([item["rewards"][method] for method in METHODS], values["rewards"])
        same(values["target"], arrays(result/"records"/f"{identifier}.npz")["patch_target"])

    helper = ROOT/"warmstart/patch_nn/audit_physics.py"
    inputs = {"production_manifest_sha256": sha(result/"manifest.json"), "training_manifest_sha256": sha(run/"manifest.json"),
              "dataset_manifest_sha256": sha(dataset/"manifest.json"), "test_manifest_sha256": sha(dataset/"test_manifest.json"),
              "audit_source_sha256": sha(Path(__file__)), "physical_helper_sha256": sha(helper)}
    output.mkdir(parents=True, exist_ok=True)
    report = {"status": "passed", "scope": "Provenance, saved numerical checks, frozen prediction and metric replay only",
              "inputs": inputs, "data_audit": data_audit, "checkpoint_selection": selection_check,
              "cases": len(records), "physical_records_checked": physical_count, "numerical_retry_count": retry_count,
              "maximum_saved_numerical_errors": numerical, "learned_prediction_maximum_circular_errors": replay_errors,
              "all_nine_predictions_reproduced": True, "all_reward_and_time_summaries_reconstructed": True,
              "independent_cached_feature_replay": cache_replay,
              "horizon_cases_checked": horizon_ids, "large_n_global_time_claim": False,
              "production_files_changed": False, "wall_seconds": time.perf_counter()-started}
    provenance_path = output/"provenance_audit.json"
    if provenance_path.exists():
        require(read(provenance_path)["inputs"] == inputs, "Existing audit belongs to different frozen inputs/source")
    else:
        provenance_path.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    physical_path = output/"physical_replay.json"
    methods = ["nn", "patch_teacher", "field_aligned"]
    columns = [METHODS.index(name) for name in methods]
    n8_records, n8_predictions = per_size[8], saved_predictions[8]
    times = np.asarray([[row["times"][method] for method in METHODS] for row in n8_records])
    selected = sorted({int(np.argmax(times[:, 0]/times[:, 3])), int(np.argmax(times[:, 0]/times[:, 5]))})
    selected_ids = [n8_records[index]["id"] for index in selected]
    expected_times = times[np.ix_(selected, columns)]
    physical_complete, pending_replay = False, None
    if physical_path.exists():
        old_combined = read(output/"audit.json") if (output/"audit.json").exists() else {}
        require(old_combined.get("inputs") == inputs and old_combined.get("physical_replay_complete") is True
                and old_combined.get("physical_replay_sha256") == sha(physical_path),
                "Existing physical replay lacks its prior completed audit hash binding")
        replay = read(physical_path)
        require(replay.get("status") == "passed", "Existing physical replay is incomplete")
        validate_physical_report(replay, inputs, selected_ids, expected_times, methods, config)
        physical_complete = True
    elif physical:
        replays = []
        for index in selected:
            identifier = n8_records[index]["id"]
            values = arrays(result/"records"/f"{identifier}.npz")
            replays.append(replay_case(identifier, n8_predictions["features"][index], values["theta"][columns],
                values["times"][columns], values["full_features"][columns], values["full_target"], methods, config))
        replay = {"status": "pending_validation", "inputs": inputs, "selected_ids": selected_ids, "methods": methods,
                  "selection_rule": config["evaluation"]["physical_audit"], "replays": replays,
                  "states_replayed": sum(len(row["states"]) for row in replays),
                  "controls_changed": False, "used_for_model_selection": False}
        validate_physical_report(replay, inputs, selected_ids, expected_times, methods, config)
        pending_replay = replay
        physical_complete = True
    require(sha(result/"manifest.json") == inputs["production_manifest_sha256"]
            and sha(run/"manifest.json") == inputs["training_manifest_sha256"]
            and sha(dataset/"manifest.json") == inputs["dataset_manifest_sha256"]
            and sha(dataset/"test_manifest.json") == inputs["test_manifest_sha256"], "Frozen inputs changed during audit")
    if pending_replay is not None:
        pending_replay["status"] = "passed"
        physical_path.write_text(json.dumps(pending_replay, indent=2, allow_nan=False)+"\n")
    combined = {"status": "passed" if physical_complete else "provenance_passed_physical_pending", "inputs": inputs,
                "provenance_audit_sha256": sha(provenance_path), "physical_replay_complete": physical_complete,
                "physical_replay_sha256": sha(physical_path) if physical_complete else None,
                "all_required_checks_passed": physical_complete, "production_files_changed": False}
    (output/"audit.json").write_text(json.dumps(combined, indent=2, allow_nan=False)+"\n")
    return combined


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT/"configs/mixed_nn_v1.json"))
    parser.add_argument("--output")
    parser.add_argument("--physical", action="store_true", help="Also run the predeclared independent n8 trajectories")
    arguments = parser.parse_args()
    print(json.dumps(audit(arguments.config, arguments.output, arguments.physical), indent=2))
