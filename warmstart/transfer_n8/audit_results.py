"""Independent zero-shot transfer provenance, metrics and GKLS replay audit.

Only run after the frozen production manifest is completed. No fitting,
reselection, physical labels, or production artifacts are changed by this file.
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
from scipy.stats import qmc

from ..patch_nn.model import load_model
from ..patch_nn.evaluate import ReflectedRBF
from ..patch_nn.audit_physics import replay_case


ROOT = Path(__file__).resolve().parents[2]
METHODS = ["nn", "rbf_window", "patch_teacher", "full_reward_optimizer", "shared_angle",
           "field_aligned", "meanfield", "zero", "plus"]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def same(actual, expected):
    if isinstance(expected, dict):
        for key, value in expected.items():
            same(actual[key], value)
    elif isinstance(expected, (str, bool)) or expected is None:
        require(actual == expected, f"Metadata differs: {actual!r} versus {expected!r}")
    else:
        np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-14)


def arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def dist(values):
    values = np.asarray(values, float)
    return {"mean": float(values.mean()), "median": float(np.median(values)),
            "p90": float(np.quantile(values, .9)), "max": float(values.max()), "min": float(values.min())}


def paired(first, second, tolerance, seed):
    ratio = first / second
    log = np.log(ratio)
    # Reconstruct the predeclared paired-Hamiltonian bootstrap independently.
    indices = np.random.default_rng(seed).integers(0, len(ratio), size=(5000, len(ratio)))
    ci = np.exp(np.quantile(log[indices].mean(axis=1), [.025, .975]))
    return {"first_wins": int(np.sum(ratio < 1 - tolerance)), "second_wins": int(np.sum(ratio > 1 + tolerance)),
            "ties": int(np.sum(np.abs(ratio - 1) <= tolerance)),
            "mean_ratio_first_over_second": float(ratio.mean()),
            "geometric_ratio_first_over_second": float(np.exp(log.mean())),
            "paired_bootstrap_95_interval": ci.tolist(), "bootstrap_draws": 5000, "bootstrap_seed": seed,
            "ratio_distribution": dist(ratio), "slowdown_over_five_percent_count": int(np.sum(ratio > 1.05))}


def reflected_key(features):
    row = tuple(features)
    return min(row, (row[0], *row[:0:-1]))


def verify_manifest(folder, expected_status):
    manifest = read(folder / "manifest.json")
    require(manifest["status"] == expected_status, f"Incomplete source: {folder}")
    for relative, expected in manifest["artifacts_sha256"].items():
        require(sha(folder / relative) == expected, f"Artifact changed: {folder / relative}")
    return manifest


def audit(folder):
    started = time.perf_counter()
    torch.set_num_threads(1)
    folder = Path(folder)
    output = folder / "independent_audit.json"
    require(not output.exists(), "Refusing to overwrite an existing audit")
    manifest = verify_manifest(folder, "completed")
    manifest_hash = sha(folder / "manifest.json")
    config, design, summary = [read(folder / name) for name in ("config.json", "design.json", "summary.json")]
    require(config["n"] == 8 and config["count"] == 32 and len(design) == 32, "Unexpected frozen transfer size")
    require(config["no_retraining"] and config["no_nn_refinement"] and manifest["no_n8_training_or_tuning"], "Unexpected tuning scope")
    require(canonical(config) == manifest["config_sha256"], "Configuration hash mismatch")
    require(canonical(read(ROOT / "configs/transfer_n8_v1.json")) == canonical(config), "Live and frozen configurations differ")
    for relative, expected in manifest["source_fingerprints"].items():
        require(sha(ROOT / relative) == expected, f"Frozen source changed: {relative}")
    provenance = manifest["input_provenance"]
    require(canonical({"config": config, "sources": manifest["source_fingerprints"], "provenance": provenance})
            == manifest["protocol_sha256"], "Protocol hash mismatch")
    previous_hashes = 0
    for setting, status, expected in (("source_run_directory", "completed", "source_run_manifest_sha256"),
                                      ("source_test_directory", "completed", "source_test_manifest_sha256"),
                                      ("source_dataset_directory", "train_validation_ready", "source_dataset_manifest_sha256")):
        previous = verify_manifest(ROOT / config[setting], status)
        previous_hashes += len(previous["artifacts_sha256"])
        require(sha(ROOT / config[setting] / "manifest.json") == provenance[expected], "Earlier manifest changed")
    require(sha(ROOT / config["checkpoint"]) == config["checkpoint_expected_sha256"] == provenance["checkpoint_sha256"],
            "Checkpoint differs from frozen six-qubit weights")
    source_config = read(ROOT / config["source_config"])
    require(sha(ROOT / config["source_config"]) == provenance["source_config_sha256"], "Source configuration changed")
    for key in ("beta", "J", "tau", "epsilon", "rate_normalization", "input_bounds", "dynamics_buffer", "thermal_buffer",
                "krylov", "optimizer", "ode", "ode_retry_tolerances", "comparison_relative_tie"):
        require(config[key] == source_config[key], f"Physical/numerical setting changed: {key}")
    source_selection_path = ROOT / config["source_test_directory"] / "selection.json"
    source_selection = read(source_selection_path)
    require(sha(source_selection_path) == provenance["source_selection_sha256"]
            and source_selection["rbf_choice"] == provenance["rbf_choice"], "RBF choice changed")

    prior = set()
    for relative, digest in manifest["prior_design_fingerprints"].items():
        require(sha(ROOT / relative) == digest, "Earlier design changed")
        payload = read(ROOT / relative)
        rows = payload if isinstance(payload, list) else payload.get("instances", payload.get("design", []))
        for row in rows:
            parameters = row.get("parameters", {})
            if len(parameters.get("hz_sites", [])) == 8:
                prior.add(reflected_key([parameters["hx"], *parameters["hz_sites"]]))
    identities = [reflected_key(row["features"]) for row in design]
    require(len(set(identities)) == 32 and not (set(identities) & prior), "Design overlap including reflection")
    require(len({row["id"] for row in design}) == 32, "Duplicate design IDs")
    features = np.asarray([row["features"] for row in design])
    independent_design = qmc.scale(qmc.LatinHypercube(9, seed=config["seed"]).random(32),
                                  [.2] + [.1] * 8, [1.] + [.3] * 8)
    independent_order = np.random.default_rng(config["seed"] + 1).permutation(32)
    np.testing.assert_array_equal(features, independent_design[independent_order])
    require(np.all((features[:, 0] >= .2) & (features[:, 0] <= 1.))
            and np.all((features[:, 1:] >= .1) & (features[:, 1:] <= .3)), "Parameters outside declared domain")
    for row in design:
        same(row["features"], [row["parameters"]["hx"], *row["parameters"]["hz_sites"]])
        require(row["parameters"]["beta"] == .75, "Temperature changed")

    learned, predictions, measured = [arrays(folder / name) for name in ("learned_predictions.npz", "predictions.npz", "times.npz")]
    ids = [row["id"] for row in design]
    for payload in (learned, predictions, measured):
        require(payload["ids"].tolist() == ids, "Inconsistent Hamiltonian ordering")
    require(learned["methods"].tolist() == METHODS[:2] and predictions["methods"].tolist() == METHODS
            and measured["methods"].tolist() == METHODS, "Method ordering mismatch")
    np.testing.assert_array_equal(learned["features"], features)
    np.testing.assert_array_equal(predictions["features"], features)
    np.testing.assert_array_equal(predictions["theta"][:, :2], learned["theta"])
    require(predictions["theta"].shape == (32, 9, 8) and measured["times"].shape == (32, 9), "Unexpected prediction shape")
    require(np.isfinite(measured["times"]).all() and np.all(measured["times"] > 0), "Invalid actual times")
    learned_freeze, freeze = read(folder / "learned_freeze.json"), read(folder / "prediction_freeze.json")
    require(learned_freeze["protocol_sha256"] == freeze["protocol_sha256"] == manifest["protocol_sha256"], "Freeze protocol differs")
    require(learned_freeze["input_provenance"] == provenance, "Learned-prediction input provenance differs")
    require(learned_freeze["all_learned_predictions_frozen_before_any_n8_physics"]
            and freeze["all_baseline_controls_frozen_before_any_hitting_times"], "Missing freeze declarations")
    require(learned_freeze["predictions_sha256"] == sha(folder / "learned_predictions.npz")
            and freeze["learned_freeze_sha256"] == sha(folder / "learned_freeze.json")
            and freeze["predictions_sha256"] == sha(folder / "predictions.npz")
            and manifest["prediction_freeze_sha256"] == sha(folder / "prediction_freeze.json"), "Freeze hash chain differs")

    model, metadata = load_model(ROOT / config["checkpoint"])
    with torch.no_grad():
        nn = model.forward_chain(torch.tensor(features[:, 0].copy()), torch.tensor(features[:, 1:].copy())).numpy()
    np.testing.assert_array_equal(nn, learned["theta"][:, 0])
    train_path = ROOT / config["source_dataset_directory"] / "train.npz"
    require(sha(train_path) == provenance["source_train_npz_sha256"], "RBF training inputs changed")
    train = arrays(train_path)
    rbf = ReflectedRBF(train["features"], train["teacher_angles"], provenance["rbf_choice"], source_config)
    require(len(train["features"]) == 512 and len(rbf.nodes) == 1024, "Unexpected RBF training scope")
    phasors = np.zeros((32, 8), complex)
    coverage = np.zeros(8, int)
    for first in range(3):
        window = np.column_stack((features[:, 0], features[:, first + 1:first + 7]))
        phasors[:, first:first + 6] += np.exp(1j * rbf.predict(window))
        coverage[first:first + 6] += 1
    phasors /= coverage
    reconstructed = np.angle(phasors)
    ambiguous = np.abs(phasors) <= 1e-12
    reconstructed[ambiguous] = np.arctan2(features[:, :1], features[:, 1:])[ambiguous]
    np.testing.assert_allclose(reconstructed, learned["theta"][:, 1], atol=2e-13, rtol=2e-13)
    same(learned_freeze["window_transfer"]["coverage"], coverage)
    require(coverage.tolist() == [1, 2, 3, 3, 3, 3, 2, 1], "Incorrect window coverage")
    require(int(ambiguous.sum()) == learned_freeze["window_transfer"]["circular_fallback_angle_components"], "Fallback count differs")
    same(learned_freeze["window_transfer"]["circular_fallback_by_site"], ambiguous.sum(axis=0))
    require(rbf.fallback_components == learned_freeze["window_transfer"]["n6_rbf_fallback_angle_components"], "Within-window fallback count differs")

    prepared, physical, state_rows = [], [], []
    maxima = {"endpoint_error": 0., "trace_error": 0., "hermiticity_error": 0., "crossing_residual": 0.}
    retry_count = 0
    for index, entry in enumerate(design):
        identifier = entry["id"]
        records = {}
        payloads = {}
        for kind in ("prepared", "records"):
            hashes = read(folder / kind / f"{identifier}.hashes.json")
            for extension in ("json", "npz"):
                require(sha(folder / kind / f"{identifier}.{extension}") == hashes[f"{extension}_sha256"], "Per-case sidecar hash differs")
            require(hashes["protocol_sha256"] == manifest["protocol_sha256"], "Sidecar protocol differs")
            records[kind] = read(folder / kind / f"{identifier}.json")
            payloads[kind] = arrays(folder / kind / f"{identifier}.npz")
            require(records[kind]["id"] == identifier and records[kind]["protocol_sha256"] == manifest["protocol_sha256"], "Per-case identity differs")
        prep, record = records["prepared"], records["records"]
        prepared.append(prep); physical.append(record)
        pa, actual = payloads["prepared"], payloads["records"]
        require(sha(folder / "prepared" / f"{identifier}.hashes.json") == freeze["prepared_hashes_sha256"][identifier], "Prepared control changed after freeze")
        require(record["prediction_freeze_sha256"] == sha(folder / "prediction_freeze.json"), "Physical run uses different controls")
        for name in pa:
            np.testing.assert_array_equal(pa[name], predictions[name][index])
        np.testing.assert_array_equal(actual["theta"], pa["theta"])
        np.testing.assert_array_equal(actual["times"], measured["times"][index])
        for kind in ("patch", "full"):
            expected_q = np.mean((pa[f"{kind}_features"] - pa[f"{kind}_target"]) ** 2, axis=1)
            same(pa[f"{kind}_reward"], expected_q)
            runs = prep["teacher_runs"][kind]
            require(len(runs) == 8, "Optimizer start count changed")
            winner = int(np.argmin([row["best_cost"] for row in runs]))
            require(winner == prep["teacher_winner_indices"][kind], "Reference selected using another objective")
            method = 2 if kind == "patch" else 3
            same(pa["theta"][method], runs[winner]["best_theta"])
            np.testing.assert_allclose(pa[f"{kind}_reward"][method], runs[winner]["best_cost"], rtol=1e-8, atol=1e-12)
            for run in runs:
                require(1 <= run["best_call"] <= run["evaluation_count"] <= run["budget"] == 250,
                        "Invalid optimizer best-call/count/budget")
                require(run["best_cost"] <= run["initial_cost"] and not run["saved_costs_scaled"] and run["optimizer_scale"] == 1e6,
                        "Seed retention or physical objective units changed")
        require(prep["physics_selected_by_own_reward_only"] and not prep["global_optimum_certified"], "Incorrect reference claim")
        same(pa["theta"][4], prep["shared_angle"]["theta"])
        require(not prep["shared_angle"]["selection_uses_full_reward_or_time"] and not prep["shared_angle"]["global_optimum_certified"], "Shared-angle reference claim changed")
        require(record["all_physical_checks_valid"], "Recorded physical failure")
        for j, name in enumerate(METHODS):
            row = record["methods"][name]
            state_rows.append(row)
            same(row["hitting_time"], actual["times"][j])
            error = float(np.max(np.abs(actual["direct_endpoint_features"][j] - pa["full_features"][j])))
            same(row["endpoint_krylov_max_abs_error"], error)
            require(error <= config["ode"]["endpoint_agreement_atol"] and row["all_checks_valid"], "Endpoint/physical verification failed")
            for key in ("trace_error", "hermiticity_error", "crossing_residual"):
                require(row[key] <= config["ode"]["verification_atol"], "Physical acceptance threshold exceeded")
                maxima[key] = max(maxima[key], row[key])
            require(row["minimum_eigenvalue"] >= -config["ode"]["verification_atol"], "Positivity failure")
            maxima["endpoint_error"] = max(maxima["endpoint_error"], error)
            attempts = row["retry_attempts"]
            require(len(attempts) == row["retry_count"] + 1 and attempts[-1]["valid"]
                    and all(not a["valid"] for a in attempts[:-1]), "Malformed numerical retry ledger")
            for attempt, declared in zip(attempts, config["ode_retry_tolerances"]):
                same([attempt["rtol"], attempt["atol"]], declared)
            require(len(attempts) <= len(config["ode_retry_tolerances"]), "Undeclared retry tolerance")
            retry_count += row["retry_count"]

    times = measured["times"]
    for j, name in enumerate(METHODS):
        ratio = times[:, j] / times[:, 2]
        same(summary["methods"][name], {"mean_ratio": float(ratio.mean()), "median_ratio": float(np.median(ratio)),
             "p90_ratio": float(np.quantile(ratio, .9)), "max_ratio": float(ratio.max()),
             "mean_time": float(times[:, j].mean()), "median_time": float(np.median(times[:, j]))})
        if j:
            same(summary["nn_vs_comparators"][name], paired(times[:, 0], times[:, j], config["comparison_relative_tie"], config["seed"] + 90 + j))
    for kind in ("patch", "full"):
        runs = [run for row in prepared for run in row["teacher_runs"][kind]]
        selected = [row["teacher_runs"][kind][row["teacher_winner_indices"][kind]] for row in prepared]
        same(summary["optimizer_status"][kind], {"run_count": len(runs), "converged_count": sum(r["success"] for r in runs),
             "at_budget_cap_count": sum(r["evaluation_count"] >= r["budget"] for r in runs),
             "selected_nonconverged_count": sum(not r["success"] for r in selected),
             "evaluation_counts": dist([r["evaluation_count"] for r in runs])})
    require(summary["case_count"] == 32 and summary["physical_check_count"] == 288 and summary["all_physical_checks_valid"], "Summary counts differ")
    require(summary["reference_scope"] == "finite_budget_surrogate_optimizers_not_global_time_optima"
            and summary["rbf_scope"] == "fixed_three_window_n6_transfer_heuristic", "Scientific reference scope differs")

    costs = {
        "patch_standalone_setup_seconds": [r["patch_costs"]["standalone_build_seconds"] + r["patch_costs"]["precompute_seconds"] + r["thermal_costs"]["construction_seconds"] for r in prepared],
        "full_standalone_setup_seconds": [r["full_costs"]["standalone_build_seconds"] + r["full_costs"]["precompute_seconds"] for r in prepared],
        "patch_eight_start_optimization_seconds": [r["optimizer_seconds"]["patch"] for r in prepared],
        "full_eight_start_optimization_seconds": [r["optimizer_seconds"]["full"] for r in prepared],
        "shared_angle_optimization_seconds": [r["shared_angle"]["wall_seconds"] for r in prepared],
        "physical_case_seconds": [r["wall_seconds"] for r in physical],
    }
    same(summary["costs"], {name: dist(values) for name, values in costs.items()})
    for label, buffer in (("patch", 3), ("thermal", 4)):
        sizes = [min(7, i + buffer) - max(0, i - buffer) + 1 for i in range(8) for _ in range(3)]
        sizes += [min(7, i + 1 + buffer) - max(0, i - buffer) + 1 for i in range(7) for _ in range(9)]
        expected = {"maximum_patch_sites": max(sizes), "full_chain_observable_fraction": sum(m == 8 for m in sizes) / len(sizes)}
        same(summary["patch_geometry"][label], expected)
        for record in prepared:
            same(record[f"{label}_costs"]["full_chain_observable_fraction"], expected["full_chain_observable_fraction"])

    selected_cases = sorted({int(np.argmax(times[:, 0] / times[:, 2])), int(np.argmax(times[:, 0] / times[:, 5]))})
    selected_methods = [0, 2, 5]
    helper_hash = sha(ROOT / "warmstart/patch_nn/audit_physics.py")
    require(helper_hash == read(ROOT / config["source_test_directory"] / "independent_physics_audit.json")["audit_source_sha256"],
            "Previously audited independent physical helper changed")
    replay = [replay_case(ids[i], features[i], predictions["theta"][i, selected_methods], times[i, selected_methods],
                         predictions["full_features"][i, selected_methods], predictions["full_target"][i],
                         [METHODS[j] for j in selected_methods], config) for i in selected_cases]
    verify_manifest(folder, "completed")
    require(sha(folder / "manifest.json") == manifest_hash, "Production manifest changed during audit")
    result = {"status": "passed", "all_checks_passed": True, "cases": 32, "physical_records_checked": len(state_rows),
              "artifact_entries_checked": len(manifest["artifacts_sha256"]), "source_entries_checked": len(manifest["source_fingerprints"]),
              "previous_frozen_artifact_entries_preserved": previous_hashes,
              "all_parameters_fresh_including_reflection": True,
              "frozen_nn_predictions_exactly_reproduced": True, "frozen_window_rbf_predictions_reproduced": True,
              "n6_checkpoint_sha256": provenance["checkpoint_sha256"], "rbf_choice": provenance["rbf_choice"],
              "all_reward_values_and_time_statistics_reconstructed": True,
              "paired_bootstrap_comparisons_reconstructed": 8,
              "optimizer_status": summary["optimizer_status"], "numerical_retry_count": retry_count,
              "maximum_saved_numerical_errors": maxima,
              "independent_physical_replays": replay,
              "independent_replay_rule": config["physical_audit_rule"],
              "independent_replayed_states": sum(len(row["states"]) for row in replay),
              "audit_source_sha256": sha(__file__), "physical_helper_sha256": helper_hash,
              "manifest_sha256": manifest_hash, "wall_seconds": time.perf_counter() - started,
              "scope": "Independent reconstruction and representative numerical replay only; no training, refinement, reselection or frozen artifact changes."
              }
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=str(ROOT / "results/transfer_n8_v1"))
    args = parser.parse_args()
    result = audit(args.run)
    print(json.dumps({key: result[key] for key in ("status", "cases", "physical_records_checked", "independent_replayed_states", "wall_seconds")}, indent=2))
