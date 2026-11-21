"""Independent arithmetic and original-generator audit of a completed study.

Reads frozen outputs and writes only a new independent_audit.json. No reward,
control, split, or optimization decision is changed. Reward formulas and
statistics below are recomputed without the benchmark's scoring helpers.
"""
from __future__ import annotations

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.linalg import expm

from experiments.local_fields_feasibility import build_local_problem


ROOT = Path(__file__).resolve().parents[2]
PAULIS = [np.array([[0, 1], [1, 0]], complex),
          np.array([[0, -1j], [1j, 0]], complex),
          np.diag([1., -1.]).astype(complex)]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def require(condition, label):
    if not condition:
        raise AssertionError(label)


def close(actual, expected, label, atol=1e-10, rtol=1e-10):
    if not np.allclose(actual, expected, rtol=rtol, atol=atol):
        raise AssertionError(f"{label}: actual={actual!r}; expected={expected!r}")


def describe(values):
    values = np.asarray(values, float)
    return {"mean": float(np.mean(values)), "median": float(np.median(values)),
            "p90": float(np.percentile(values, 90)), "max": float(np.max(values)),
            "min": float(np.min(values))}


def check_description(saved, values, label):
    for key, expected in describe(values).items():
        close(saved[key], expected, f"{label}/{key}")


def reconstruct_pair_distances(moments, target):
    residual = moments - target
    answers = []
    for pair in range(3):
        matrix = np.zeros((*residual.shape[:-1], 4, 4), complex)
        for axis, pauli in enumerate(PAULIS):
            matrix += residual[..., 3 * pair + axis, None, None] * np.kron(pauli, np.eye(2)) / 4
            matrix += residual[..., 3 * (pair + 1) + axis, None, None] * np.kron(np.eye(2), pauli) / 4
            for other, second in enumerate(PAULIS):
                matrix += residual[..., 12 + 9 * pair + 3 * axis + other, None, None] * np.kron(pauli, second) / 4
        answers.append(np.sum(np.abs(np.linalg.eigvalsh(matrix)), axis=-1) / 2)
    return np.stack(answers, axis=-1)


def scores_independently(arrays, config):
    moments, target = arrays["expectations"], arrays["target"]
    error = (moments - target) ** 2
    local = arrays["pair_distances"].max(axis=-1)
    scores = {}
    for elapsed, column in ((8, 3), (16, 4)):
        scores[f"site_mse_t{elapsed}"] = error[:, column, :12].sum(axis=-1) / 12
        scores[f"local_moment_mse_t{elapsed}"] = error[:, column].sum(axis=-1) / 39
        scores[f"max_pair_distance_t{elapsed}"] = local[:, column]
    scores["window_mean_pair_distance_4_8_16"] = (local[:, 2] + local[:, 3] + local[:, 4]) / 3
    scores["window_max_pair_distance_4_8_16"] = np.maximum.reduce([local[:, 2], local[:, 3], local[:, 4]])
    scores["moment_stationarity_t0"] = np.sum(arrays["derivatives"] ** 2, axis=-1) / 39
    scores["negative_initial_progress_0_2"] = (local[:, 1] - local[:, 0]) / 2
    settings = config["extrapolation"]
    for left, right, a, b in ((4, 8, 2, 3), (8, 16, 3, 4)):
        first, last = np.maximum(local[:, a], settings["error_floor"]), np.maximum(local[:, b], settings["error_floor"])
        rate = (np.log(first) - np.log(last)) / (right - left)
        value = np.full(128, settings["finite_penalty"])
        valid = rate > settings["minimum_positive_rate"]
        value[valid] = np.minimum(settings["finite_penalty"], np.maximum(0., right + np.log(last[valid] / config["epsilon"]) / rate[valid]))
        scores[f"extrapolated_total_{left}_{right}"] = value
    return scores


def initial_moments(theta):
    bloch = np.stack([np.sin(theta), np.zeros_like(theta), np.cos(theta)], axis=-1)
    pairs = [np.einsum("bi,bj->bij", bloch[:, site], bloch[:, site + 1]).reshape(-1, 9) for site in range(3)]
    return np.concatenate([bloch.reshape(-1, 12), *pairs], axis=-1)


def product_state(theta):
    vector = np.array([1.])
    for angle in theta:
        vector = np.kron(vector, [np.cos(angle / 2), np.sin(angle / 2)])
    return np.outer(vector, vector)


def verify_record_selections(record, arrays, scores, config):
    truth = arrays["true_times"]
    best = int(np.argmin(truth))
    for name, values in scores.items():
        saved = record["selections"][name]
        selected = int(np.argmin(values))
        require(saved["selected_index"] == selected, f"{record['id']}/{name}/argmin")
        require(saved["pool_best_index"] == best, "Pool best index")
        close(saved["selected_time"], truth[selected], "Selected time")
        close(saved["pool_best_time"], truth[best], "Pool reference time")
        ratio = truth[selected] / truth[best]
        close(saved["ratio_to_pool_best"], ratio, "Pool ratio")
        close(saved["regret"], ratio - 1, "Regret")
        close(saved["ratio_to_field"], truth[selected] / truth[3], "Field ratio")
        require(saved["within_5_percent"] == bool(ratio <= 1.05), "Near-best flag")
        require(saved["global_optimum_certified"] is False, "No global certification")
    screening = record["progressive_screen"]
    local = arrays["pair_distances"].max(axis=-1)
    active, end_times = list(range(128)), np.full(128, 4.)
    near = set(np.flatnonzero(truth <= 1.05 * truth.min()))
    for stage, column, retain, elapsed in zip(screening["stages"], [2, 3], [64, 32], [4, 8]):
        end_times[active] = elapsed
        active = sorted(active, key=lambda index: local[index, column])[:retain]
        require(stage["retained_indices"] == active, "Progressive retained indices")
        near_retained = len(near.intersection(active))
        require(stage["nearbest_retained"] == near_retained, "Near-best retention")
        require(stage["all_nearbest_discarded"] == (near_retained == 0), "False pruning indicator")
    end_times[active] = 16
    selected = min(active, key=lambda index: local[index, 4])
    require(screening["selected_index"] == selected, "Progressive final selection")
    require(screening["final_survivors"] == active, "Final survivors")
    close(screening["ratio_to_pool_best"], truth[selected] / truth.min(), "Screening ratio")
    discarded = sorted(set(range(128)) - set(active))
    require(screening["discarded_indices"] == discarded, "Discarded candidates")
    audit = np.random.default_rng(record["group_seed"] + config["screening"]["reject_audit_seed_offset"]).choice(discarded, size=8, replace=False)
    require(screening["random_reject_audit_indices"] == audit.tolist(), "Random rejected-candidate audit")
    costs = screening["cost_models"]
    close(costs["continued_trajectory_time_units"], end_times.sum(), "Continued trajectory budget")
    close(costs["random_reject_audit_extra_continued_time_units"], np.sum(16 - end_times[audit]), "Rejected-candidate extra budget")


def check_aggregate(rows, saved, method, config):
    metrics = [row["progressive_screen"] if method == "progressive_screen" else row["selections"][method] for row in rows]
    ratios = np.array([item["ratio_to_pool_best"] for item in metrics])
    fields = np.array([item["ratio_to_field"] for item in metrics])
    logs = np.log(ratios)
    groups = sorted(set(row["group_id"] for row in rows))
    require(saved["cases"] == len(rows) and saved["hamiltonian_groups"] == len(groups), "Aggregation sizes")
    check_description(saved["ratio_to_pool_best"], ratios, "Ratio statistics")
    check_description(saved["regret"], ratios - 1, "Regret statistics")
    check_description(saved["ratio_to_field"], fields, "Field statistics")
    close(saved["mean_log_ratio_to_pool_best"], logs.mean(), "Mean log regret")
    close(saved["geometric_ratio_to_pool_best"], np.exp(logs.mean()), "Geometric ratio")
    close(saved["geometric_speedup_over_field"], np.exp(-np.log(fields).mean()), "Field speedup")
    close(saved["within_5_percent_fraction"], np.mean(ratios <= 1.05), "Near-best fraction")
    group_means = np.array([logs[[row["group_id"] == group for row in rows]].mean() for group in groups])
    settings = config["bootstrap"]
    draws = np.random.default_rng(settings["seed"]).integers(0, len(groups), (settings["resamples"], len(groups)))
    bootstrap = np.exp(np.mean(group_means[draws], axis=1))
    tail = (1 - settings["confidence"]) / 2
    close(saved["exploratory_group_bootstrap_geometric_ratio_ci"], np.quantile(bootstrap, [tail, 1 - tail]), "Grouped bootstrap interval")


def check_optimizer(optimizer, config):
    runs = optimizer["runs"]
    require([row["start_index"] for row in runs] == config["exploitation"]["start_indices"], "Fixed optimizer starts")
    total = 0
    for row in runs:
        calls = row["objective_calls_including_initial"]
        require(calls <= config["exploitation"]["max_objective_calls_per_start_including_initial"], "Optimizer call cap")
        require(calls == row["scipy_nfev"] + 1, "Initial call included")
        require(row["new_objective_evaluations"] <= calls, "Cache evaluation count")
        require(row["best_score"] <= row["initial_score"] + 1e-12, "Best seed retained")
        require(len(row["best_theta"]) == 4 and np.isfinite(row["best_theta"]).all(), "Physical controls finite")
        total += calls
    require(optimizer["objective_calls"] == total, "Total optimizer calls")
    require(optimizer["unique_objective_evaluations"] == sum(row["new_objective_evaluations"] for row in runs), "Unique cached calls")


def audit(folder):
    started = time.perf_counter()
    manifest, config, design, selection, summary = [read(folder / name) for name in ("manifest.json", "config.json", "design.json", "selection.json", "summary.json")]
    require(manifest["status"] == "completed" and summary["status"] == "completed", "Study completed")
    require(canonical(config) == manifest["config_sha256"] == selection["config_sha256"], "Configuration SHA")
    require(canonical(design) == manifest["design_sha256"] == selection["design_sha256"], "Design SHA")
    require(digest(folder / "selection.json") == manifest["selection_sha256"], "Selection SHA")
    for name, expected in manifest["source_fingerprints"].items():
        require(digest(ROOT / name) == expected, f"Source SHA: {name}")
    for name, expected in manifest["artifacts_sha256"].items():
        require(digest(folder / name) == expected, f"Artifact SHA: {name}")
    require(selection["source_fingerprints"] == manifest["source_fingerprints"], "Selection source provenance")
    require(len(design) == 96 and len(set(item["id"] for item in design)) == 96, "96 distinct cases")
    grouped = {}
    for item in design:
        grouped.setdefault(item["group_id"], []).append(item)
    require(len(grouped) == 32, "32 Hamiltonian groups")
    field_keys = set()
    for group in grouped.values():
        require(len(group) == 3 and len(set(item["split"] for item in group)) == 1, "Group split intact")
        require(sorted(item["parameters"]["beta"] for item in group) == config["design"]["beta_values"], "Three beta values per group")
        keys = {(item["parameters"]["hx"], *item["parameters"]["hz_sites"]) for item in group}
        require(len(keys) == 1 and not keys.intersection(field_keys), "Distinct Hamiltonians across groups")
        field_keys.update(keys)
    records, arrays_by_id, group_angles = [], {}, {}
    max_score_error, max_pair_error, max_initial_error = 0., 0., 0.
    for item in design:
        record = read(folder / "records" / (item["id"] + ".json"))
        require(all(record[key] == item[key] for key in item), "Record/design agreement")
        require(record["config_sha256"] == manifest["config_sha256"] and record["source_fingerprints"] == manifest["source_fingerprints"], "Record provenance")
        require(record["global_optimum_certified"] is False and record["nn_trained"] is False, "Scope flags")
        archive = folder / record["features_npz"]
        require(digest(archive) == record["features_npz_sha256"], "Feature SHA")
        with np.load(archive, allow_pickle=False) as data:
            arrays = {name: data[name].copy() for name in data.files}
        require(arrays["theta"].shape == (128, 4) and arrays["expectations"].shape == (128, 5, 39), "Feature shapes")
        require(np.isfinite(arrays["true_times"]).all() and np.all(arrays["true_times"] > 0), "Positive truth times")
        if item["group_id"] in group_angles:
            close(arrays["theta"], group_angles[item["group_id"]], "Beta-independent pool", atol=0, rtol=0)
        group_angles[item["group_id"]] = arrays["theta"]
        initial = initial_moments(arrays["theta"])
        max_initial_error = max(max_initial_error, float(np.max(np.abs(initial - arrays["expectations"][:, 0]))))
        close(arrays["expectations"][:, 0], initial, "Product-state initial moments", atol=1e-9)
        pairs = reconstruct_pair_distances(arrays["expectations"], arrays["target"])
        max_pair_error = max(max_pair_error, float(np.max(np.abs(pairs - arrays["pair_distances"]))))
        close(arrays["pair_distances"], pairs, "Pair trace distances")
        scores = scores_independently(arrays, config)
        recomputed = np.column_stack([scores[name] for name in config["methods"]])
        max_score_error = max(max_score_error, float(np.max(np.abs(recomputed - arrays["scores"]))))
        close(arrays["scores"], recomputed, "All reward scores", atol=1e-9)
        verify_record_selections(record, arrays, scores, config)
        records.append(record)
        arrays_by_id[item["id"]] = arrays
    splits = {split: [row for row in records if row["split"] == split] for split in ("development", "audit")}
    require(all(len(rows) == 48 for rows in splits.values()), "48 cases per split")
    means = {name: np.mean([np.log(row["selections"][name]["ratio_to_pool_best"]) for row in splits["development"]]) for name in config["methods"]}
    primary = min(config["methods"], key=lambda name: means[name])
    require(primary == selection["primary_method"] == summary["primary_method"], "Development-only selected reward")
    require(selection["development_ids"] == [row["id"] for row in splits["development"]], "Development selection IDs")
    for name in config["methods"]:
        close(selection["development_mean_log_regret"][name], means[name], "Selection metric")
        for split, rows in splits.items():
            check_aggregate(rows, summary["methods"][name][split], name, config)
    for split, rows in splits.items():
        check_aggregate(rows, summary["progressive_screen"][split], "progressive_screen", config)
    expected_exploits = [f"audit_h{index:03d}_b{index % 3:02d}" for index in config["exploitation"]["audit_group_indices"]]
    exploits = [row for row in records if row["exploitation"] is not None]
    require([row["id"] for row in exploits] == expected_exploits == selection["audit_case_ids"], "Predeclared eight exploitation cases")
    worsened_count, proxy_ratios = 0, []
    for row in exploits:
        exploit = row["exploitation"]
        proxy, direct = exploit["proxy_optimization"], exploit["direct_truth_optimizer_comparator"]
        require(read(folder / "proxy_optimizations" / (row["id"] + ".json")) == proxy, "Saved pre-truth proxy decision")
        require(proxy["frozen_before_any_case_truth_hitting_time"] is True, "Proxy freeze flag")
        require(proxy["primary_method"] == primary, "Frozen reward used")
        check_optimizer(proxy, config)
        check_optimizer(direct, config)
        chosen = int(np.argmin([run["best_score"] for run in proxy["runs"]]))
        require(chosen == proxy["selected_proxy_run_index"] == exploit["selected_proxy_run_index"], "Proxy chosen by reward, not truth")
        chosen_time = exploit["post_freeze_truth_comparisons"][chosen]["best_proxy_true_time"]
        close(exploit["selected_proxy_true_time"], chosen_time, "Chosen proxy time")
        direct_best = min(run["best_score"] for run in direct["runs"])
        close(exploit["best_direct_optimizer_true_time"], direct_best, "Direct comparator best")
        proxy_ratios.append(chosen_time / direct_best)
        for run, comparison in zip(proxy["runs"], exploit["post_freeze_truth_comparisons"]):
            close(comparison["initial_true_time"], arrays_by_id[row["id"]]["true_times"][run["start_index"]], "Seed true time")
            tolerance = config["numerics"]["reward_improvement_absolute_tolerance"] + config["numerics"]["reward_improvement_relative_tolerance"] * abs(run["initial_score"])
            improved = run["best_score"] < run["initial_score"] - tolerance
            worsened = comparison["best_proxy_true_time"] > comparison["initial_true_time"] + config["numerics"]["win_relative_tolerance"] * max(1., comparison["initial_true_time"])
            require(comparison["reward_improved_true_worsened"] == (improved and worsened), "Reward exploitation failure flag")
            worsened_count += int(improved and worsened)
    require(summary["audit_exploitation"]["reward_improved_true_worsened_count"] == worsened_count, "Exploitation failure count")
    check_description(summary["audit_exploitation"]["proxy_selected_over_direct_optimizer_best"], proxy_ratios, "Operational proxy/direct ratio")

    # Re-evolve every independently checked audit state using the original
    # generator. No spectral time search or reward optimization is rerun.
    direct_count, max_threshold, max_saved_difference = 0, 0., 0.
    for row in splits["audit"]:
        p = row["parameters"]
        problem = build_local_problem(p["hx"], p["hz_sites"], p["beta"])
        sigma = np.diag(problem.gibbs_eigenvalues)
        for label, check in row["physical_checks"].items():
            if "candidate_index" in check:
                theta = arrays_by_id[row["id"]]["theta"][check["candidate_index"]]
            else:
                exploit = row["exploitation"]
                is_proxy = label == "proxy_optimized_selected"
                optimizer = exploit["proxy_optimization"] if is_proxy else exploit["direct_truth_optimizer_comparator"]
                index = exploit["selected_proxy_run_index"] if is_proxy else exploit["selected_direct_run_index"]
                theta = optimizer["runs"][index]["best_theta"]
            energy_rho = problem.energy_vectors.conj().T @ product_state(theta) @ problem.energy_vectors
            require(check["valid"] and check["method"] == "expm_of_original_generator", "Stored physical audit valid")
            for sample in check["samples"]:
                evolved = (expm(sample["time"] * problem.liouvillian) @ energy_rho.reshape(-1)).reshape(16, 16)
                require(np.linalg.norm(evolved - evolved.conj().T) < 1e-8 and abs(np.trace(evolved) - 1) < 1e-8, "Direct evolution normalized/Hermitian")
                hermitian = (evolved + evolved.conj().T) / 2
                require(np.linalg.eigvalsh(hermitian).min() > -1e-8, "Direct evolution positive")
                distance = np.sum(np.abs(np.linalg.eigvalsh(hermitian - sigma))) / 2
                max_saved_difference = max(max_saved_difference, abs(float(distance) - sample["trace_distance"]))
                close(sample["trace_distance"], distance, "Replayed original-generator distance", atol=1e-9)
                if sample["position"] == "at":
                    max_threshold = max(max_threshold, abs(float(distance) - config["epsilon"]))
                    require(abs(distance - config["epsilon"]) < 1e-7, "Physical hitting threshold")
                elif sample["position"] == "before":
                    require(distance >= config["epsilon"] - 1e-7, "Before physical threshold")
                else:
                    require(distance <= config["epsilon"] + 1e-7, "After physical threshold")
            direct_count += 1
    require(direct_count == summary["physical_checks"]["count"] == 112, "All 112 original-generator state checks replayed")
    # Recheck immutable artifact hashes after the audit too.
    for name, expected in manifest["artifacts_sha256"].items():
        require(digest(folder / name) == expected, f"Frozen artifact changed during audit: {name}")
    return {"status": "passed", "all_checks_passed": True, "records": 96, "hamiltonian_groups": 32,
            "artifact_hashes_checked": len(manifest["artifacts_sha256"]),
            "source_hashes_checked": len(manifest["source_fingerprints"]), "primary_method": primary,
            "reward_values_recomputed": 96 * 128 * len(config["methods"]),
            "max_reward_recomputation_absolute_error": max_score_error,
            "max_pair_distance_reconstruction_error": max_pair_error,
            "max_product_initial_moment_error": max_initial_error,
            "development_selection_and_all_group_bootstrap_intervals_recomputed": True,
            "progressive_choices_and_random_audits_recomputed": True,
            "optimizer_cases": len(exploits), "optimizer_starts_per_objective": 32,
            "all_call_caps_and_reward_only_output_choices_verified": True,
            "reward_improved_true_worsened_count": worsened_count,
            "original_generator_states_replayed": direct_count,
            "original_generator_timepoints_replayed": 3 * direct_count,
            "max_replayed_threshold_residual": max_threshold,
            "max_replayed_vs_saved_distance_error": max_saved_difference,
            "manifest_sha256": digest(folder / "manifest.json"),
            "audit_source_sha256": digest(__file__), "wall_seconds": time.perf_counter() - started,
            "scope": "Post-completion consistency and numerical replay only. No decisions or frozen artifacts altered. Pool best is not a global optimum; group bootstrap is conditional on the development-selected reward. File hashes and mocked ordering tests support provenance, not an external execution attestation."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "results/reward_study_v1")
    args = parser.parse_args()
    folder = args.run.resolve()
    output = folder / "independent_audit.json"
    if output.exists():
        raise FileExistsError("Refusing to replace an existing independent audit")
    try:
        result = audit(folder)
    except Exception as error:
        result = {"status": "failed", "all_checks_passed": False,
                  "error": f"{type(error).__name__}: {error}", "audit_source_sha256": digest(__file__)}
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        raise
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
