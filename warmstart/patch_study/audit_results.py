"""Independent post-run arithmetic and direct-dynamics audit of patch results.

The six-site replay constructs only the Hamiltonian, filtered jumps and
coherent correction, then integrates the GKLS matrix equation. It never
constructs or diagonalizes a full Liouvillian. No selection is changed.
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
from scipy.integrate import solve_ivp
from scipy.linalg import expm


ROOT = Path(__file__).resolve().parents[2]
AXES = (np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]], complex),
        np.diag([1., -1.]).astype(complex))
VARIANTS = ("deployable", "exact_target_diagnostic", "exact_features_diagnostic")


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
    if not np.allclose(actual, expected, atol=atol, rtol=rtol):
        raise AssertionError(f"{label}: {actual!r} != {expected!r}")


def distribution(values):
    values = np.asarray(values, float)
    return {"mean": float(np.mean(values)), "median": float(np.median(values)),
            "p90": float(np.percentile(values, 90)), "max": float(np.max(values)), "min": float(np.min(values))}


def ranks(values):
    order = np.argsort(values, kind="stable")
    result = np.empty(len(values), float)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        result[order[start:end]] = (start + end - 1) / 2
        start = end
    return result


def comparison(exact, approximate, truth, config):
    eorder, aorder = np.argsort(exact, kind="stable"), np.argsort(approximate, kind="stable")
    best, selected = int(eorder[0]), int(aorder[0])
    first, second = np.triu_indices(len(exact), 1)
    de, da = exact[first] - exact[second], approximate[first] - approximate[second]
    esign, asign = np.sign(de), np.sign(da)
    concordant = np.sum(esign * asign > 0)
    discordant = np.sum(esign * asign < 0)
    comparable = concordant + discordant
    xonly = np.sum((esign == 0) & (asign != 0))
    yonly = np.sum((esign != 0) & (asign == 0))
    resolved = bool(np.ptp(exact) > 0 and np.ptp(approximate) > 0)
    spearman = float(np.corrcoef(ranks(exact), ranks(approximate))[0, 1]) if resolved else None
    kendall = float((concordant - discordant) / np.sqrt((comparable + xonly) * (comparable + yonly))) if resolved else None
    num = config["numerics"]
    enontie = np.abs(de) > num["reward_abs_tie"] + num["reward_rel_tie"] * np.maximum(np.abs(exact[first]), np.abs(exact[second]))
    anontie = np.abs(da) > num["reward_abs_tie"] + num["reward_rel_tie"] * np.maximum(np.abs(approximate[first]), np.abs(approximate[second]))
    both = enontie & anontie
    inversions = int(np.sum(both & (esign != asign)))
    excess, eta = float(exact[selected] - exact[best]), float(np.max(np.abs(exact - approximate)))
    top = config["top_count"]
    return {"selected_index": selected, "exact_reward_winner_index": best, "spearman": spearman,
            "kendall": kendall, "correlation_resolved": resolved,
            "top_overlap": len(set(eorder[:top]) & set(aorder[:top])) / top, "top_count": top,
            "pairwise_inversion_count": inversions, "pairwise_comparable_count": int(both.sum()),
            "pairwise_inversion_fraction": inversions / int(both.sum()) if both.any() else None,
            "approximate_tie_fraction_among_exact_nonties": float(np.mean(~anontie[enontie])) if enontie.any() else None,
            "selected_exact_reward": float(exact[selected]), "best_exact_reward": float(exact[best]),
            "selected_exact_reward_ratio": float(exact[selected] / exact[best]) if exact[best] > num["ratio_denominator_floor"] else None,
            "reward_ratio_resolved": bool(exact[best] > num["ratio_denominator_floor"]),
            "selected_exact_reward_excess": excess,
            "within_five_percent_exact_reward": bool(excess <= .05 * exact[best] + num["reward_abs_tie"]),
            "reward_max_abs_error_eta_pool": eta,
            "finite_pool_2eta_bound_valid": bool(excess <= 2 * eta + 1e-12),
            "selected_true_time": float(truth[selected]), "exact_reward_winner_true_time": float(truth[best]),
            "true_time_over_exact_reward_winner": float(truth[selected] / truth[best]),
            "true_time_over_best_pool": float(truth[selected] / truth.min()),
            "true_time_over_field_aligned": float(truth[selected] / truth[3])}


def nested_comparison(saved, expected, label):
    for key, value in expected.items():
        actual = saved[key]
        if isinstance(value, dict):
            nested_comparison(actual, value, f"{label}/{key}")
        elif value is None or isinstance(value, (str, bool)):
            require(actual == value, f"{label}/{key}")
        else:
            close(actual, value, f"{label}/{key}")


def inspect_costs(costs, n, buffer, config):
    require(costs["rate_normalization"] == config["rate_normalization"], "Rate convention")
    close(costs["tau"], config["tau"], "Fixed physical time")
    supports = [[site] for site in range(n) for _ in range(3)] + [[site, site + 1] for site in range(n - 1) for _ in range(9)]
    intervals = [(0, n - 1) if buffer is None else (max(0, min(s) - buffer), min(n - 1, max(s) + buffer)) for s in supports]
    unique = sorted(set(intervals))
    require([tuple(row["interval"]) for row in costs["intervals"]] == unique, "Patch intervals")
    require(costs["patch_sizes"] == [right - left + 1 for left, right in unique], "Patch sizes")
    require(costs["observable_count"] == 3 * n + 9 * (n - 1), "Observable count")
    require(costs["max_patch_size"] == max(right - left + 1 for left, right in unique), "Maximum patch size")
    close(costs["full_chain_observable_fraction"], sum(interval == (0, n - 1) for interval in intervals) / len(intervals), "Full-chain observable fraction")
    for row in costs["intervals"]:
        require(row["physics"]["rate_normalization"] == config["rate_normalization"], "Every patch uses per-site rates")
        require(row["physics"]["zero_modes_at_tolerance"] == 1, "Resolved unique stationary state")


def local_operators(n):
    local = []
    for site in range(n):
        site_axes = []
        for pauli in AXES:
            operator = np.ones((1, 1), complex)
            for position in range(n):
                operator = np.kron(operator, pauli if position == site else np.eye(2))
            site_axes.append(operator)
        local.append(site_axes)
    moments = [operator for site_axes in local for operator in site_axes]
    moments += [local[site][left] @ local[site + 1][right]
                for site in range(n - 1) for left in range(3) for right in range(3)]
    return local, np.asarray(moments)


def product_density(theta):
    vector = np.array([1.])
    for angle in theta:
        vector = np.kron(vector, [np.cos(angle / 2), np.sin(angle / 2)])
    return np.outer(vector, vector)


def replay_n4(record, arrays, config):
    from experiments.local_fields_feasibility import build_local_problem
    p = record["parameters"]
    problem = build_local_problem(p["hx"], p["hz_sites"], p["beta"])
    _, observables = local_operators(4)
    energy_observables = problem.energy_vectors.conj().T @ observables @ problem.energy_vectors
    sigma = np.diag(problem.gibbs_eigenvalues)
    selected = sorted({int(np.argmin(arrays["exact_reward"]))} | {
        int(np.argmin(arrays[f"reward_b{buffer}_deployable"])) for buffer in config["buffers"]})
    rows = []
    for index in selected:
        rho = problem.energy_vectors.conj().T @ product_density(arrays["theta"][index]) @ problem.energy_vectors
        evolved = (expm(4 * config["tau"] * problem.liouvillian) @ rho.reshape(-1)).reshape(16, 16)
        features = np.einsum("mij,ji->m", energy_observables, evolved).real
        error = float(np.max(np.abs(features - arrays["exact_features"][index])))
        at_hit = (expm(4 * arrays["true_times"][index] * problem.liouvillian) @ rho.reshape(-1)).reshape(16, 16)
        delta = (at_hit + at_hit.conj().T) / 2 - sigma
        threshold = float(abs(np.abs(np.linalg.eigvalsh(delta)).sum() / 2 - config["epsilon"]))
        require(error < 1e-8 and threshold < 1e-7, "N4 original-generator replay")
        rows.append({"candidate_index": index, "max_feature_error": error, "threshold_residual": threshold})
    return {"id": record["id"], "method": "expm_of_frozen_original_n4_generator_at_old_time_4tau", "states": rows}


def replay_without_liouvillian(record, arrays, config, indices):
    started = time.perf_counter()
    n, p = record["n"], record["parameters"]
    dimension = 2 ** n
    local, moments = local_operators(n)
    hamiltonian = sum(-p["hx"] * local[site][0] - p["hz_sites"][site] * local[site][2] for site in range(n))
    hamiltonian -= sum(local[site][2] @ local[site + 1][2] for site in range(n - 1))
    energies, vectors = np.linalg.eigh(hamiltonian)
    probabilities = np.exp(-p["beta"] * (energies - energies.min()))
    probabilities /= probabilities.sum()
    frequencies = p["beta"] * (energies[:, None] - energies[None, :])
    # Independent algebraic form of the same Gaussian filter.
    weights = np.exp(-frequencies / 4 - frequencies ** 2 / 8)
    jumps = np.asarray([weights * (vectors.conj().T @ operator @ vectors) / np.sqrt(3)
                        for site_axes in local for operator in site_axes])
    adjoints = jumps.conj().swapaxes(-1, -2)
    squares = np.sum(adjoints @ jumps, axis=0)
    correction = 0.5j * np.tanh(frequencies / 4) * squares
    left = -1j * correction - squares / 2
    right = left.conj().T
    calls = 0

    def action(elapsed, vector):
        nonlocal calls
        calls += 1
        rho = vector.reshape(dimension, dimension)
        return (left @ rho + rho @ right + np.sum((jumps @ rho) @ adjoints, axis=0)).reshape(-1)

    sigma = np.diag(probabilities)
    stationary_residual = float(np.linalg.norm(action(0., sigma.reshape(-1))))
    require(stationary_residual < 1e-10, "Independent GKLS construction stationary Gibbs state")
    energy_moments = vectors.conj().T @ moments @ vectors
    target = np.einsum("mii,i->m", energy_moments, probabilities).real
    target_error = float(np.max(np.abs(target - arrays["exact_target"])))
    rows = []
    for index in sorted(set(indices)):
        initial = vectors.conj().T @ product_density(arrays["theta"][index]) @ vectors
        hitting = float(arrays["true_times"][index])
        times = np.unique([config["tau"], hitting])
        solution = solve_ivp(action, [0., float(times.max())], initial.reshape(-1), t_eval=times,
                             method="DOP853", rtol=2e-11, atol=2e-13)
        require(solution.success, "Independent matrix-form GKLS integrator succeeded")
        endpoint = solution.y[:, int(np.flatnonzero(times == config["tau"])[0])].reshape(dimension, dimension)
        final = solution.y[:, int(np.flatnonzero(times == hitting)[0])].reshape(dimension, dimension)
        features = np.einsum("mij,ji->m", energy_moments, endpoint).real
        feature_error = float(np.max(np.abs(features - arrays["exact_features"][index])))
        residual = (final + final.conj().T) / 2 - sigma
        threshold_error = float(abs(np.abs(np.linalg.eigvalsh(residual)).sum() / 2 - config["epsilon"]))
        for state in (endpoint, final):
            require(np.linalg.norm(state - state.conj().T) < 1e-8 and abs(np.trace(state) - 1) < 1e-8, "ODE trace and Hermiticity")
            require(np.linalg.eigvalsh((state + state.conj().T) / 2).min() > -1e-8, "ODE positivity")
        require(max(feature_error, target_error, threshold_error) < 1e-7, "Independent GKLS replay")
        rows.append({"candidate_index": int(index), "hitting_time": hitting,
                     "max_feature_error": feature_error, "threshold_residual": threshold_error})
    return {"id": record["id"], "n": n, "states": rows, "method": "DOP853_on_direct_matrix_GKLS_equation",
            "full_liouvillian_constructed": False, "full_liouvillian_diagonalized": False,
            "max_target_error": target_error, "stationary_residual": stationary_residual,
            "rhs_calls": calls, "rtol": 2e-11, "atol": 2e-13, "wall_seconds": time.perf_counter() - started}


def audit(folder):
    started = time.perf_counter()
    config, design, manifest, summary = [read(folder / name) for name in ("config.json", "design.json", "manifest.json", "summary.json")]
    require(manifest["status"] == "completed", "Completed production run")
    require(canonical(config) == manifest["config_sha256"] and canonical(design) == manifest["design_sha256"], "Config/design provenance")
    for name, expected in manifest["source_fingerprints"].items():
        require(digest(ROOT / name) == expected, f"Frozen source {name}")
    for name, expected in manifest["artifacts_sha256"].items():
        require(digest(folder / name) == expected, f"Frozen artifact {name}")
    records, all_arrays, max_reward_error = [], {}, 0.
    metric_count = 0
    for item in design:
        record = read(folder / "records" / f"{item['id']}.json")
        require(all(record[key] == item[key] for key in item), "Design/record agreement")
        with np.load(folder / "records" / f"{item['id']}.npz", allow_pickle=False) as archive:
            arrays = {name: archive[name].copy() for name in archive.files}
        n = item["n"]
        require(arrays["theta"].shape == (128, n), "Fixed candidate pool size")
        close(record["old_total_rate_time_equivalent"], n * config["tau"], "Clock normalization")
        require(record["rate_normalization"] == config["rate_normalization"], "Rate convention")
        if item["scope"] == "scaling_only":
            require(not record["exact_reference_available"] and not record["accuracy_claim"] and not record["global_density_allocated"], "No unjustified large-chain claims")
            require(not any(key.startswith("exact_") or key == "true_times" for key in arrays), "No hidden full-chain truth arrays")
            inspect_costs(record["buffers"]["1"]["costs"], n, 1, config)
            require(record["buffers"]["1"]["costs"]["max_patch_size"] <= 4, "Long-chain local allocation")
            close(arrays["reward_b1"], np.mean((arrays["features_b1"] - arrays["target_b1"]) ** 2, axis=1), "Long-chain reward")
        else:
            inspect_costs(record["exact_costs"], n, None, config)
            features, target, truth = arrays["exact_features"], arrays["exact_target"], arrays["true_times"]
            require(np.isfinite(truth).all() and np.all(truth > 0), "Physical reference times")
            exact = np.mean((features - target) ** 2, axis=1)
            close(arrays["exact_reward"], exact, "Exact reward")
            for buffer in config["buffers"]:
                saved = record["buffers"][str(buffer)]
                inspect_costs(saved["costs"], n, buffer, config)
                pf, pt = arrays[f"features_b{buffer}"], arrays[f"target_b{buffer}"]
                differences = {"features": pf - features, "targets": pt - target,
                               "residuals": (pf - pt) - (features - target)}
                for name, difference in differences.items():
                    nested_comparison(saved["errors"][name], {"rmse": float(np.sqrt(np.mean(difference ** 2))),
                                                             "max_abs": float(np.max(np.abs(difference)))}, f"Error decomposition/{name}")
                rewards = {"deployable": np.mean((pf - pt) ** 2, axis=1),
                           "exact_target_diagnostic": np.mean((pf - target) ** 2, axis=1),
                           "exact_features_diagnostic": np.mean((features - pt) ** 2, axis=1)}
                for variant, reward in rewards.items():
                    archived = arrays[f"reward_b{buffer}_{variant}"]
                    max_reward_error = max(max_reward_error, float(np.max(np.abs(archived - reward))))
                    close(archived, reward, "Variant score")
                    nested_comparison(saved["variants"][variant], comparison(exact, reward, truth, config), "Independent ranking metrics")
                    metric_count += 1
        records.append(record)
        all_arrays[item["id"]] = arrays
    require(len(records) == manifest["record_count"] == 27, "All 27 cases present")
    gates = {}
    for n in (4, 5, 6):
        subset = [row for row in records if row["n"] == n]
        require(len(subset) == config["exact_counts"][str(n)], "Exact case counts")
        nested_comparison(summary["exact"][str(n)]["exact_reward_winner_over_best_pool"],
                          distribution([row["truth"]["exact_reward_winner_over_best_pool"] for row in subset]),
                          "Exact reward winner time relative to pool")
        for buffer in config["buffers"]:
            saved = summary["exact"][str(n)]["buffers"][str(buffer)]
            for variant in VARIANTS:
                values = [row["buffers"][str(buffer)]["variants"][variant] for row in subset]
                metrics = saved["variants"][variant]
                for key in ("top_overlap", "selected_exact_reward_excess", "true_time_over_exact_reward_winner", "true_time_over_best_pool"):
                    nested_comparison(metrics[key], distribution([value[key] for value in values]), f"Aggregate/{key}")
                for key in ("spearman", "kendall", "selected_exact_reward_ratio", "pairwise_inversion_fraction"):
                    resolved = [value[key] for value in values if value[key] is not None]
                    require(metrics[f"{key}_resolved_count"] == len(resolved), "Resolved statistic count")
                    if resolved:
                        nested_comparison(metrics[key], distribution(resolved), f"Aggregate/{key}")
                    else:
                        require(metrics[key] is None, "Unresolved statistic stays null")
                close(metrics["within_five_percent_exact_reward_fraction"],
                      np.mean([value["within_five_percent_exact_reward"] for value in values]), "Near-best reward fraction")
            primary = [row["buffers"][str(buffer)]["variants"]["deployable"] for row in subset]
            threshold = config["gates"]
            conditions = {"mean_spearman": all(v["spearman"] is not None for v in primary) and np.mean([v["spearman"] for v in primary]) >= threshold["mean_spearman_min"],
                          "mean_top_overlap": np.mean([v["top_overlap"] for v in primary]) >= threshold["mean_top_overlap_min"],
                          "mean_true_time_ratio": np.mean([v["true_time_over_exact_reward_winner"] for v in primary]) <= threshold["mean_true_time_ratio_max"],
                          "worst_true_time_ratio": max(v["true_time_over_exact_reward_winner"] for v in primary) <= threshold["worst_true_time_ratio_max"]}
            conditions = {name: bool(value) for name, value in conditions.items()}
            require(saved["gate_conditions"] == conditions and saved["all_gates_pass"] == all(conditions.values()), "Predeclared empirical gates")
            close(saved["mean_full_chain_observable_fraction"],
                  np.mean([row["buffers"][str(buffer)]["costs"]["full_chain_observable_fraction"] for row in subset]),
                  "Mean full-chain observable fraction")
            gates[f"n{n}_b{buffer}"] = all(conditions.values())
    n4 = next(row for row in records if row["n"] == 4)
    n5 = next(row for row in records if row["n"] == 5)
    n6 = next(row for row in records if row["n"] == 6)
    replay4 = replay_n4(n4, all_arrays[n4["id"]], config)
    replay5 = replay_without_liouvillian(n5, all_arrays[n5["id"]], config,
                                        [n5["truth"]["exact_reward_winner_index"], n5["buffers"]["2"]["variants"]["deployable"]["selected_index"]])
    replay6 = replay_without_liouvillian(n6, all_arrays[n6["id"]], config,
                                        [n6["truth"]["exact_reward_winner_index"], n6["buffers"]["2"]["variants"]["deployable"]["selected_index"]])
    for name, expected in manifest["artifacts_sha256"].items():
        require(digest(folder / name) == expected, f"Artifact unchanged after audit: {name}")
    return {"status": "passed", "all_checks_passed": True, "records": len(records),
            "artifact_hashes_checked": len(manifest["artifacts_sha256"]),
            "source_hashes_checked": len(manifest["source_fingerprints"]),
            "variant_rank_metric_sets_recomputed": metric_count,
            "max_reward_recomputation_absolute_error": max_reward_error,
            "all_feature_error_decompositions_recomputed": True,
            "all_aggregate_distributions_and_empirical_gates_recomputed": True,
            "per_site_clock_and_all_patch_intervals_verified": True,
            "empirical_gate_results": gates, "n4_physical_replay": replay4,
            "n5_physical_replay": replay5, "n6_physical_replay": replay6,
            "manifest_sha256": digest(folder / "manifest.json"), "audit_source_sha256": digest(__file__),
            "wall_seconds": time.perf_counter() - started,
            "scope": "Independent post-run consistency and representative numerical replay only. No frozen outputs or choices altered. Gates remain empirical and finite-pool references are not global optima. Long-chain accuracy and global convergence remain unverified."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "results/patch_study_v1")
    args = parser.parse_args()
    folder = args.run.resolve()
    output = folder / "independent_audit.json"
    if output.exists():
        raise FileExistsError("Refusing to replace an existing audit")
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
