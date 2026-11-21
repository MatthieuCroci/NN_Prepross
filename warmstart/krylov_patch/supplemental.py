"""Two n8 full-state reference checks, without a dense Liouvillian spectrum.

Endpoint ranks use full-system numerical Krylov evolution. Independent direct
GKLS trajectories are evaluated only for frozen reward winners and the field
baseline. There is deliberately no best-of-pool hitting-time reference.
"""
from __future__ import annotations
import os
for _thread_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_thread_var] = "1"
import argparse
import json
from pathlib import Path
import time
import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import kendalltau, qmc, spearmanr
from ..physics import product_density
from ..patch_study.benchmark import canonical_hash, make_candidates, sha, write_json, _distribution
from .backend import DynamicsEvaluator, build_problem, thermal_targets

ROOT = Path(__file__).resolve().parents[2]
SOURCE_NAMES = ("warmstart/krylov_patch/supplemental.py", "warmstart/krylov_patch/backend.py",
                "warmstart/patch_study/benchmark.py", "warmstart/patch_study/backend.py",
                "warmstart/physics.py", "warmstart/teacher.py")


def source_hashes():
    return {name: sha(ROOT / name) for name in SOURCE_NAMES}


def make_design(config):
    if (config["n"] != 8 or config["count"] != 2 or config["beta"] != .75 or config["tau"] != 4.
            or config["epsilon"] != .01 or config["methods"] != [[2, 2], [2, 4], [3, 3], [3, 4]]
            or config["exact_target_diagnostics"] != [2, 3]):
        raise ValueError("Unsupported fixed supplemental protocol")
    fields = qmc.scale(qmc.LatinHypercube(9, seed=config["seed"]).random(2),
                       [.2] + [.1] * 8, [1.] + [.3] * 8)
    return [{"id": f"n08_h{index:03d}", "seed": config["seed"] + 1000 + index,
             "parameters": {"hx": float(field[0]), "hz_sites": field[1:].tolist(), "beta": config["beta"]}}
            for index, field in enumerate(fields)]


def ranking_metrics(reference, scores, config):
    reference, scores = np.asarray(reference, float), np.asarray(scores, float)
    if (reference.shape != scores.shape or reference.ndim != 1 or len(reference) != 128
            or not np.isfinite(reference).all() or not np.isfinite(scores).all()):
        raise ValueError("Require 128 aligned finite reference/patch rewards")
    a, b = np.argsort(reference, kind="stable"), np.argsort(scores, kind="stable")
    selected, best = int(b[0]), int(a[0])
    i, j = np.triu_indices(128, 1)
    dr, ds = reference[i] - reference[j], scores[i] - scores[j]
    ar, rr = config["numerics"]["reward_abs_tie"], config["numerics"]["reward_rel_tie"]
    er = np.abs(dr) > ar + rr * np.maximum(np.abs(reference[i]), np.abs(reference[j]))
    es = np.abs(ds) > ar + rr * np.maximum(np.abs(scores[i]), np.abs(scores[j]))
    comparable = er & es
    nonconstant = bool(np.ptp(reference) > 0 and np.ptp(scores) > 0)
    excess = float(reference[selected] - reference[best])
    eta = float(np.max(np.abs(reference - scores)))
    if excess > 2 * eta + ar + rr * max(float(reference.max()), float(scores.max())):
        raise ArithmeticError("Finite-pool 2eta inequality failed")
    return {"selected_index": selected, "full_reward_winner_index": best,
            "spearman": float(spearmanr(reference, scores).statistic) if nonconstant else None,
            "kendall": float(kendalltau(reference, scores).statistic) if nonconstant else None,
            "top13_overlap": len(set(a[:13]) & set(b[:13])) / 13,
            "pairwise_inversion_fraction": float(np.mean(np.sign(dr[comparable]) != np.sign(ds[comparable]))) if comparable.any() else None,
            "selected_full_reward_excess": excess,
            "selected_full_reward_ratio": float(reference[selected] / reference[best]) if reference[best] > 1e-14 else None,
            "within_five_percent_full_reward": bool(excess <= .05 * reference[best] + ar),
            "reward_max_abs_error_eta_pool": eta, "finite_pool_2eta_bound_valid": True}


def physical_moments(rho, specs, n):
    """Independent computational-basis Pauli action, avoiding stored operators."""
    columns = np.arange(2 ** n, dtype=np.int64)
    values = []
    for spec in specs:
        rows = columns.copy()
        phase = np.ones(len(columns), complex)
        for site, axis in spec:
            bit = (columns >> (n - 1 - site)) & 1
            if axis in ("x", "y"):
                rows ^= 1 << (n - 1 - site)
            if axis == "y":
                phase *= 1j * (1 - 2 * bit)
            elif axis == "z":
                phase *= 1 - 2 * bit
        value = np.sum(phase * rho[columns, rows])
        if abs(value.imag) > 1e-8:
            raise ArithmeticError("Direct moment expectation is not real")
        values.append(float(value.real))
    return np.asarray(values)


def direct_trajectory(problem, theta, specs, config):
    """DOP853 on real d×d states, not on a d²×d² Liouvillian matrix."""
    started = time.perf_counter()
    n, d = problem.n, 2 ** problem.n
    rho = product_density(np.column_stack((theta, np.zeros(n))))
    energy_rho = problem.energy_vectors.T @ rho @ problem.energy_vectors
    if np.any(energy_rho.imag):
        raise ArithmeticError("Real Ry preparation acquired an unexpected imaginary component")
    initial = energy_rho.real.reshape(-1)
    target = np.diag(problem.gibbs_eigenvalues)
    def distance(vector):
        residual = vector.reshape(d, d) - target
        return float(np.abs(np.linalg.eigvalsh((residual + residual.T) / 2)).sum() / 2)
    def action(_elapsed, vector):
        return problem.liouvillian_action(vector.reshape(d, d)).reshape(-1)
    def crossing(_elapsed, vector):
        return distance(vector) - config["epsilon"]
    crossing.direction = -1
    crossing.terminal = False
    if distance(initial) <= config["epsilon"]:
        raise ArithmeticError("Unexpected already-mixed pure initial state")
    settings = config["ode"]
    calls, segments = 0, []
    first = solve_ivp(action, (0., config["tau"]), initial, method="DOP853", events=crossing,
                      rtol=settings["rtol"], atol=settings["atol"])
    if not first.success:
        raise ArithmeticError(first.message)
    calls += first.nfev
    endpoint = first.y[:, -1].copy()
    segments.append({"from": 0., "to": config["tau"], "nfev": first.nfev})
    hit_time = float(first.t_events[0][0]) if len(first.t_events[0]) else None
    hit_state = first.y_events[0][0].copy() if hit_time is not None else None
    elapsed, current = config["tau"], endpoint
    crossing.terminal = True
    while hit_time is None and elapsed < settings["maximum_time"]:
        upper = min(2 * elapsed, settings["maximum_time"])
        solved = solve_ivp(action, (elapsed, upper), current, method="DOP853", events=crossing,
                           rtol=settings["rtol"], atol=settings["atol"])
        if not solved.success:
            raise ArithmeticError(solved.message)
        calls += solved.nfev
        segments.append({"from": elapsed, "to": float(solved.t[-1]), "nfev": solved.nfev})
        if len(solved.t_events[0]):
            hit_time, hit_state = float(solved.t_events[0][0]), solved.y_events[0][0].copy()
        elapsed, current = float(solved.t[-1]), solved.y[:, -1]
    if hit_time is None:
        raise ArithmeticError("Direct trajectory did not reach epsilon before the fixed time cap")
    checked = [endpoint.reshape(d, d), hit_state.reshape(d, d)]
    trace_error = max(abs(float(np.trace(state)) - 1.) for state in checked)
    hermiticity_error = max(float(np.linalg.norm(state - state.T)) for state in checked)
    minimum_eigenvalue = min(float(np.linalg.eigvalsh((state + state.T) / 2).min()) for state in checked)
    residual = abs(distance(hit_state) - config["epsilon"])
    if max(trace_error, hermiticity_error, residual, -minimum_eigenvalue) > settings["verification_atol"]:
        raise ArithmeticError("Direct trajectory normalization/positivity/crossing check failed")
    physical = problem.energy_vectors @ checked[0] @ problem.energy_vectors.T
    moments = physical_moments(physical, specs, n)
    return {"hitting_time": hit_time, "nfev": calls, "segments": segments, "trace_error": trace_error,
            "hermiticity_error": hermiticity_error, "minimum_eigenvalue": minimum_eigenvalue,
            "crossing_residual": residual, "wall_seconds": time.perf_counter() - started,
            "all_checks_valid": True, "endpoint_moments": moments}


def evaluate_case(design, config, folder):
    started = time.perf_counter()
    parameters = design["parameters"]
    candidates = make_candidates(parameters, design["seed"])
    theta = candidates["theta"]
    arrays = {"theta": theta, "candidate_labels": candidates["labels"]}
    cache = {}
    def factory(first, last):
        if (first, last) not in cache:
            cache[first, last] = build_problem(parameters["hx"], parameters["hz_sites"][first:last + 1], parameters["beta"], max_sites=8)
        return cache[first, last]
    full = DynamicsEvaluator(**parameters, buffer=None, tau=config["tau"], krylov_options=config["krylov"], problem_factory=factory)
    arrays["full_features"] = full.expectations_batch(theta)
    arrays["full_target"] = full.target
    arrays["full_reward"] = np.mean((arrays["full_features"] - full.target) ** 2, axis=1)
    record = {**design, "n": 8, "candidate_metadata": candidates["metadata"], "full_costs": full.diagnostics(),
              "dynamics": {}, "thermal": {}, "methods": {}, "reference_kind": "full_chain_numerical_Krylov_endpoint",
              "best_pool_hitting_time_available": False, "full_liouvillian_constructed": False}
    for bd in (2, 3):
        evaluator = DynamicsEvaluator(**parameters, buffer=bd, tau=config["tau"], krylov_options=config["krylov"], problem_factory=factory)
        arrays[f"features_d{bd}"] = evaluator.expectations_batch(theta)
        record["dynamics"][str(bd)] = evaluator.diagnostics()
    for bt in (2, 3, 4):
        target = thermal_targets(**parameters, buffer=bt)
        arrays[f"target_t{bt}"] = target.target
        record["thermal"][str(bt)] = target.diagnostics()
    selected = {"full_reference": int(np.argmin(arrays["full_reward"])), "field_aligned": 3}
    for bd, bt in config["methods"]:
        name = f"d{bd}_t{bt}"
        reward = np.mean((arrays[f"features_d{bd}"] - arrays[f"target_t{bt}"]) ** 2, axis=1)
        arrays[f"reward_{name}"] = reward
        metrics = ranking_metrics(arrays["full_reward"], reward, config)
        selected[name] = metrics["selected_index"]
        record["methods"][name] = {"dynamics_buffer": bd, "thermal_buffer": bt, "ranking": metrics,
                                    "deployable": True}
    for bd in config["exact_target_diagnostics"]:
        name = f"d{bd}_full_thermal_oracle"
        reward = np.mean((arrays[f"features_d{bd}"] - full.target) ** 2, axis=1)
        arrays[f"reward_{name}"] = reward
        metrics = ranking_metrics(arrays["full_reward"], reward, config)
        selected[name] = metrics["selected_index"]
        record["methods"][name] = {"dynamics_buffer": bd, "thermal_buffer": None, "ranking": metrics,
                                    "deployable": False, "diagnostic": "full_chain_thermal_target_oracle"}
    selection = {"id": design["id"], "selected_indices": selected,
                 "frozen_before_any_direct_trajectory": True,
                 "full_reward_sha256": canonical_hash(arrays["full_reward"].tolist())}
    write_json(folder / f"{design['id']}.selection.json", selection)
    selection_hash = sha(folder / f"{design['id']}.selection.json")
    trajectories, indices, times, endpoints = {}, [], [], []
    for index in sorted(set(selected.values())):
        print(f"  {design['id']}: direct trajectory candidate {index}", flush=True)
        result = direct_trajectory(cache[0, 7], theta[index], full.specs, config)
        endpoint = result.pop("endpoint_moments")
        difference = float(np.max(np.abs(endpoint - arrays["full_features"][index])))
        if difference > config["ode"]["endpoint_agreement_atol"]:
            raise ArithmeticError(f"Direct trajectory / full Krylov endpoint mismatch: {difference}")
        result["endpoint_krylov_max_abs_error"] = difference
        trajectories[str(index)] = result
        indices.append(index); times.append(result["hitting_time"]); endpoints.append(endpoint)
    arrays.update(true_candidate_indices=np.asarray(indices), true_times_selected=np.asarray(times),
                  direct_endpoint_features=np.asarray(endpoints))
    reference_time = trajectories[str(selected["full_reference"])]["hitting_time"]
    field_time = trajectories["3"]["hitting_time"]
    for name in record["methods"]:
        value = trajectories[str(selected[name])]["hitting_time"]
        record["methods"][name].update(selected_true_time=value, true_time_over_full_reward_winner=value / reference_time,
                                       true_time_over_field_aligned=value / field_time)
    if sha(folder / f"{design['id']}.selection.json") != selection_hash:
        raise RuntimeError("Frozen selection changed during trajectory validation")
    record.update(selection=selection, selection_sha256=selection_hash, trajectories=trajectories,
                  full_reward_winner_true_time=reference_time, field_aligned_true_time=field_time,
                  all_checks_valid=True, no_nn_trained=True, global_optimum_certified=False,
                  wall_seconds=time.perf_counter() - started)
    np.savez_compressed(folder / f"{design['id']}.npz", **arrays)
    write_json(folder / f"{design['id']}.json", record)
    return record


def evaluate_scaling(config, folder):
    """Paired n20 d3/t4 cost measurement; no full-chain reference or truth."""
    started = time.perf_counter()
    settings = config["scaling_case"]
    main_folder = ROOT / settings["main_results"]
    manifest = json.loads((main_folder / "manifest.json").read_text())
    if manifest["status"] != "completed":
        raise ValueError("Paired scaling requires the completed frozen main study")
    names = [f"records/{settings['main_case_id']}.json", f"records/{settings['main_case_id']}.npz"]
    for name in names:
        if sha(main_folder / name) != manifest["artifacts_sha256"][name]:
            raise ValueError("Paired main-study artifact hash mismatch")
    main_record = json.loads((main_folder / names[0]).read_text())
    with np.load(main_folder / names[1], allow_pickle=False) as stored:
        theta, labels = stored["theta"].copy(), stored["candidate_labels"].copy()
    if main_record["n"] != 20 or theta.shape != (128, 20):
        raise ValueError("Expected exactly the declared n20 paired candidate pool")
    parameters = main_record["parameters"]
    # No external factory: intermediate local problems are not retained.
    evaluator = DynamicsEvaluator(**parameters, buffer=3, tau=config["tau"], krylov_options=config["krylov"])
    features = evaluator.expectations_batch(theta)
    target = thermal_targets(**parameters, buffer=4)
    record = {"id": "n20_d3_t4_cost", "n": 20, "parameters": parameters, "scope": "scaling_only",
              "dynamics_buffer": 3, "thermal_buffer": 4, "dynamics": evaluator.diagnostics(),
              "thermal": target.diagnostics(), "exact_reference_available": False, "accuracy_claim": False,
              "best_pool_hitting_time_available": False, "no_direct_trajectories": True,
              "paired_main_d2_dynamics": main_record["dynamics"]["2"]["costs"],
              "paired_main_t4_thermal": main_record["thermal"]["4"]["costs"],
              "provenance": {"main_results": settings["main_results"], "main_case_id": settings["main_case_id"],
                             "main_manifest_sha256": sha(main_folder / "manifest.json"),
                             "artifacts_sha256": {name: manifest["artifacts_sha256"][name] for name in names}},
              "wall_seconds": time.perf_counter() - started}
    np.savez_compressed(folder / "n20_d3_t4_cost.npz", theta=theta, candidate_labels=labels,
                        features=features, target=target.target, reward=np.mean((features - target.target) ** 2, axis=1))
    write_json(folder / "n20_d3_t4_cost.json", record)
    return record


def run(config_path):
    config_path = Path(config_path)
    config = json.loads(config_path.read_text())
    design = make_design(config)
    output = ROOT / config["output_directory"]
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing nonempty output {output}")
    output.mkdir(parents=True, exist_ok=True)
    folder = output / "records"; folder.mkdir()
    sources = source_hashes()
    write_json(output / "config.json", config)
    write_json(output / "design.json", design)
    manifest = {"status": "running", "config_sha256": canonical_hash(config), "design_sha256": canonical_hash(design),
                "source_fingerprints": sources, "best_pool_hitting_time_available": False,
                "no_nn_trained": True, "selection_uses_direct_trajectories": False}
    write_json(output / "manifest.json", manifest)
    started, records = time.perf_counter(), []
    for item in design:
        print(f"Starting supplemental {item['id']}", flush=True)
        records.append(evaluate_case(item, config, folder))
        print(f"Completed {item['id']} in {records[-1]['wall_seconds']:.2f}s", flush=True)
    print("Starting paired n20 d3/t4 cost-only measurement", flush=True)
    scaling = evaluate_scaling(config, folder)
    summary = {"record_count": len(records), "methods": {}, "all_checks_valid": True,
               "best_pool_hitting_time_available": False, "reference_kind": "full_chain_numerical_Krylov_endpoint",
               "wall_seconds": time.perf_counter() - started, "scaling": scaling,
               "no_nn_trained": True, "global_optimum_certified": False}
    for name, method in records[0]["methods"].items():
        summary["methods"][name] = {"true_time_over_full_reward_winner": _distribution([r["methods"][name]["true_time_over_full_reward_winner"] for r in records]),
                                     "spearman": _distribution([r["methods"][name]["ranking"]["spearman"] for r in records]),
                                     "top13_overlap": _distribution([r["methods"][name]["ranking"]["top13_overlap"] for r in records]),
                                     "deployable": method["deployable"]}
    write_json(output / "summary.json", summary)
    if source_hashes() != sources or canonical_hash(json.loads(config_path.read_text())) != canonical_hash(config):
        raise RuntimeError("Frozen supplemental sources/config changed")
    manifest.update(status="completed", artifacts_sha256={str(p.relative_to(output)): sha(p) for p in sorted(output.rglob("*"))
                                                         if p.is_file() and p.name != "manifest.json"})
    write_json(output / "manifest.json", manifest)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs/krylov_patch_n8_v1.json"))
    run(parser.parse_args().config)
