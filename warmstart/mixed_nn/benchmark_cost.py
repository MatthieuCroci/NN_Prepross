"""Bounded single-thread cost pilot, before mixed-size training is designed.

Run with ``python -m warmstart.mixed_nn.benchmark_cost``. Three fresh instances,
twenty repeated gradients each, no labels, optimization, NN training, or global
convergence calculation. File loading is explicitly OS-cache-warm, not cold I/O.
"""
from __future__ import annotations

import os
for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                  "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_variable] = "1"

import argparse
import gc
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
from types import SimpleNamespace

import numpy as np
import scipy
import torch

from ..angle_study.objective import ProductAngleObjective
from ..krylov_patch.backend import DynamicsEvaluator, thermal_targets
from ..patch_nn.objective import CachedPatchReward

ROOT = Path(__file__).resolve().parents[2]
SOURCE_NAMES = ["warmstart/mixed_nn/benchmark_cost.py", "warmstart/mixed_nn/__init__.py",
                "warmstart/krylov_patch/backend.py", "warmstart/patch_study/backend.py",
                "warmstart/physics.py", "warmstart/angle_study/objective.py",
                "warmstart/patch_nn/objective.py"]
CONFIG = {"schema_version": 1, "seed": 2026111316, "sizes": [8, 12, 20],
          "instances_per_size": 1, "beta": .75, "J": 1., "tau": 4.,
          "input_bounds": {"hx": [.2, 1.], "hz_sites": [.1, .3]},
          "dynamics_buffer": 3, "thermal_buffer": 4,
          "rate_normalization": "per_site_xyz_over_sqrt3",
          "krylov": {"atol": 1e-9, "rtol": 1e-9, "max_basis": 80,
                     "min_basis": 4, "check_every": 2},
          "steady_repeats": 20, "warmup_repeats": 2,
          "finite_difference_n": 8, "finite_difference_step": 1e-6,
          "torch_n": 20, "field_reward_floor": 1e-12,
          "threads": 1, "no_nn_training": True, "no_actual_hitting_times": True,
          "scope": "Three timing examples, not dataset feasibility or reward accuracy certification"}


def _sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _timings(values):
    values = np.asarray(values, dtype=float)
    return {"count": len(values), "mean_seconds": float(values.mean()),
            "median_seconds": float(np.median(values)),
            "p90_seconds": float(np.quantile(values, .9)),
            "min_seconds": float(values.min()), "max_seconds": float(values.max()),
            "samples_seconds": values.tolist()}


def _repeated(function, points, warmup=2):
    for _ in range(warmup):
        function(points[0])
    elapsed = []
    for point in points:
        before = time.perf_counter()
        function(point)
        elapsed.append(time.perf_counter() - before)
    return _timings(elapsed)


def make_design(config=CONFIG):
    """Fresh independent uniform points; one point is not a Latin hypercube."""
    rng = np.random.default_rng(config["seed"])
    rows = []
    for n in config["sizes"]:
        rows.append({"id": f"cost_n{n:02d}_h000", "n": n, "role": "cost_pilot_exclude_from_production",
                     "parameters": {"hx": float(rng.uniform(.2, 1.)),
                                    "hz_sites": rng.uniform(.1, .3, n).tolist(),
                                    "beta": config["beta"], "J": config["J"]}})
    return rows


def _cache_measurements(objective, folder, theta):
    folder.mkdir(parents=True)
    geometry, paths = [], []
    before = time.perf_counter()
    for index, group in enumerate(objective.operator_groups):
        path = folder / f"operators_{index:03d}.npy"
        np.save(path, group["operators"], allow_pickle=False)
        paths.append(path)
        geometry.append({"interval": list(group["interval"]), "indices": group["indices"].tolist()})
    np.save(folder / "target.npy", objective.target, allow_pickle=False)
    _save(folder / "geometry.json", geometry)
    write_seconds = time.perf_counter() - before
    before = time.perf_counter()
    mapped = [np.load(path, mmap_mode="r", allow_pickle=False) for path in paths]
    target = np.load(folder / "target.npy", mmap_mode="r", allow_pickle=False)
    open_seconds = time.perf_counter() - before
    before = time.perf_counter()
    checksum = float(sum(np.sum(array, dtype=np.float64) for array in mapped) + target.sum())
    touch_seconds = time.perf_counter() - before
    before = time.perf_counter()
    copied = [np.array(array, copy=True) for array in mapped]
    copy_seconds = time.perf_counter() - before
    del copied
    # This supported constructor validates and copies the mapped real arrays;
    # it measures a realistic cache-to-resident-objective transition, not zero-copy.
    source = SimpleNamespace(n=objective.n, observable_count=objective.observable_count,
        operator_groups=[{"interval": entry["interval"], "indices": np.asarray(entry["indices"]),
                          "operators": array} for entry, array in zip(geometry, mapped)])
    before = time.perf_counter()
    restored = ProductAngleObjective(source, target)
    reconstruction_seconds = time.perf_counter() - before
    value, gradient = restored.value_and_grad(theta)
    expected_value, expected_gradient = objective.value_and_grad(theta)
    if value != expected_value or not np.array_equal(gradient, expected_gradient):
        raise ArithmeticError("Serialized real cache did not reproduce value and gradient exactly")
    result = {"npy_file_count": len(paths) + 1,
              "disk_bytes": sum(path.stat().st_size for path in folder.iterdir()),
              "operator_payload_bytes": sum(array.nbytes for array in mapped),
              "write_seconds": write_seconds, "mmap_header_open_seconds": open_seconds,
              "first_full_sum_seconds": touch_seconds, "full_resident_copy_seconds": copy_seconds,
              "validated_objective_reconstruction_seconds": reconstruction_seconds,
              "all_mappings_readonly": all(not array.flags.writeable for array in mapped),
              "cache_roundtrip_exact": True, "checksum": checksum,
              "io_regime": "OS-cache-warm after writing; mmap header open does not read all payload",
              "memory_scope": "Array/file payload only, not process RSS or peak allocation"}
    del restored, source, mapped, target
    return result


def _torch_measurements(objective, theta, points, field_reward):
    geometry = [{"interval": list(group["interval"]), "indices": group["indices"].tolist()}
                for group in objective.operator_groups]
    before = time.perf_counter()
    module = CachedPatchReward([group["operators"][None] for group in objective.operator_groups],
                               geometry, objective.target[None], np.array([field_reward]),
                               floor=CONFIG["field_reward_floor"], n=objective.n)
    construction = time.perf_counter() - before

    def query(point, normalized=False):
        angles = torch.tensor(point[None], dtype=torch.float64, requires_grad=True)
        values = module(angles) if normalized else module.raw_costs(angles)
        values.sum().backward()
        return float(values.detach()[0]), angles.grad.detach().numpy()[0].copy()

    value, gradient = query(theta)
    expected_value, expected_gradient = objective.value_and_grad(theta)
    error = float(np.max(np.abs(gradient - expected_gradient)))
    valid = bool(np.isclose(value, expected_value, rtol=1e-11, atol=1e-14)
                 and np.allclose(gradient, expected_gradient, rtol=1e-9, atol=1e-12))
    if not valid:
        raise ArithmeticError("Torch and analytic value/gradient disagree")
    normalized_value, normalized_gradient = query(theta, True)
    denominator = max(field_reward, CONFIG["field_reward_floor"])
    normalized_valid = bool(np.isclose(normalized_value, expected_value / denominator, rtol=1e-11, atol=1e-13)
        and np.allclose(normalized_gradient, expected_gradient / denominator, rtol=1e-9, atol=1e-11))
    if not normalized_valid:
        raise ArithmeticError("Normalized Torch and analytic gradient disagree")
    result = {"construction_seconds": construction, "diagnostics": module.diagnostics(),
              "raw_forward_backward": _repeated(query, points),
              "normalized_forward_backward": _repeated(lambda point: query(point, True), points),
              "raw_value_absolute_error": abs(value - expected_value),
              "raw_gradient_max_absolute_error": error, "raw_agreement_valid": valid,
              "normalized_agreement_valid": normalized_valid,
              "query_scope": "One instance, CPU float64; includes tensor creation, forward, backward, result extraction; no NN",
              "implementation_note": "Frozen CachedPatchReward uses index_select on each operator group, even for a single instance"}
    del module
    return result


def measure_case(row, folder):
    started = time.perf_counter()
    n, parameters = row["n"], row["parameters"]
    print(f"{row['id']}: building dynamics and thermal targets", flush=True)
    before = time.perf_counter()
    dynamics = DynamicsEvaluator(**parameters, buffer=CONFIG["dynamics_buffer"], tau=CONFIG["tau"],
                                 krylov_options=CONFIG["krylov"])
    dynamics_seconds = time.perf_counter() - before
    before = time.perf_counter()
    thermal = thermal_targets(**parameters, buffer=CONFIG["thermal_buffer"], specs=dynamics.specs)
    thermal_seconds = time.perf_counter() - before
    before = time.perf_counter()
    objective = ProductAngleObjective(dynamics, thermal.target)
    objective_seconds = time.perf_counter() - before
    diagnostics, thermal_diagnostics = dynamics.diagnostics(), thermal.diagnostics()
    if not diagnostics["all_krylov_converged"]:
        raise ArithmeticError("Unconverged Krylov calculation")
    del dynamics, thermal
    gc.collect()
    rng = np.random.default_rng(CONFIG["seed"] + n)
    field = np.arctan2(parameters["hx"], parameters["hz_sites"])
    theta = field + rng.normal(0., .15, n)
    points = theta + rng.normal(0., .02, (CONFIG["steady_repeats"], n))
    result = {**row, "dynamics": diagnostics, "thermal": thermal_diagnostics,
              "timings": {"dynamics_setup_seconds": dynamics_seconds,
                          "thermal_setup_seconds": thermal_seconds,
                          "real_objective_construction_seconds": objective_seconds},
              "theta": theta.tolist(), "field_reward": objective.value(field),
              "analytic_value_and_gradient": _repeated(objective.value_and_grad, points),
              "analytic_value_only": _repeated(objective.value, points)}
    if n == CONFIG["finite_difference_n"]:
        _, analytic = objective.value_and_grad(theta)
        step = CONFIG["finite_difference_step"]
        finite = np.asarray([(objective.value(theta + step * axis) - objective.value(theta - step * axis))
                             / (2 * step) for axis in np.eye(n)])
        valid = bool(np.allclose(analytic, finite, atol=2e-9, rtol=2e-5))
        result["finite_difference"] = {"step": step, "valid": valid,
            "max_absolute_error": float(np.max(np.abs(analytic - finite))),
            "relative_l2_error": float(np.linalg.norm(analytic - finite) / max(np.linalg.norm(analytic), 1e-15)),
            "analytic_gradient": analytic.tolist(), "finite_difference_gradient": finite.tolist()}
        if not valid:
            raise ArithmeticError("Analytic gradient failed finite-difference check")
    result["serialization"] = _cache_measurements(objective, folder / "cache" / row["id"], theta)
    if n == CONFIG["torch_n"]:
        result["torch"] = _torch_measurements(objective, theta, points, result["field_reward"])
    result["objective"] = objective.diagnostics()
    result["wall_seconds"] = time.perf_counter() - started
    _save(folder / "records" / f"{row['id']}.json", result)
    print(f"{row['id']}: setup={dynamics_seconds + thermal_seconds:.3f}s, "
          f"gradient={result['analytic_value_and_gradient']['median_seconds'] * 1e3:.3f}ms, "
          f"real cache={result['objective']['real_operator_array_bytes'] / 2**20:.3f}MiB", flush=True)
    return result


def run(output=None):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    folder = (Path(output) if output else ROOT / "results/mixed_nn_cost_v1").resolve()
    if folder.exists():
        raise FileExistsError(f"Refusing to overwrite {folder}")
    folder.mkdir(parents=True)
    sources = {name: _sha(ROOT / name) for name in SOURCE_NAMES}
    _save(folder / "config.json", CONFIG)
    design = make_design()
    _save(folder / "design.json", design)
    manifest = {"schema_version": 1, "status": "running", "source_fingerprints": sources,
                "config_sha256": _sha(folder / "config.json"), "design_sha256": _sha(folder / "design.json"),
                "versions": {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
                             "torch": torch.__version__, "platform": platform.platform()},
                "single_thread_environment": {key: os.environ[key] for key in (
                    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
                "scope": CONFIG["scope"], "new_nn_trained": False, "global_time_accuracy_evaluated": False}
    _save(folder / "manifest.json", manifest)
    started = time.perf_counter()
    rows = []
    for row in design:
        rows.append(measure_case(row, folder))
        gc.collect()
    if sources != {name: _sha(ROOT / name) for name in SOURCE_NAMES}:
        raise RuntimeError("Source changed during pilot")
    _save(folder / "summary.json", {"status": "completed", "wall_seconds": time.perf_counter() - started,
        "scope": CONFIG["scope"], "cases": [{"id": row["id"], "n": row["n"],
        "setup_seconds": sum(row["timings"].values()),
        "gradient_median_seconds": row["analytic_value_and_gradient"]["median_seconds"],
        "real_operator_bytes": row["objective"]["real_operator_array_bytes"],
        "mmap_open_seconds": row["serialization"]["mmap_header_open_seconds"],
        "resident_copy_seconds": row["serialization"]["full_resident_copy_seconds"],
        "validated_reconstruction_seconds": row["serialization"]["validated_objective_reconstruction_seconds"],
        "torch_raw_forward_backward_median_seconds": row.get("torch", {}).get("raw_forward_backward", {}).get("median_seconds")}
        for row in rows]})
    manifest.update(status="completed", artifacts_sha256={str(path.relative_to(folder)): _sha(path)
        for path in sorted(folder.rglob("*")) if path.is_file() and path.name != "manifest.json"})
    _save(folder / "manifest.json", manifest)
    print(f"Completed {folder}", flush=True)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output")
    run(parser.parse_args().output)
