"""Reproducible supervised training with physical validation; no final test run.

From the project root:
    python3 -m warmstart.edge_bulk.train --config configs/edge_bulk_n4_v1.json

The training objective is periodic angle imitation. Checkpoint selection uses
actual convergence time on validation, and never evaluates the final test set.
"""

import argparse
import hashlib
import json
import platform
from pathlib import Path
import random
import shutil
import time

import numpy as np
import scipy
import torch

from .data import audit_dataset, load_split
from .controls import PhysicalEvaluator
from .model import ARCHITECTURE, EdgeBulkMLP, _validate_layers, circular_loss, load_model, predict_angles

ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def validate_config(config):
    if type(config.get("schema_version")) is not int or config["schema_version"] != 1:
        raise ValueError("Only schema_version 1 is supported")
    architecture = config.get("architecture")
    if (not isinstance(architecture, dict) or set(architecture) != set(ARCHITECTURE)
            or architecture.get("hidden_activation") != "tanh"
            or architecture.get("dtype") != "float64"):
        raise ValueError("Only a float64 tanh architecture is supported")
    _validate_layers(architecture["layers"])
    control = config.get("control", {})
    if (control.get("ansatz") != "edge_bulk_Ry_n4"
            or control.get("output_names") != ["theta_edge", "theta_bulk"]
            or control.get("output_dimension") != 2
            or control.get("site_angle_indices") != [0, 1, 1, 0]
            or config.get("physics", {}).get("training_n") != 4):
        raise ValueError("Only the four-qubit [edge, bulk, bulk, edge] control is supported")
    settings = config["training"]
    required = {"optimizer": "Adam", "loss": "mean_1_minus_cos_predicted_minus_teacher_angle",
                "deterministic_algorithms": True, "weight_decay": 0}
    for key, expected in required.items():
        if settings.get(key) != expected:
            raise ValueError(f"Unsupported training convention: {key}")
    for key in ["batch_size", "epochs", "validation_every_epochs", "cpu_threads"]:
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if (isinstance(settings["learning_rate"], bool)
            or not np.isfinite(settings["learning_rate"]) or settings["learning_rate"] <= 0):
        raise ValueError("learning_rate must be finite and positive")
    seeds = settings["seeds"]
    if (not isinstance(seeds, list) or not seeds
            or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("seeds must be distinct integers in [0,2**32)")
    expected_selection = {
        "metric": "validation_mean_time_ratio", "direction": "minimize",
        "tie_rule": "keep_earliest_checkpoint_then_first_seed", "use_test_split": False}
    if config["selection"] != expected_selection:
        raise ValueError("This trainer selects by validation mean time ratio only")


def angle_metrics(prediction, target):
    prediction, target = np.asarray(prediction), np.asarray(target)
    if (prediction.shape != target.shape or prediction.ndim != 2
            or prediction.shape[1] != 2 or not len(prediction)
            or not np.isfinite(prediction).all() or not np.isfinite(target).all()):
        raise ValueError("Angle metrics require aligned finite arrays of shape (N, 2)")
    error = np.arctan2(np.sin(prediction - target), np.cos(prediction - target))
    return {"circular_loss": float(np.mean(2 * np.sin(error / 2) ** 2)),
            "mae_radians": float(np.mean(np.abs(error))),
            "max_error_radians": float(np.max(np.abs(error)))}


def fit_seed(seed, training, validation, bounds, settings, evaluator, folder, provenance,
             architecture=None, control_spec=None, physics_config=None):
    """Fit one random initialization. Only the supplied train/validation arrays are used."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    architecture = ARCHITECTURE if architecture is None else architecture
    model = EdgeBulkMLP(bounds, layers=architecture["layers"])
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"],
                                 weight_decay=settings["weight_decay"])
    x = torch.as_tensor(training["features"], dtype=torch.float64)
    y = torch.as_tensor(training["theta"], dtype=torch.float64)
    history = []
    best_score = float("inf")
    best_epoch = None
    training_seconds = 0.0
    validation_seconds = 0.0
    started = time.perf_counter()

    def checkpoint(epoch, row):
        return {
            "schema_version": 1, "architecture": model.architecture,
            "control_spec": control_spec, "physics_config": physics_config,
            "input_bounds": bounds, "model_state_dict": model.state_dict(),
            "seed": int(seed), "epoch": int(epoch), "metrics": row,
            "provenance": provenance, "training_settings": settings,
            "selection_metric": "validation_mean_time_ratio", "test_evaluated": False,
        }

    for epoch in range(settings["epochs"] + 1):
        if epoch:
            step_start = time.perf_counter()
            model.train()
            order = torch.randperm(len(x), generator=generator)
            for batch in order.split(settings["batch_size"]):
                optimizer.zero_grad(set_to_none=True)
                loss = circular_loss(model(x[batch]), y[batch])
                if not torch.isfinite(loss):
                    raise ArithmeticError("Nonfinite training loss")
                loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all()
                       for p in model.parameters()):
                    raise ArithmeticError("Nonfinite model gradient")
                optimizer.step()
            training_seconds += time.perf_counter() - step_start

        if epoch % settings["validation_every_epochs"] and epoch != settings["epochs"]:
            continue
        check_start = time.perf_counter()
        train_angles = predict_angles(model, training["features"])
        validation_angles = predict_angles(model, validation["features"])
        measured = evaluator.evaluate(validation_angles)
        score = measured["summary"]["mean_ratio"]
        if not np.isfinite(score):
            raise ArithmeticError("Nonfinite physical validation score")
        row = {"epoch": epoch,
               "training_angles": angle_metrics(train_angles, training["theta"]),
               "validation_angles": angle_metrics(validation_angles, validation["theta"]),
               "validation_time": measured["summary"]}
        history.append(row)
        if score < best_score:
            best_score, best_epoch = score, epoch
            torch.save(checkpoint(epoch, row), folder / "best.pt")
        validation_seconds += time.perf_counter() - check_start
        write_json(folder / "history.json", history)
        if epoch == 0 or epoch % 250 == 0 or epoch == settings["epochs"]:
            print(f"seed {seed}; epoch {epoch:4d}; "
                  f"train loss {row['training_angles']['circular_loss']:.3g}; "
                  f"validation time ratio mean {score:.5f}, "
                  f"p90 {measured['summary']['p90_ratio']:.5f}", flush=True)

    torch.save(checkpoint(settings["epochs"], history[-1]), folder / "last.pt")
    best_model, metadata = load_model(folder / "best.pt")
    predictions = predict_angles(best_model, validation["features"])
    best_validation = evaluator.evaluate(predictions)
    # Reloaded weights must reproduce the score used for selection.
    if not np.isclose(best_validation["summary"]["mean_ratio"], best_score,
                      rtol=1e-12, atol=1e-12):
        raise ArithmeticError("Reloaded checkpoint does not reproduce validation score")
    shared_reference = {}
    if "shared_time" in validation:
        shared_reference["shared_time"] = validation["shared_time"]
    np.savez_compressed(folder / "validation_predictions.npz",
                        id=validation["id"], group_id=validation["group_id"],
                        features=validation["features"], theta_predicted=predictions,
                        theta_teacher=validation["theta"],
                        time_predicted=np.array(best_validation["times"]),
                        time_teacher=validation["teacher_time"],
                        time_ratio=np.array(best_validation["ratios"]), **shared_reference)
    result = {
        "seed": int(seed), "best_epoch": int(best_epoch),
        "parameter_count": sum(p.numel() for p in best_model.parameters()),
        "best_validation_time": best_validation["summary"],
        "best_validation_angles": angle_metrics(predictions, validation["theta"]),
        "initial_validation_time": history[0]["validation_time"],
        "last_validation_time": history[-1]["validation_time"],
        "training_update_seconds": training_seconds,
        "validation_check_seconds": validation_seconds,
        "wall_seconds": time.perf_counter() - started,
        "best_checkpoint": str(folder / "best.pt"), "test_evaluated": False,
    }
    write_json(folder / "summary.json", result)
    return result


def run(config_path):
    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text())
    validate_config(config)
    settings = config["training"]
    torch.set_num_threads(settings["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    dataset = (ROOT / config["dataset"]).resolve()
    folder = (ROOT / config["output_directory"]).resolve()
    if not folder.is_relative_to(ROOT / "runs"):
        raise ValueError("Training output must be a new directory under this project's runs/")
    if folder.exists():
        raise FileExistsError(f"Run already exists: {folder}; choose a new run version")
    audit = audit_dataset(dataset)  # All-split integrity checks, never test performance.
    manifest_path = dataset / "manifest.json"
    dataset_manifest_hash = sha256(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    canonical_config_hash = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    expected_dataset_hash = config.get("expected_dataset_config_sha256", canonical_config_hash)
    if manifest["config_sha256"] != expected_dataset_hash:
        raise ValueError("Unexpected dataset configuration")
    for key in ("input_bounds", "physics", "control"):
        if config[key] != manifest["config"][key]:
            raise ValueError(f"Training {key} does not match the frozen dataset")
    for name, expected in manifest["source_fingerprints"].items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f"Frozen teacher source has changed: {name}")
    training = load_split(dataset, "train")
    validation = load_split(dataset, "validation")
    # There is deliberately no call loading final-test features for prediction.
    bounds = manifest["config"]["input_bounds"]
    physics = manifest["config"]["physics"]
    control_spec = manifest["config"]["control"]
    source_names = set(manifest["source_fingerprints"]) | {
        "warmstart/physics.py", "warmstart/edge_bulk/controls.py",
        "warmstart/edge_bulk/data.py", "warmstart/edge_bulk/teacher.py",
        "warmstart/edge_bulk/model.py",
        "warmstart/edge_bulk/train.py"}
    provenance = {
        "dataset_config_sha256": manifest["config_sha256"],
        "dataset_manifest_sha256": dataset_manifest_hash,
        "training_config_sha256": sha256(config_path),
        "physics_config": physics, "control_spec": control_spec,
        "source_fingerprints": {name: sha256(ROOT / name) for name in sorted(source_names)},
    }
    environment = {"python": platform.python_version(), "torch": str(torch.__version__),
                   "numpy": np.__version__, "scipy": scipy.__version__, "device": "cpu",
                   "dtype": "float64", "torch_threads": torch.get_num_threads()}
    folder.mkdir(parents=True)
    write_json(folder / "config.json", config)
    run_manifest = {
        "schema_version": 1, "study_date": "2026-11-13", "status": "training",
        "experiment": config["experiment"], "environment": environment,
        "provenance": provenance, "dataset_audit": audit,
        "fit_count": len(training["theta"]), "validation_count": len(validation["theta"]),
        "validation_field_groups": len(set(validation["group_id"])),
        "test_evaluated": False,
        "test_access": "Dataset integrity audit only; no test predictions or performance",
    }
    write_json(folder / "manifest.json", run_manifest)
    started = time.perf_counter()
    try:
        evaluator = PhysicalEvaluator(validation["features"], validation["teacher_time"], physics)
        seeds = []
        for seed in settings["seeds"]:
            seeds.append(fit_seed(seed, training, validation, bounds, settings,
                                  evaluator, folder / f"seed_{seed}", provenance,
                                  architecture=config["architecture"], control_spec=control_spec,
                                  physics_config=physics))
        winner = min(seeds, key=lambda result: result["best_validation_time"]["mean_ratio"])
        shutil.copyfile(winner["best_checkpoint"], folder / "best.pt")
        selected_model, metadata = load_model(folder / "best.pt")
        selected_angles = predict_angles(selected_model, validation["features"])
        physical_check = evaluator.verify_predictions(selected_angles)
        write_json(folder / "selected_validation_physics_check.json", physical_check)
        if not physical_check["valid"]:
            raise ArithmeticError("Selected model failed direct-generator validation")
        if sha256(manifest_path) != dataset_manifest_hash:
            raise RuntimeError("Dataset manifest changed during training")
        audit_dataset(dataset)  # Recheck actual artifact bytes after the run as well.
        for name, expected in provenance["source_fingerprints"].items():
            if sha256(ROOT / name) != expected:
                raise RuntimeError(f"Source changed during training: {name}")
        bounds_target = manifest["config"]["evaluation"]
        metrics = winner["best_validation_time"]
        summary = {
            "status": "trained_validation_selected_test_pending", "seeds": seeds,
            "selected_seed": winner["seed"], "selected_epoch": winner["best_epoch"],
            "selected_validation_time": metrics,
            "selected_validation_angles": winner["best_validation_angles"],
            "selected_checkpoint": str(folder / "best.pt"),
            "validation_targets": {
                "median_ratio_at_most": bounds_target["provisional_validation_median_target"],
                "p90_ratio_at_most": bounds_target["provisional_validation_p90_target"],
                "passed": bool(metrics["median_ratio"] <= bounds_target["provisional_validation_median_target"]
                               and metrics["p90_ratio"] <= bounds_target["provisional_validation_p90_target"])},
            "teacher_recheck_needed": bool(metrics["min_ratio"] < 1 - 1e-4),
            "physical_verification_passed": physical_check["valid"],
            "total_wall_seconds": time.perf_counter() - started,
            "test_evaluated": False,
            "interpretation": "Validation-selected teacher imitation only; final-test and comparator evaluation pending",
        }
        write_json(folder / "summary.json", summary)
        run_manifest.update(status=summary["status"], selected_seed=winner["seed"],
                            selected_epoch=winner["best_epoch"], total_wall_seconds=summary["total_wall_seconds"])
        run_manifest["artifacts_sha256"] = {
            str(path.relative_to(folder)): sha256(path)
            for path in sorted(folder.rglob("*"))
            if path.is_file() and path.name != "manifest.json"}
        write_json(folder / "manifest.json", run_manifest)
        print(f"TRAINED: selected seed {winner['seed']}, epoch {winner['best_epoch']}; "
              f"validation mean ratio {metrics['mean_ratio']:.6f}; test pending", flush=True)
        return summary
    except Exception as error:
        run_manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json(folder / "manifest.json", run_manifest)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/edge_bulk_n4_v1.json")
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
