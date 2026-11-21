"""Train or evaluate the classical Ising warm-start NN with finite patches."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .driver import IsingChain
from .learning import baseline_probabilities, optimize_teacher, patch_loss
from .model import ClassicalChainNN
from .patches import build_cache


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "results/classical_ising_nn_v1"
SIZES = (20, 50, 100)
BETA = 0.75
DESIGN_SEED = 20261117
TRAIN_SEED = 57031
TRAIN_BUFFER = 3
WIDE_BUFFER = 5
TIME = 4.0
LATE_TIME = 8.0
LOSS_FLOOR = 1e-12
SCORE_BASELINE = "gibbs"
METHODS = ("nn", "teacher", "gibbs", "field", "random", "all_up", "all_down")


@dataclass
class Example:
    identifier: str
    chain: IsingChain
    cache: object
    baselines: dict
    label: np.ndarray | None
    scale: float
    diagnostics: dict


def _write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _profile(n, split, index):
    # Split-specific independent streams. A held-out profile is never used for
    # weights, model selection, or reward calibration.
    split_index = {"train": 0, "validation": 1, "test": 2, "pilot": 3}[split]
    rng = np.random.default_rng(np.random.SeedSequence([DESIGN_SEED, split_index, n, index]))
    return IsingChain(rng.uniform(0.7, 1.3, n - 1), rng.uniform(0.1, 0.3, n), BETA)


def _settings(args):
    return {
        "sizes": list(SIZES), "beta": BETA, "coupling_range": [0.7, 1.3],
        "field_range": [0.1, 0.3], "design_seed": DESIGN_SEED, "training_seed": TRAIN_SEED,
        "training_per_size": args.train_count, "validation_per_size": args.validation_count,
        "test_per_size": args.test_count, "wider_per_size": min(args.wide_count, args.test_count),
        "teacher_maxiter": args.teacher_budget, "teacher_maxfun": args.teacher_budget,
        "supervised_epochs": args.supervised_epochs, "physics_epochs": args.physics_epochs,
        "batch_size": 8, "supervised_learning_rate": 0.003, "physics_learning_rate": 0.001,
        "training_buffer": TRAIN_BUFFER, "wider_buffer": WIDE_BUFFER,
        "training_time": TIME, "late_test_time": LATE_TIME,
        "wider_subset": "First test indices at each size, fixed before training",
        "thermal_target": "Exact full-chain transfer recursion for single and pair means",
        "training_score": "Mean squared observable error at time 4 divided by Gibbs-product patch MSE",
        "sampling": "Independent product probabilities evaluated analytically on patches",
        "source_sha256": {name: _digest(Path(__file__).with_name(name)) for name in
                          ("nn_experiment.py", "driver.py", "patches.py", "learning.py", "model.py")},
    }


def _make_examples(n, split, count, settings, labels):
    examples = []
    for index in range(count):
        chain = _profile(n, split, index)
        started = perf_counter()
        cache = build_cache(chain, TRAIN_BUFFER, [TIME])
        setup = perf_counter() - started
        baselines = baseline_probabilities(chain)
        scale = max(LOSS_FLOOR, cache.loss(baselines[SCORE_BASELINE]))
        diagnostics = {"setup_seconds": setup, "gibbs_product_mse": scale}
        label = None
        if labels:
            teacher = optimize_teacher(cache, baselines, seed=300000 + 1000 * n + index,
                                       maxiter=settings["teacher_maxiter"], maxfun=settings["teacher_maxfun"])
            label = np.asarray(teacher.probabilities, dtype=float)
            diagnostics.update(teacher_mse=float(teacher.loss), teacher_seconds=float(teacher.seconds),
                               teacher_evaluations=int(teacher.evaluations))
            if teacher.loss > min(cache.loss(p) for p in baselines.values()) + 1e-12:
                raise ArithmeticError("Teacher did not retain its best starting point")
        examples.append(Example(f"{split}_n{n}_{index:03d}", chain, cache, baselines, label, scale, diagnostics))
        if (index + 1) % 16 == 0 or index + 1 == count:
            print(f"n={n} {split}: {index+1}/{count} prepared", flush=True)
    return examples


def _arrays(examples):
    fields = torch.tensor(np.stack([ex.chain.fields for ex in examples]), dtype=torch.float64)
    bonds = torch.tensor(np.stack([ex.chain.couplings for ex in examples]), dtype=torch.float64)
    return fields, bonds


def _score(model, groups):
    by_size = {}
    model.eval()
    with torch.inference_mode():
        for n, examples in groups.items():
            predictions = model(*_arrays(examples)).numpy()
            by_size[n] = float(np.mean([ex.cache.loss(p) / ex.scale for ex, p in zip(examples, predictions)]))
    return float(np.mean(list(by_size.values()))), by_size


def _snapshot(model, run, name, stage, epoch, validation):
    torch.save({"state_dict": model.state_dict(), "beta": BETA, "stage": stage, "epoch": epoch,
                "validation_score": validation}, run / name)


def train(run, settings):
    start = perf_counter()
    run.mkdir(parents=True, exist_ok=False)
    _write_json(run / "protocol.json", settings)
    groups, validation, state = {}, {}, {}
    for n in SIZES:
        groups[n] = _make_examples(n, "train", settings["training_per_size"], settings, labels=True)
        validation[n] = _make_examples(n, "validation", settings["validation_per_size"], settings, labels=False)
        exs = groups[n]
        fields, bonds = _arrays(exs)
        p_teacher = torch.tensor(np.stack([ex.label for ex in exs]), dtype=torch.float64)
        state[n] = (fields, bonds, p_teacher)
        np.savez_compressed(run / f"training_n{n}.npz", fields=fields.numpy(), couplings=bonds.numpy(),
                            teacher_probabilities=p_teacher.numpy(),
                            teacher_mse=[ex.diagnostics["teacher_mse"] for ex in exs])
    data_seconds = perf_counter() - start
    setup = {n: {k: float(np.median([ex.diagnostics[k] for ex in examples])) for k in
                 ("setup_seconds", "teacher_seconds", "teacher_evaluations")} for n, examples in groups.items()}
    torch.manual_seed(TRAIN_SEED)
    rng = np.random.default_rng(TRAIN_SEED)
    model = ClassicalChainNN(beta=BETA)
    history = []
    best_score, _ = _score(model, validation)
    _snapshot(model, run, "selected.pt", "initial", 0, best_score)
    train_start = perf_counter()
    for stage, epochs in (("supervised", settings["supervised_epochs"]), ("physics", settings["physics_epochs"])):
        # Start refinement from the best supervised checkpoint, including the
        # field initialization if none of the supervised checkpoints improves it.
        model.load_state_dict(torch.load(run / "selected.pt", weights_only=True)["state_dict"])
        optimizer = torch.optim.Adam(model.parameters(), lr=settings[f"{stage}_learning_rate"])
        interval = min(10, epochs)
        for epoch in range(1, epochs + 1):
            model.train()
            slots = [(n, batch) for n in SIZES for batch in
                     np.array_split(rng.permutation(len(groups[n])),
                                    int(np.ceil(len(groups[n]) / settings["batch_size"])))]
            values = []
            for slot in rng.permutation(len(slots)):
                n, idx = slots[slot]
                fields, bonds, y = state[n]
                optimizer.zero_grad(set_to_none=True)
                p = model(fields[idx], bonds[idx])
                if stage == "supervised":
                    loss = torch.mean((p - y[idx]) ** 2)
                else:
                    loss = patch_loss(p, [groups[n][i].cache for i in idx],
                                      [groups[n][i].scale for i in idx])
                if not torch.isfinite(loss).item():
                    raise ArithmeticError(f"Nonfinite {stage} loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
                optimizer.step()
                values.append(loss.item())
            if epoch == 1 or epoch == epochs or epoch % interval == 0:
                score, by_size = _score(model, validation)
                history.append({"stage": stage, "epoch": epoch, "training_loss": float(np.mean(values)),
                                "validation_score": score, "validation_by_size": by_size})
                if score < best_score:
                    best_score = score
                    _snapshot(model, run, "selected.pt", stage, epoch, score)
                print(f"{stage} {epoch}/{epochs}: validation normalized MSE {score:.7g}", flush=True)
        if stage == "supervised":
            (run / "supervised.pt").write_bytes((run / "selected.pt").read_bytes())
    _write_json(run / "training.json", {
        "parameters": sum(p.numel() for p in model.parameters()), "validation_history": history,
        "data_seconds": data_seconds, "training_seconds": perf_counter() - train_start,
        "median_per_example_cost": setup, "selected_sha256": _digest(run / "selected.pt"),
    })


def _load_model(run):
    checkpoint = torch.load(run / "selected.pt", weights_only=True)
    model = ClassicalChainNN(beta=checkpoint["beta"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()


def _panel(cache, preparations, seconds):
    losses = {name: cache.losses(p).tolist() for name, p in preparations.items()}
    thermal_drift = np.mean((cache.equilibrium_expectations() - cache.thermal) ** 2, axis=1)
    return {"buffer": cache.buffer, "times": cache.times.tolist(), "mse": losses,
            "thermal_drift_mse": thermal_drift.tolist(), "setup_seconds": seconds}


def evaluate(run):
    settings = json.loads((run / "protocol.json").read_text())
    checkpoint = run / "selected.pt"
    digest = _digest(checkpoint)
    training = json.loads((run / "training.json").read_text())
    if training["selected_sha256"] != digest:
        raise ArithmeticError("Checkpoint differs from the completed training record")
    model = _load_model(run)
    output = {"checkpoint_sha256": digest, "checkpoint": str(checkpoint),
              "scope": "Patch-only observables with exact classical thermal targets", "cases": []}
    for n in SIZES:
        exs = _make_examples(n, "test", settings["test_per_size"], settings, labels=True)
        for idx, ex in enumerate(exs):
            fields, bonds = _arrays([ex])
            with torch.inference_mode():
                started = perf_counter()
                prediction = model(fields, bonds).numpy()[0]
                predict_seconds = perf_counter() - started
            roles = {"nn": prediction, "teacher": ex.label, **ex.baselines}
            case = {"n": n, "id": ex.identifier, "fields": ex.chain.fields.tolist(),
                    "couplings": ex.chain.couplings.tolist(), "prediction_seconds": predict_seconds,
                    "teacher_seconds": ex.diagnostics["teacher_seconds"],
                    "teacher_evaluations": ex.diagnostics["teacher_evaluations"],
                    "probabilities": {name: p.tolist() for name, p in roles.items()},
                    "primary": _panel(ex.cache, roles, ex.diagnostics["setup_seconds"])}
            if idx < settings["wider_per_size"]:
                started = perf_counter()
                late_standard = build_cache(ex.chain, TRAIN_BUFFER, [LATE_TIME])
                case["standard_late"] = _panel(late_standard, roles, perf_counter() - started)
                started = perf_counter()
                wide = build_cache(ex.chain, WIDE_BUFFER, [TIME, LATE_TIME])
                case["wider"] = _panel(wide, roles, perf_counter() - started)
            output["cases"].append(case)
        print(f"n={n}: evaluated {len(exs)} test profiles, "
              f"{settings['wider_per_size']} with wider patches", flush=True)
    if _digest(checkpoint) != digest:
        raise ArithmeticError("Checkpoint changed during held-out evaluation")
    _write_json(run / "evaluation.json", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "train", "evaluate", "report"), default="all")
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--train-count", type=int, default=64)
    parser.add_argument("--validation-count", type=int, default=16)
    parser.add_argument("--test-count", type=int, default=16)
    parser.add_argument("--wide-count", type=int, default=8)
    parser.add_argument("--teacher-budget", type=int, default=60)
    parser.add_argument("--supervised-epochs", type=int, default=100)
    parser.add_argument("--physics-epochs", type=int, default=100)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage in ("all", "train"):
        settings = _settings(args)
        if min(args.train_count, args.validation_count, args.test_count, args.wide_count,
               args.teacher_budget, args.supervised_epochs, args.physics_epochs) < 1:
            parser.error("Counts and budgets must be positive")
        train(args.run, settings)
    if args.stage in ("all", "evaluate"):
        evaluate(args.run)
    if args.stage in ("all", "evaluate", "report"):
        from .nn_report import report
        report(args.run)


if __name__ == "__main__":
    main()
