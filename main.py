"""Play with the mixed-size Gibbs warm-start network, or run its workflow.

Quick start after training::

    python3 main.py
    python3 main.py predict --n 20 --hx 0.6 --hz 0.2
    python3 main.py predict --input examples/mixed_nn_uniform.json --json
    python3 main.py interactive

Edit DEFAULT_INPUT below to change the no-argument example. Python use::

    from main import WarmStartPredictor
    predictor = WarmStartPredictor()
    result = predictor.predict(hx=0.6, hz_sites=[0.2] * 20)
    angles = result["angles_rad"]

Physics stays fixed at beta=.75 and J=1. The output is a product-state
preparation, not a prediction or certificate of global convergence time.
"""
from __future__ import annotations

import os
for _thread_name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_thread_name] = "1"

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "configs/mixed_nn_v1.json"
DEFAULT_CHECKPOINT = ROOT / "runs/mixed_nn_v1/selected.pt"
# These are the inputs used by `python3 main.py` with no arguments.
DEFAULT_INPUT = {"n": 20, "hx": 0.6, "hz": 0.2, "beta": 0.75, "J": 1.0}


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def normalize_input(parameters):
    """Accept either uniform {n,hx,hz} or site-specific {hx,hz_sites}."""
    if not isinstance(parameters, dict):
        raise ValueError("Input must be a JSON/Python object")
    allowed = {"n", "hx", "hz", "hz_sites", "beta", "J"}
    unknown = set(parameters) - allowed
    if unknown:
        raise ValueError(f"Unknown input fields: {', '.join(sorted(unknown))}")
    if "hx" not in parameters:
        raise ValueError("hx is required")
    hx = _number(parameters["hx"], "hx")
    beta = _number(parameters.get("beta", .75), "beta")
    coupling = _number(parameters.get("J", 1.), "J")
    if beta != .75 or coupling != 1.:
        raise ValueError("This trained model fixes beta=0.75 and J=1; changing either requires a new experiment")
    n = parameters.get("n")
    if n is not None and (isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 2):
        raise ValueError("n must be an integer of at least 2")
    if ("hz" in parameters) == ("hz_sites" in parameters):
        raise ValueError("Supply exactly one of hz (uniform field) or hz_sites (one field per site)")
    if "hz_sites" in parameters:
        raw = parameters["hz_sites"]
        if not isinstance(raw, (list, tuple, np.ndarray)) or np.asarray(raw).ndim != 1:
            raise ValueError("hz_sites must be a one-dimensional list")
        fields = [_number(value, f"hz_sites[{index}]") for index, value in enumerate(raw)]
        if len(fields) < 2 or (n is not None and n != len(fields)):
            raise ValueError("hz_sites needs at least two entries, and its length must equal n when n is supplied")
        n = len(fields)
    else:
        if n is None:
            raise ValueError("n is required for a uniform hz field")
        fields = [_number(parameters["hz"], "hz")] * int(n)
    return {"n": int(n), "hx": hx, "hz_sites": fields, "beta": beta, "J": coupling}


class WarmStartPredictor:
    """Load a checkpoint once and predict many product-state preparations."""

    def __init__(self, checkpoint=DEFAULT_CHECKPOINT):
        from warmstart.mixed_nn.model import load_model
        self.path = Path(checkpoint).resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {self.path}. Run the configured training workflow first.")
        self.model, self.metadata = load_model(self.path)

    def predict(self, *, hx, hz_sites=None, n=None, hz=None, beta=.75, J=1., allow_extrapolation=False):
        parameters = {"hx": hx, "beta": beta, "J": J}
        if n is not None:
            parameters["n"] = n
        if hz_sites is not None:
            parameters["hz_sites"] = hz_sites
        if hz is not None:
            parameters["hz"] = hz
        return self.predict_parameters(parameters, allow_extrapolation=allow_extrapolation)

    def predict_parameters(self, parameters, *, allow_extrapolation=False):
        from warmstart.mixed_nn.model import predict_angles
        p = normalize_input(parameters)
        features = np.asarray([[p["hx"], *p["hz_sites"]]], dtype=np.float64)
        raw = predict_angles(self.model, features, allow_extrapolation=allow_extrapolation)[0]
        theta = (raw + np.pi) % (2 * np.pi) - np.pi
        x, z = np.sin(theta), np.cos(theta)
        energy = -p["J"] * np.dot(z[:-1], z[1:]) - p["hx"] * x.sum() - np.dot(p["hz_sites"], z)
        bounds = self.model.input_bounds
        outside_fields = (not bounds["hx"][0] <= p["hx"] <= bounds["hx"][1]
                          or any(not bounds["hz_sites"][0] <= value <= bounds["hz_sites"][1] for value in p["hz_sites"]))
        trained_sizes = self.metadata.get("training_sizes", [6, 8, 12, 16, 20])
        outside_length = p["n"] < min(trained_sizes) or p["n"] > max(trained_sizes)
        scope = ("extrapolation" if outside_fields or outside_length else
                 "trained_size_and_parameter_box" if p["n"] in trained_sizes else "untrained_intermediate_size")
        return {"schema_version": 1, "input": p, "angles_rad": theta.tolist(),
                "angles_deg": np.rad2deg(theta).tolist(), "preparation": "tensor_i Ry(theta_i)|0>",
                "initial_local_x": x.tolist(), "initial_local_z": z.tolist(),
                "initial_energy": float(energy), "checkpoint": str(self.path),
                "model_parameters": sum(value.numel() for value in self.model.parameters()),
                "training_sizes": trained_sizes, "input_scope": scope,
                "reward_settings": {"dynamics_buffer": 3, "thermal_buffer": 4, "time": 4.0},
                "interpretation": "Predicted initialization; no global convergence-time prediction or certificate."}


def format_prediction(result):
    """Human-readable output; use --json for an unambiguous machine format."""
    p = result["input"]
    lines = ["Mixed-size Gibbs warm start", "=" * 62,
             f"n={p['n']}   hx={p['hx']:g}   beta={p['beta']:g}   J={p['J']:g}",
             f"Model: {result['model_parameters']:,} parameters; scope: {result['input_scope']}",
             "", " site       hz       Ry angle (rad)       Ry angle (deg)", "-" * 62]
    for index, (field, radians, degrees) in enumerate(zip(p["hz_sites"], result["angles_rad"], result["angles_deg"])):
        lines.append(f" {index:>3d}    {field:>8.5f}       {radians:>12.8f}       {degrees:>12.6f}")
    lines.extend(["", "Apply the listed Ry angle to each corresponding qubit initially in |0>.",
                  f"Initial product-state energy: {result['initial_energy']:.8f}",
                  result["interpretation"]])
    return "\n".join(lines)


def _prediction_arguments(parser):
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--n", type=int, help="Number of spins; default 20 for uniform fields")
    parser.add_argument("--hx", type=float, help="Uniform transverse field; default 0.6")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--hz", type=float, help="Uniform longitudinal field; default 0.2")
    group.add_argument("--hz-sites", help="Comma-separated longitudinal fields; length determines n")
    parser.add_argument("--input", type=Path, help="Read a Hamiltonian object from JSON")
    parser.add_argument("--output", type=Path, help="Also save the result as JSON")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of the readable angle table")
    parser.add_argument("--allow-extrapolation", action="store_true", help="Explicitly permit unvalidated sizes/fields outside training bounds")


def _parameters_from_args(args):
    if args.input:
        if any(value is not None for value in (args.n, args.hx, args.hz, args.hz_sites)):
            raise ValueError("Use --input by itself; do not combine it with parameter flags")
        return json.loads(args.input.read_text())
    parameters = {"hx": DEFAULT_INPUT["hx"] if args.hx is None else args.hx,
                  "beta": DEFAULT_INPUT["beta"], "J": DEFAULT_INPUT["J"]}
    if args.hz_sites is not None:
        parameters["hz_sites"] = [float(value.strip()) for value in args.hz_sites.split(",")]
        if args.n is not None:
            parameters["n"] = args.n
    else:
        parameters["n"] = DEFAULT_INPUT["n"] if args.n is None else args.n
        parameters["hz"] = DEFAULT_INPUT["hz"] if args.hz is None else args.hz
    return parameters


def _interactive(checkpoint):
    predictor = WarmStartPredictor(checkpoint)
    print("Enter Hamiltonian parameters. Press Enter to use the value in brackets.")
    while True:
        try:
            n = int(input("Number of spins [20]: ").strip() or "20")
            hx = float(input("Transverse field hx [0.6]: ").strip() or "0.6")
            fields = input("Longitudinal hz: one number or comma-separated list [0.2]: ").strip() or "0.2"
            result = (predictor.predict(hx=hx, n=n, hz_sites=[float(x) for x in fields.split(",")])
                      if "," in fields else predictor.predict(hx=hx, n=n, hz=float(fields)))
            print("\n" + format_prediction(result) + "\n")
        except ValueError as error:
            print(f"Invalid input: {error}", file=sys.stderr)
        if input("Another prediction? [y/N]: ").strip().lower() not in ("y", "yes"):
            break


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command")
    prediction = sub.add_parser("predict", help="Predict angles from flags or a JSON Hamiltonian")
    _prediction_arguments(prediction)
    interactive = sub.add_parser("interactive", help="Enter parameters interactively, reusing the loaded model")
    interactive.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    benchmark = sub.add_parser("benchmark", help="Run the bounded cost pilot in a new output directory")
    benchmark.add_argument("--output", type=Path)
    for name, description in (("data", "Generate the configured training/validation data"),
                              ("train", "Train and select the mixed-size model"),
                              ("test", "Evaluate the frozen model on the reserved test split")):
        command = sub.add_parser(name, help=description)
        command.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        command.add_argument("--resume", action="store_true")
        if name in ("data", "test"):
            command.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(argv)
    if args.command is None:
        # The editable DEFAULT_INPUT is the complete no-argument demo.
        args = parser.parse_args(["predict"])
        parameters = dict(DEFAULT_INPUT)
    else:
        parameters = None
    try:
        if args.command == "predict":
            result = WarmStartPredictor(args.checkpoint).predict_parameters(
                parameters if parameters is not None else _parameters_from_args(args),
                allow_extrapolation=args.allow_extrapolation)
            encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(encoded)
            print(encoded, end="") if args.json else print(format_prediction(result))
        elif args.command == "interactive":
            _interactive(args.checkpoint)
        elif args.command == "benchmark":
            from warmstart.mixed_nn.benchmark_cost import run
            run(args.output)
        elif args.command == "data":
            from warmstart.mixed_nn.data import generate
            generate(args.config, workers=args.workers, resume=args.resume)
        elif args.command == "train":
            from warmstart.mixed_nn.training import train
            train(args.config, resume=args.resume)
        elif args.command == "test":
            from warmstart.mixed_nn.evaluate import evaluate
            evaluate(args.config, workers=args.workers, resume=args.resume)
    except (ValueError, FileNotFoundError, FileExistsError, json.JSONDecodeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
