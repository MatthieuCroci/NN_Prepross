"""Write a reproducible physics diagnostic; no optimization or NN training."""

import json
import platform
from pathlib import Path

import numpy as np
import scipy
import torch
from scipy.linalg import expm

from warm_start import build_problem, product_density, trace_distance


def main():
    cases = [(2, .2, 0, .5), (3, .2, 0, .5), (3, .7, 0, 1),
             (3, .7, .2, 1), (3, .2, .4, 3), (3, 1.2, .4, 3)]
    records = []
    for n, hx, hz, beta in cases:
        p = build_problem(n=n, hx=hx, hz=hz, beta=beta)
        rho = product_density(np.tile([.8, .3], (n, 1)))
        time = 1 / p.gap
        energy_rho = p.energy_vectors.conj().T @ rho @ p.energy_vectors
        direct_e = (expm(time * p.liouvillian) @ energy_rho.reshape(-1)).reshape(2**n, 2**n)
        direct = p.energy_vectors @ direct_e @ p.energy_vectors.conj().T
        error = float(np.linalg.norm(p.evolve(rho, time) - direct))
        distance = trace_distance(direct, p.gibbs)
        bound = .5 * np.sqrt(p.spectral_loss(rho, [time]))
        if error > 1e-8 or distance > bound + 1e-9:
            raise ArithmeticError("Spectral evolution or trace-distance bound check failed")
        records.append({"n": n, "hx": hx, "hz": hz, "beta": beta,
                        **p.diagnostics, "evolution_comparison_time": time,
                        "evolution_frobenius_error": error,
                        "trace_distance": distance, "spectral_trace_distance_bound": float(bound)})
    result = {
        "scope": "Six reference instances; numerical consistency only, no performance evidence",
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "torch": torch.__version__},
        "conventions": {"J": 1, "proposal": "local XYZ / sqrt(3n)",
                        "vectorization": "C-order in energy basis", "dtype": "complex128"},
        "cases": records,
    }
    output = Path(__file__).parent / "results" / "reference_validation.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Validated {len(records)} reference instances. Report: {output}")
    print(f"Maximum evolution comparison error: {max(r['evolution_frobenius_error'] for r in records):.3e}")


if __name__ == "__main__":
    main()
