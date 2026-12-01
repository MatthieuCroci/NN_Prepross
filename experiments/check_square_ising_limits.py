"""Check the six-spin commuting limit, quadrature and clean weak-field calibration.

Run from the repo root: python3 experiments/check_square_ising_limits.py
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import expm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from warmstart.square_ising.ckg import SquareCKG, grid_edges
from warmstart.square_ising.preparation import baselines
from square_ising_transfer import make_cases

OUT = ROOT / 'results/square_ising_transfer_v1/reference_checks.json'
EPS = 0.01


def classical_limit():
    n, beta = 6, 1.0
    edges = grid_edges(2, 3)
    couplings = np.linspace(0.8, 1.2, len(edges))
    solver = SquareCKG(2, 3, couplings, np.zeros(n), beta)
    states = np.arange(2**n)
    spins = 1 - 2 * ((states[:, None] >> np.arange(n-1, -1, -1)) & 1)
    energies = -sum(j * spins[:, a] * spins[:, b] for j, (a, b) in zip(couplings, edges))
    # X and Y flip the same bit, each with squared amplitude 1/3. A phase
    # (Z) jump has no effect on a diagonal density. For a single energy
    # difference the Gaussian frequency integral is e^{-(beta*dE+1)^2/4}/sqrt(2).
    classic = np.zeros((2**n, 2**n))
    for i in range(n):
        target = states ^ (1 << i)
        de = energies[target] - energies
        classic[target, states] = (2 / (3*np.sqrt(2))) * np.exp(-((beta * de + 1)**2) / 4)
    classic[states, states] = -classic.sum(axis=0)
    initial = np.zeros(2**n)
    initial[0] = 1
    check_times = [0.0, 1.0, 25.0, 100.0, 500.0]
    errors = []
    rho = np.diag(initial)
    for t in check_times:
        direct = np.diag(expm(t * classic) @ initial)
        errors.append(float(np.linalg.norm(direct - solver.propagate(rho, t))))
    if max(errors) > 1e-8:
        raise ArithmeticError(f'Classical and quantum trajectories disagree: {errors}')
    return dict(shape=[2, 3], beta=beta, bonds=couplings.tolist(), fields=[0.0]*n,
                times=check_times, frobenius_density_errors=errors,
                all_up_trace_distance_crossing=solver.crossing(rho, EPS))


def quadrature_on_pilot():
    case = next(c for c in make_cases('pilot') if c['rows']*c['cols'] == 6)
    solver = SquareCKG(case['rows'], case['cols'], case['bonds'], case['fields'], case['beta'])
    errors = {str(order): solver.quadrature_check(order) for order in (64, 96)}
    if max(errors.values()) > 1e-8:
        raise ArithmeticError(f'First pilot generator and quadrature disagree: {errors}')
    return dict(case=case['key'], shape=[case['rows'], case['cols']], bonds=case['bonds'],
                fields=case['fields'], beta=case['beta'], state_seed=4130,
                quantity='Frobenius norm of generator action minus direct frequency-quadrature action',
                error_by_quadrature_order=errors, generator_diagnostics=solver.diagnostics)


def clean_calibration():
    entries = []
    for cols in (2, 3):
        edges = grid_edges(2, cols)
        n = 2*cols
        adjacency = np.zeros((n, n))
        for a, b in edges:
            adjacency[a, b] = adjacency[b, a] = 1.0
        for beta in (0.25, 1.0):
            fields = np.full(n, 0.005)
            solver = SquareCKG(2, cols, np.ones(len(edges)), fields, beta)
            start = baselines(adjacency, fields, beta)
            crossings = {k:solver.crossing(start[k], EPS) for k in ('all_up','balanced_ordered','mean_field')}
            entries.append(dict(shape=[2, cols], beta=beta, J=1.0, g=0.005, crossings=crossings))
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    result = dict(epsilon=EPS, distance='half trace norm of full state difference',
                  time_units='CKG continuous generator with X,Y,Z normalized by sqrt(3) per site',
                  classical_population_limit=classical_limit(),
                  disordered_quantum_quadrature=quadrature_on_pilot(), clean_calibration=clean_calibration())
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(args.output)


if __name__ == '__main__':
    main()
