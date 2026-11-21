"""Follow-up diagnostics prompted by the first benchmark, not a held-out test."""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from run_benchmark import Evaluator
from warm_start import build_problem, product_density


def mean_field_energy_grad(problem, theta):
    """Energy and analytic gradient for real product states, including ZZ bonds."""
    z, x = np.cos(theta), np.sin(theta)
    energy = -np.sum(z[:-1]*z[1:]) - problem.hx*x.sum() - problem.hz*z.sum()
    neighbours = np.r_[0., z[:-1]] + np.r_[z[1:], 0.]
    grad = x*(neighbours+problem.hz) - problem.hx*z
    return energy, grad


def main():
    folder = Path(__file__).parent / "results"
    benchmark = json.loads((folder / "first_benchmark.json").read_text())
    rng = np.random.default_rng(20261113)
    results = []
    for case in benchmark["cases"]:
        p = build_problem(n=3, hx=case["hx"], hz=case["hz"], beta=case["beta"])
        evaluate = Evaluator(p)
        angles = np.asarray(case["states"][case["best_achieved_product"]]["angles_theta_phi"])
        noise = []
        for sigma in [.01, .05]:
            times = [evaluate.hitting_time(product_density(angles + rng.normal(0, sigma, (3, 2))))
                     for _ in range(128)]
            noise.append({"independent_angle_noise_std_radians": sigma, "draws": len(times),
                          "median_t_epsilon": float(np.median(times)),
                          "p90_t_epsilon": float(np.quantile(times, .9)),
                          "max_t_epsilon": max(times), "all_t_epsilon": times})
        def uniform_time(theta):
            return evaluate.hitting_time(product_density(np.tile([theta, 0.], (3, 1))))
        grid = np.linspace(-np.pi, np.pi, 361)
        times = np.array([uniform_time(theta) for theta in grid])
        local_minima = [j for j in range(1, len(grid)-1)
                        if times[j] <= times[j-1] and times[j] <= times[j+1]]
        candidates = [(float(times[j]), float(grid[j])) for j in [0, len(grid)-1, int(times.argmin())]]
        for j in local_minima:
            opt = minimize_scalar(uniform_time, bounds=(grid[j-1], grid[j+1]), method="bounded",
                                  options={"xatol": 1e-10})
            candidates.append((float(opt.fun), float(opt.x)))
        best_time, best_angle = min(candidates)
        # Independent energy-minimizing product baseline includes ZZ interactions.
        energy_runs = [minimize(lambda theta: mean_field_energy_grad(p, theta), np.full(3, theta), jac=True,
                                method="BFGS", options={"gtol": 1e-10})
                       for theta in [0., .2, .6, 1.2, 2., 2.8, np.pi]]
        energy_opt = min(energy_runs, key=lambda r: r.fun)
        energy_angles = np.column_stack([energy_opt.x, np.zeros(3)])
        energy_state = product_density(energy_angles)
        slow = np.isclose(p.decay_rates, p.gap, rtol=1e-6, atol=1e-10)
        rho = product_density(angles)
        coefficients = p.coefficients(rho)
        slow_residual = p.scale * (p.modes[:, slow] @ coefficients[slow]).reshape(8, 8)
        slow_amplitude = float(np.linalg.svd(slow_residual, compute_uv=False).sum()/2)
        results.append({"case": case["case"], "angle_noise": noise,
                        "best_state_physical_slow_mode_trace_norm_amplitude": slow_amplitude,
                        "interacting_mean_field": {"energy": float(energy_opt.fun),
                                                   "angles_theta_phi": energy_angles.tolist(),
                                                   "starts": len(energy_runs),
                                                   "evaluations": sum(int(r.nfev) for r in energy_runs),
                                                   "t_epsilon": evaluate.hitting_time(energy_state),
                                                   "t_epsilon_1e3": evaluate.hitting_time(energy_state, .001)},
                        "one_parameter_uniform_y": {"grid_points": 361,
                                                    "refined_local_minima": len(local_minima),
                                                    "theta_radians": best_angle,
                                                    "t_epsilon": best_time}})
        print(f"Case {case['case']}: uniform Ry={best_time:.4f}, theta={best_angle:.6f}; "
              f"interacting mean field={evaluate.hitting_time(energy_state):.4f}; "
              f"noise .01rad median={noise[0]['median_t_epsilon']:.4f}, "
              f"p90={noise[0]['p90_t_epsilon']:.4f}", flush=True)
    result = {"scope": "Adaptive diagnostics after seeing first benchmark; no generalization claim",
              "seed": 20261113, "epsilon": benchmark["epsilon"],
              "noise_model": "Independent Gaussian perturbations of six native rotation angles; not a hardware noise model",
              "cases": results}
    (folder / "first_benchmark_robustness.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
