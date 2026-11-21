"""Numerical shared-angle control for comparison with six learned controls."""
from __future__ import annotations

import time
import numpy as np
from scipy.optimize import minimize_scalar


def optimize_shared_angle(objective, grid_size=64):
    """Minimize the same cached patch cost on theta_i=alpha for every i.

    Evaluate a uniform full-circle grid, then refine every grid-local minimum
    in its adjacent periodic interval. Retain every queried candidate, including
    the grid itself. This is a best-found one-dimensional reference, not a
    certified global minimizer. It uses no full-system reward or hitting time.
    """
    if type(grid_size) is not int or grid_size < 16:
        raise ValueError("grid_size must be an integer >=16")
    n = int(objective.n)
    started = time.perf_counter()
    history = []

    def query(alpha):
        value = float(objective.value(np.full(n, float(alpha))))
        if not np.isfinite(value):
            raise ArithmeticError("Nonfinite shared-angle reward")
        history.append({"alpha": float(alpha), "cost": value})
        return value

    step = 2 * np.pi / grid_size
    grid = -np.pi + step * np.arange(grid_size)
    values = np.asarray([query(alpha) for alpha in grid])
    minima = [index for index in range(grid_size)
              if values[index] <= values[(index - 1) % grid_size]
              and values[index] <= values[(index + 1) % grid_size]]
    refinements = []
    for index in minima:
        center = grid[index]
        result = minimize_scalar(query, bounds=(center - step, center + step),
                                 method="bounded", options={"xatol": 1e-10, "maxiter": 100})
        refinements.append({"grid_index": index, "success": bool(result.success),
                            "nfev": int(result.nfev), "message": str(result.message)})
    best_index = int(np.argmin([row["cost"] for row in history]))
    best = history[best_index]
    alpha = float((best["alpha"] + np.pi) % (2 * np.pi) - np.pi)
    return {"theta": np.full(n, alpha).tolist(), "alpha": alpha,
            "cost": best["cost"], "evaluations": len(history), "best_call": best_index + 1,
            "grid_size": grid_size, "refinements": refinements, "history": history,
            "selection_uses_full_reward_or_time": False, "global_optimum_certified": False,
            "wall_seconds": time.perf_counter() - started}
