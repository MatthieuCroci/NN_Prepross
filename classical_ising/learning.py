"""Product-state baselines, patch teacher optimization, and differentiable loss."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.optimize import minimize


def baseline_probabilities(chain):
    """Initial product probabilities, including the product of Gibbs marginals."""
    return {
        "random": np.full(chain.n, 0.5),
        "field": 0.5 * (1 + np.tanh(chain.beta * chain.fields)),
        "gibbs": 0.5 * (1 + chain.gibbs_reference().magnetization_sites),
        "all_up": np.ones(chain.n),
        "all_down": np.zeros(chain.n),
    }


@dataclass(frozen=True)
class TeacherResult:
    probabilities: np.ndarray
    loss: float
    evaluations: int
    seconds: float
    runs: tuple[dict, ...]


class _EvaluationLimit(Exception):
    """Stop a solver trial before it exceeds the declared budget."""


def optimize_teacher(cache, baselines, *, seed=0, maxiter=80, maxfun=60):
    """Find a finite-budget reference over the same product family as the NN.

    Include the unoptimized baselines when selecting the result. The search
    uses exact patch-loss derivatives and a box constraint for each probability.
    """
    if maxiter < 1 or maxfun < 1:
        raise ValueError("maxiter and maxfun must be positive")
    started = perf_counter()
    scored = {name: cache.loss(values) for name, values in baselines.items()}
    winner = min(scored, key=scored.get)
    best = np.array(baselines[winner], copy=True)
    best_value = scored[winner]
    rng = np.random.default_rng(seed)
    jittered = np.clip(baselines["gibbs"] + rng.normal(0, 0.12, cache.n), 0, 1)
    starts = {name: baselines[name] for name in ("random", "field", "gibbs")}
    starts["jittered_gibbs"] = jittered
    evaluations = len(scored)
    summaries = []

    for name, initial in starts.items():
        calls = 0
        trial_best = np.inf
        started_trial = perf_counter()

        def objective(probabilities):
            nonlocal calls, trial_best, best, best_value
            if calls >= maxfun:
                raise _EvaluationLimit
            loss, gradient = cache.loss_and_gradient(probabilities)
            calls += 1
            trial_best = min(trial_best, loss)
            if loss < best_value:
                best = probabilities.copy()
                best_value = loss
            return loss, gradient

        try:
            result = minimize(
                objective, initial, jac=True, method="L-BFGS-B",
                bounds=[(0, 1)] * cache.n,
                options={"maxiter": maxiter, "maxfun": maxfun, "gtol": 1e-8, "ftol": 1e-11},
            )
            status, converged = str(result.message), bool(result.success)
        except _EvaluationLimit:
            status, converged = "Evaluation budget reached", False
        evaluations += calls
        summaries.append({
            "start": name, "best_loss": float(trial_best), "evaluations": calls,
            "seconds": perf_counter() - started_trial, "converged": converged, "status": status,
        })
    return TeacherResult(best, float(best_value), evaluations, perf_counter() - started, tuple(summaries))


def patch_loss(probabilities, caches, scales=None):
    """Mean patch loss and exact first-order gradients through a Torch batch.

    Each row is evaluated with its own cache. When supplied, positive scales
    divide their corresponding per-instance losses and gradients.
    """
    import torch

    if probabilities.device.type != "cpu" or probabilities.dtype != torch.float64:
        raise ValueError("Patch refinement expects a CPU float64 tensor")
    if probabilities.ndim != 2 or not len(caches) or len(caches) != len(probabilities):
        raise ValueError("Provide a nonempty probability row for every patch cache")
    detached = probabilities.detach()
    values = detached.numpy()
    if scales is None:
        scales = np.ones(len(caches))
    else:
        scales = np.asarray(scales, dtype=np.float64)
        if scales.shape != (len(caches),) or not np.isfinite(scales).all() or np.any(scales <= 0):
            raise ValueError("scales must contain one finite positive number per cache")

    losses = np.empty(len(caches))
    gradients = np.empty_like(values)
    for i, (row, cache, scale) in enumerate(zip(values, caches, scales)):
        loss, gradient = cache.loss_and_gradient(row)
        losses[i] = loss / scale
        gradients[i] = gradient / scale

    # The linear term has zero value at this evaluation point. Its derivative
    # attaches the independently evaluated exact first derivative to the graph.
    weight = probabilities.new_tensor(gradients / len(caches))
    return probabilities.new_tensor(losses.mean()) + ((probabilities - detached) * weight).sum()
