"""Phase-balanced preparations for H = -sum J_ij Z_i Z_j - sum g_i X_i.

Parameters for site i are (r_i, theta_i): the Bloch vector of the positive
branch is (r_i sin(theta_i), 0, r_i cos(theta_i)). The second branch is its
global spin flip. One common fair coin selects the branch, and each local
mixed qubit can be prepared with independent classical randomness and an Ry.
Computational-basis matrices use site zero as the most significant bit.
"""

import numpy as np
from scipy.optimize import minimize, root
from scipy.special import xlogy


def _site_factors(params):
    p = np.asarray(params, dtype=float)
    if p.ndim != 2 or p.shape[0] < 1 or p.shape[1] != 2 or not np.isfinite(p).all():
        raise ValueError("params must be a nonempty finite (n, 2) array")
    r, theta = p.T
    if np.any((r < 0) | (r > 1)):
        raise ValueError("Bloch lengths must lie in [0, 1]")
    sine, cosine = np.sin(theta), np.cos(theta)
    direction = np.stack((cosine, sine, sine, -cosine), axis=-1).reshape(-1, 2, 2)
    dtheta = np.stack((-sine, cosine, cosine, sine), axis=-1).reshape(-1, 2, 2)
    rho = (np.eye(2) + r[:, None, None] * direction) * 0.5
    derivatives = np.stack((direction, r[:, None, None] * dtheta), axis=1) * 0.5
    return rho, derivatives


def _suffix_products(factors):
    products = [None] * (len(factors) + 1)
    products[-1] = np.ones((1, 1))
    for i in reversed(range(len(factors))):
        products[i] = np.kron(factors[i], products[i + 1])
    return products


def phase_balanced(params):
    """Return one half of each spin-flipped mixed product branch."""
    factors, _ = _site_factors(params)
    rho = _suffix_products(factors)[0]
    return (rho + rho[::-1, ::-1]) * 0.5


def _parameter_gradient(witness, factors, derivatives, products):
    # Moving the symmetric twirl onto the observable deals with both branches
    # at once. All preparations and their derivatives are real symmetric.
    w = np.asarray(witness).real
    if w.shape != products[0].shape:
        raise ValueError("Objective returned an incompatible density gradient")
    w = (w + w[::-1, ::-1]) * 0.5
    grad = np.empty((len(factors), 2))
    for i, factor in enumerate(factors):
        tail = products[i + 1]
        d = len(tail)
        tensor = w.reshape(2, d, 2, d)
        local = np.einsum("aibj,ij->ab", tensor, tail)
        grad[i] = np.einsum("ab,pab->p", local, derivatives[i])
        w = np.einsum("aibj,ab->ij", tensor, factor)
    return grad


def mean_field(bonds, fields, beta):
    """Select the lower product free energy of the disordered and ordered branches.

    bonds is symmetric with zero diagonal and nonnegative entries. The branch
    at zero longitudinal magnetization is analytic. The positive ordered branch
    is the largest nonnegative solution of the thermal mean-field equations.
    The reported parameters describe one product component before the fair flip.
    """
    j = np.asarray(bonds, dtype=float)
    g = np.asarray(fields, dtype=float)
    if (g.ndim != 1 or not g.size or j.shape != (g.size, g.size)
            or not np.isfinite(g).all() or not np.isfinite(j).all()
            or not np.isfinite(beta) or beta <= 0):
        raise ValueError("Expected finite fields, square bonds, and positive beta")
    if np.any(j < 0) or not np.allclose(j, j.T) or not np.allclose(j.diagonal(), 0):
        raise ValueError("Expected symmetric ferromagnetic bonds and zero self-couplings")

    def spins(m):
        longitudinal = j @ m
        energy = np.hypot(g, longitudinal)
        response = np.full_like(g, beta)
        np.divide(np.tanh(beta * energy), energy, out=response, where=energy > 0)
        return g * response, longitudinal * response

    def free_energy(pair):
        x, z = pair
        r = np.minimum(np.hypot(x, z), 1.0)
        up, down = (1 + r) * 0.5, (1 - r) * 0.5
        neg_entropy = np.sum(xlogy(up, up) + xlogy(down, down))
        return -np.dot(z, j @ z) / 2 - np.dot(g, x) + neg_entropy / beta

    branches = [spins(np.zeros_like(g))]
    chi = np.full_like(g, beta)
    np.divide(np.tanh(beta * np.abs(g)), np.abs(g), out=chi, where=g != 0)
    scaled = np.sqrt(chi)
    # tanh(beta E)/E decreases with E. An ordered fixed point can only
    # appear when the slope about the disordered solution exceeds one.
    if np.linalg.eigvalsh(scaled[:, None] * j * scaled[None, :])[-1] > 1 + 1e-12:
        m = np.ones_like(g)
        for k in range(5000):
            _, new = spins(m)
            if np.max(np.abs(m - new)) < 2e-12:
                m = new
                break
            m = new
            if k == 99:
                # The monotone iteration can be slow near the bifurcation.
                sol = root(lambda z: z - spins(z)[1], m, tol=1e-11)
                if (sol.success and np.min(sol.x) >= -1e-12
                        and np.max(sol.x) > 1e-9 and np.max(sol.x) <= 1 + 1e-12
                        and np.max(np.abs(sol.x - spins(sol.x)[1])) < 2e-11):
                    m = np.clip(sol.x, 0, 1)
                    break
        else:
            raise ArithmeticError("Ordered mean-field fixed point did not converge")
        branches.append(spins(m))
    x, z = min(branches, key=free_energy)
    return np.column_stack((np.minimum(np.hypot(x, z), 1.0), np.arctan2(x, z)))


def baselines(bonds, fields, beta):
    """Density matrices for preparations with and without a shared fair coin."""
    d = 2 ** len(fields)
    zero = np.zeros((d, d))
    zero[0, 0] = 1
    return {
        "all_up": zero,
        "mixed": np.eye(d) / d,
        "mean_field": phase_balanced(mean_field(bonds, fields, beta)),
        "balanced_ordered": (zero + zero[::-1, ::-1]) * 0.5,
    }


def fixed_time_trace_objective(sampler, time):
    """Trace distance at a fixed sampler time and its Hermitian subgradient."""
    def objective(rho):
        delta = sampler.propagate(rho, time) - sampler.gibbs
        eig, vec = np.linalg.eigh((delta + delta.conj().T) / 2)
        sign = np.where(np.abs(eig) > 1e-14, np.sign(eig), 0)
        witness = (vec * (0.5 * sign)) @ vec.conj().T
        return float(np.abs(eig).sum() / 2), sampler.adjoint(witness, time)

    return objective


def optimize_preparation(bonds, fields, beta, objective, seed=0, maxiter=80, starts=4):
    """Multistart search over real mixed product states with global phase balance.

    objective(rho) returns a scalar and a Hermitian observable W satisfying
    d objective = Re tr(W d rho). The mean-field start is always included.
    Return (best_params, JSON-compatible optimization diagnostics).
    """
    n = len(fields)
    if starts < 1 or maxiter < 1:
        raise ValueError("starts and maxiter must be positive integers")
    rng = np.random.default_rng(seed)
    mf = mean_field(bonds, fields, beta)
    seeds = [mf]
    if starts >= 2:
        seeds.append(np.column_stack((np.full(n, 0.85), np.full(n, 0.18))))
    for _ in range(2, starts):
        seeds.append(np.column_stack((rng.uniform(0.35, 1, n), rng.uniform(0, 1.4, n))))

    def evaluate(flat):
        factors, derivatives = _site_factors(flat.reshape(n, 2))
        products = _suffix_products(factors)
        rho = products[0]
        value, witness = objective((rho + rho[::-1, ::-1]) * 0.5)
        grad = _parameter_gradient(witness, factors, derivatives, products)
        return value, grad.ravel()

    best_value = np.inf
    best_params = None
    runs = []
    bounds = [(0.0, 1.0), (-np.pi, np.pi)] * n
    for p in seeds:
        flat = p.ravel()
        start_value, start_grad = evaluate(flat)
        scale = max(abs(start_value), 1e-12)
        def scaled(x):
            if np.array_equal(x, flat):
                return start_value / scale, start_grad / scale
            value, grad = evaluate(x)
            return value / scale, grad / scale

        fit = minimize(scaled, flat, jac=True, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": maxiter, "ftol": 1e-12, "gtol": 1e-7})
        value = float(fit.fun * scale)
        candidate = fit.x.reshape(n, 2)
        if not np.isfinite(value) or value > start_value:
            value, candidate = float(start_value), p
        if value < best_value:
            best_value, best_params = value, candidate.copy()
        runs.append({"start_loss": float(start_value), "loss": value,
                     "evaluations": int(fit.nfev), "success": bool(fit.success),
                     "message": str(fit.message)})
    return best_params, {"best_loss": best_value, "runs": runs, "seed": int(seed)}
