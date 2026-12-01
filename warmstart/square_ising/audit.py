"""Independent four-spin Gaussian CKG reference using frequency quadrature.

Integrate the operator Fourier transform of every local Pauli with
sigma_E = sigma_gamma = omega_gamma = 1/beta (CKG Eqs. 8–11, 70).
Use the full complex Liouville space and a matrix exponential. The production
solver uses an analytic integral and a symmetry-reduced real representation.
"""
import numpy as np
from scipy.linalg import eigh, expm
from scipy.special import roots_hermitenorm


def independent_dynamics(rows, cols, adjacency, fields, beta, order=64):
    n = rows * cols
    d = 2 ** n
    eye = np.eye(d)
    xyz = (np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]))
    paulis = []
    for site in range(n):
        local = []
        for pauli in xyz:
            local.append(np.kron(np.kron(np.eye(2**site), pauli), np.eye(2**(n-site-1))))
        paulis.append(local)
    h = -sum(g * p[0] for g, p in zip(fields, paulis))
    for i, j in zip(*np.triu_indices(n, 1)):
        h -= adjacency[i, j] * (paulis[i][2] @ paulis[j][2])
    target = expm(-beta * h)
    target /= np.trace(target)
    e, v = eigh(h)
    nu = e[:, None] - e[None, :]
    nodes, weights = roots_hermitenorm(order)
    # beta*omega is normal with center -1 from the transition weight.
    filt = np.exp(-0.25 * (nodes[:, None, None] - 1 - beta*nu) ** 2)
    filt *= np.sqrt(weights[:, None, None] / np.sqrt(2*np.pi))
    jumps = np.concatenate([filt * (v.T @ p @ v) / np.sqrt(3) for site in paulis for p in site])
    rate = np.einsum("aji,ajk->ik", jumps.conj(), jumps, optimize=True)
    coherent = np.tanh(-beta*nu/4) * rate / (2j)
    drift = -1j*coherent - 0.5*rate
    gain = np.einsum("aij,akl->ikjl", jumps, jumps.conj(), optimize=True).reshape(d*d, d*d)
    generator = gain + np.kron(drift, eye) + np.kron(eye, drift.conj())
    return target, generator, v


def audit_solver(sampler, rows, cols, adjacency, fields, beta):
    target, generator, v = independent_dynamics(rows, cols, adjacency, fields, beta)
    rng = np.random.default_rng(108)
    a = rng.normal(size=target.shape)
    rho = a @ a.T
    rho /= np.trace(rho)
    t = 0.83
    direct = v @ (expm(t*generator) @ (v.T @ rho @ v).ravel()).reshape(rho.shape) @ v.T
    out = sampler.state(sampler.coefficients(rho), t)
    obs = rng.normal(size=rho.shape)
    obs = (obs + obs.T)/2
    results = {
        "gibbs_max_abs": float(np.max(np.abs(target - sampler.gibbs))),
        "propagation_trace_norm_error": float(np.linalg.svd(out - direct, compute_uv=False).sum()),
        "adjoint_duality_error": float(abs(np.trace(obs @ out) - np.trace(sampler.adjoint(obs, t) @ rho))),
        "direct_stationarity_frobenius": float(np.linalg.norm(generator @ (v.T @ target @ v).ravel())),
        "direct_trace_preservation": float(np.linalg.norm(np.eye(len(rho)).ravel() @ generator)),
    }
    if max(results.values()) > 1e-8:
        raise ArithmeticError(f"Independent CKG validation failed: {results}")
    return results
