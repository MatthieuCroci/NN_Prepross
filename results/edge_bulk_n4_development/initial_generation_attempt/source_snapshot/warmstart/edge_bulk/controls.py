"""Four-qubit edge/bulk Ry controls and offline physical validation.

The control vector is [edge, bulk], applied to sites [edge, bulk, bulk, edge].
Dense spectra are reference calculations, not part of learned inference.
"""

from numbers import Integral

import numpy as np
from scipy.linalg import expm

from ..physics import build_problem, product_density
from ..teacher import _Evaluator


FIXED_PHYSICS = {
    "family": "uniform_nearest_neighbor_mixed_field_ising",
    "boundary": "open", "coupling_J": 1.0, "training_n": 4,
    "sampler": "gaussian_kms_v1",
    "proposal_normalization": "local_xyz_over_sqrt_3n",
    "filter_fhat": "exp(-beta_omega/4-(beta_omega)^2/8)",
}


def finite_real(value, name):
    if np.iscomplexobj(value):
        raise ValueError(name + " must be real")
    try:
        result = np.array(value, dtype=float, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(name + " must be a finite real array") from exc
    if not np.isfinite(result).all():
        raise ValueError(name + " must be finite")
    return result


def wrap_angles(angles):
    return (finite_real(angles, "angles") + np.pi) % (2 * np.pi) - np.pi


def product_state(angles):
    """Return the normalized 16x16 pure state for exactly two Ry angles."""
    angles = wrap_angles(angles)
    if angles.shape != (2,):
        raise ValueError("angles must have shape (2,), ordered [edge, bulk]")
    site_angles = angles[[0, 1, 1, 0]]
    return product_density(np.column_stack([site_angles, np.zeros(4)]))


def check_physics(physics_config):
    if not isinstance(physics_config, dict):
        raise ValueError("physics_config must be a dictionary")
    for key, expected in FIXED_PHYSICS.items():
        if physics_config.get(key) != expected:
            raise ValueError("Unsupported or missing fixed physics specification: " + key)
    epsilon = float(physics_config["trace_distance_epsilon"])
    if not np.isfinite(epsilon) or not 0 < epsilon < 1:
        raise ValueError("trace_distance_epsilon must be between zero and one")
    return epsilon


class _AngleEvaluator(_Evaluator):
    """Coefficient-cached hitting times for the two-dimensional torus."""

    def __init__(self, problem, epsilon, xtol=1e-9, rtol=1e-10):
        if problem.n != 4:
            raise ValueError("Edge/bulk controls require n=4")
        super().__init__(problem, epsilon, xtol, rtol)
        self.two_angle_cache = {}

    def time(self, angles):
        angles = wrap_angles(angles)
        if angles.shape != (2,):
            raise ValueError("angles must have shape (2,)")
        key = tuple(float(value) for value in angles)
        if key not in self.two_angle_cache:
            value = float(self.hitting_time(product_state(angles)))
            if not np.isfinite(value) or value < 0:
                raise ArithmeticError("Invalid physical hitting time")
            self.two_angle_cache[key] = value
        return self.two_angle_cache[key]

    def shared_time(self, theta):
        return self.time([theta, theta])


def verify_state(problem, evaluator, angles, elapsed, distance_tolerance=1e-8,
                 evolution_tolerance=1e-8, nearby=True):
    """Check a reported time against expm of the original state generator.

    This does not redetermine the time with the same spectral calculation. It
    tests the caller's reported time, including its nearby threshold bracket.
    """
    if (not np.isfinite([elapsed, distance_tolerance, evolution_tolerance]).all()
            or elapsed < 0 or min(distance_tolerance, evolution_tolerance) <= 0):
        raise ValueError("Invalid verification time or tolerances")
    rho = product_state(angles)
    coefficients = problem.coefficients(rho)
    energy_rho = problem.energy_vectors.conj().T @ rho @ problem.energy_vectors
    sigma = np.diag(problem.gibbs_eigenvalues)
    offset = max(1e-6, 1e-3 * max(1.0, elapsed))
    points = [("at", elapsed)]
    if nearby:
        points = [("before", max(0.0, elapsed - offset)), *points,
                  ("after", elapsed + offset)]
    rows = []
    for position, time_value in points:
        direct = (expm(time_value * problem.liouvillian)
                  @ energy_rho.reshape(-1)).reshape(sigma.shape)
        if not np.isfinite(direct).all():
            raise ArithmeticError("Original-generator evolution is nonfinite")
        hermitian = (direct + direct.conj().T) / 2
        distance = float(np.abs(np.linalg.eigvalsh(hermitian - sigma)).sum() / 2)
        spectral = sigma + evaluator.energy_delta(coefficients, time_value)
        rows.append({
            "position": position, "time": float(time_value), "trace_distance": distance,
            "direct_vs_spectral_frobenius_error": float(np.linalg.norm(direct - spectral)),
            "trace_error": float(abs(np.trace(direct) - 1)),
            "hermiticity_error": float(np.linalg.norm(direct - direct.conj().T)),
            "minimum_eigenvalue": float(np.linalg.eigvalsh(hermitian).min()),
        })
    at = next(row for row in rows if row["position"] == "at")
    epsilon = evaluator.epsilon
    residual = (abs(at["trace_distance"] - epsilon) if elapsed > 0
                else max(0.0, at["trace_distance"] - epsilon))
    threshold_matches = residual <= distance_tolerance
    bracket_matches = True
    if nearby:
        before, _, after = rows
        bracket_matches = ((elapsed == 0 or before["trace_distance"] >= epsilon - distance_tolerance)
                           and after["trace_distance"] <= epsilon + distance_tolerance)
    state_matches = all(
        row["direct_vs_spectral_frobenius_error"] <= evolution_tolerance
        and row["trace_error"] <= evolution_tolerance
        and row["hermiticity_error"] <= evolution_tolerance
        and row["minimum_eigenvalue"] >= -evolution_tolerance for row in rows)
    return {
        "valid": bool(threshold_matches and bracket_matches and state_matches),
        "method": "expm_of_original_schrodinger_generator_in_energy_basis",
        "threshold_matches": bool(threshold_matches),
        "nearby_threshold_bracket_matches": bool(bracket_matches),
        "evolution_and_state_checks_pass": bool(state_matches),
        "trace_distance_residual": float(residual),
        "max_direct_spectral_norm": max(row["direct_vs_spectral_frobenius_error"] for row in rows),
        "distance_tolerance": float(distance_tolerance),
        "evolution_tolerance": float(evolution_tolerance), "samples": rows,
    }


class PhysicalEvaluator:
    """Cache each n=4 reference problem once; never load any data split."""

    def __init__(self, features, teacher_times, physics_config):
        features = finite_real(features, "features")
        teacher_times = finite_real(teacher_times, "teacher_times")
        if features.ndim != 2 or features.shape[1] != 3 or not len(features):
            raise ValueError("features must have nonempty shape (N, 3)")
        if teacher_times.shape != (len(features),) or (teacher_times <= 0).any():
            raise ValueError("teacher_times must have shape (N,) and be strictly positive")
        if (features[:, 2] <= 0).any():
            raise ValueError("beta_J must be positive")
        self.epsilon = check_physics(physics_config)
        features.flags.writeable = teacher_times.flags.writeable = False
        self.features, self.teacher_times = features, teacher_times
        self.physics_config = dict(physics_config)
        self.n = 4
        cache, evaluators = {}, []
        for row in features:
            key = tuple(float(value) for value in row)
            if key not in cache:
                problem = build_problem(n=4, hx=key[0], hz=key[1], beta=key[2])
                cache[key] = _AngleEvaluator(problem, self.epsilon)
            evaluators.append(cache[key])
        self.evaluators = tuple(evaluators)
        self.problems = tuple(item.problem for item in evaluators)

    def _angles(self, angles):
        angles = wrap_angles(angles)
        if angles.shape != (len(self.features), 2):
            raise ValueError("angles must have shape (N, 2), ordered [edge, bulk]")
        return angles

    def evaluate(self, angles):
        angles = self._angles(angles)
        times = np.array([evaluator.time(row) for evaluator, row in zip(self.evaluators, angles)])
        ratios = times / self.teacher_times
        if not np.isfinite(ratios).all():
            raise ArithmeticError("Physical time ratios are nonfinite")
        return {"times": times.tolist(), "ratios": ratios.tolist(), "summary": {
            "mean_ratio": float(np.mean(ratios)), "median_ratio": float(np.median(ratios)),
            "p90_ratio": float(np.quantile(ratios, 0.9)), "max_ratio": float(np.max(ratios)),
            "min_ratio": float(np.min(ratios)), "count": int(len(ratios)),
        }}

    def verify_predictions(self, angles, indices=None, tolerance=1e-8):
        angles = self._angles(angles)
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("tolerance must be finite and positive")
        if indices is None:
            indices = list(range(len(self.features)))
        else:
            indices = list(indices)
            if (not indices or any(isinstance(index, (bool, np.bool_))
                    or not isinstance(index, Integral) for index in indices)):
                raise ValueError("indices must be a nonempty sequence of integer indices")
            indices = [int(index) for index in indices]
            if len(set(indices)) != len(indices) or min(indices) < 0 or max(indices) >= len(angles):
                raise ValueError("indices must be unique and within the supplied rows")
        rows = []
        for index in indices:
            evaluator = self.evaluators[index]
            elapsed = evaluator.time(angles[index])
            check = verify_state(evaluator.problem, evaluator, angles[index], elapsed,
                                 tolerance, tolerance, nearby=False)
            at = check["samples"][0]
            rows.append({"index": index, "features": self.features[index].tolist(),
                         "theta": angles[index].tolist(), "reported_time": elapsed,
                         "direct_trace_distance": at["trace_distance"],
                         "trace_distance_residual": check["trace_distance_residual"],
                         "direct_spectral_norm": check["max_direct_spectral_norm"],
                         "trace_error": at["trace_error"],
                         "hermiticity_error": at["hermiticity_error"],
                         "minimum_eigenvalue": at["minimum_eigenvalue"],
                         "valid": check["valid"]})
        return {"valid": bool(all(row["valid"] for row in rows)), "count": len(rows),
                "epsilon": self.epsilon, "tolerance": float(tolerance),
                "max_trace_distance_residual": max(row["trace_distance_residual"] for row in rows),
                "max_direct_spectral_norm": max(row["direct_spectral_norm"] for row in rows),
                "method": "expm_of_original_schrodinger_generator", "rows": rows}
