"""Classical reference validation of predicted shared-Ry angles.

This module deliberately knows nothing about datasets, split names, neural
networks, or checkpoints. The caller supplies the instances it is authorized to
evaluate. Dense physics is used for offline validation, never model inference.
"""

from numbers import Integral

import numpy as np
from scipy.linalg import expm

from .physics import build_problem, product_density


_FIXED_PHYSICS = {
    "family": "uniform_nearest_neighbor_mixed_field_ising",
    "boundary": "open",
    "coupling_J": 1.0,
    "training_n": 3,
    "sampler": "gaussian_kms_v1",
    "proposal_normalization": "local_xyz_over_sqrt_3n",
    "filter_fhat": "exp(-beta_omega/4-(beta_omega)^2/8)",
}


def _finite_real_array(value, name):
    if np.iscomplexobj(value):
        raise ValueError(name + " must be real")
    try:
        array = np.array(value, dtype=float, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(name + " must be a finite real array") from exc
    if not np.isfinite(array).all():
        raise ValueError(name + " must be finite")
    return array


class CachedPhysicalEvaluator:
    """Build fixed n=3 reference problems once and reuse them across predictions.

    Feature columns are ``hx_over_J, hz_over_J, beta_J`` in that order. Teacher
    times must come from the same sampler, tolerance, and preparation ansatz;
    that provenance is checked by the caller's data loader. Ratios below one are
    retained: numerical teachers are achieved controls, not certified optima.
    """

    def __init__(self, features, teacher_times, physics_config):
        features = _finite_real_array(features, "features")
        teacher_times = _finite_real_array(teacher_times, "teacher_times")
        if features.ndim != 2 or features.shape[1] != 3 or len(features) == 0:
            raise ValueError("features must have nonempty shape (N, 3)")
        if teacher_times.shape != (len(features),) or (teacher_times <= 0).any():
            raise ValueError("teacher_times must have shape (N,) and be strictly positive")
        if (features[:, 2] <= 0).any():
            raise ValueError("beta_J must be strictly positive")
        if not isinstance(physics_config, dict):
            raise ValueError("physics_config must be the fixed physics specification dictionary")
        for key, expected in _FIXED_PHYSICS.items():
            if physics_config.get(key) != expected:
                raise ValueError("Unsupported or missing fixed physics specification: " + key)
        try:
            epsilon = float(physics_config["trace_distance_epsilon"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("physics_config must specify trace_distance_epsilon") from exc
        if not np.isfinite(epsilon) or not 0 < epsilon < 1:
            raise ValueError("trace_distance_epsilon must be finite and between zero and one")
        features.flags.writeable = False
        teacher_times.flags.writeable = False
        self.features = features
        self.teacher_times = teacher_times
        self.physics_config = dict(physics_config)
        self.epsilon = epsilon
        self.n = 3
        # Repeated parameter rows reuse the same built problem as well.
        cache = {}
        problems = []
        for row in features:
            key = tuple(float(value) for value in row)
            if key not in cache:
                cache[key] = build_problem(n=self.n, hx=key[0], hz=key[1], beta=key[2])
            problems.append(cache[key])
        self.problems = tuple(problems)

    def _angles(self, angles):
        angles = _finite_real_array(angles, "angles")
        if angles.shape != (len(self.features),):
            raise ValueError("angles must have shape (N,)")
        return (angles + np.pi) % (2 * np.pi) - np.pi

    def _state(self, angle):
        return product_density(np.tile([float(angle), 0.0], (self.n, 1)))

    def _time(self, index, angle):
        elapsed = float(self.problems[index].hitting_time(self._state(angle), self.epsilon))
        if not np.isfinite(elapsed) or elapsed < 0:
            raise ArithmeticError("Physical hitting-time evaluation returned an invalid time")
        return elapsed

    def evaluate(self, angles):
        """Evaluate actual hitting-time ratios for all supplied instances."""
        angles = self._angles(angles)
        times = np.array([self._time(index, angle) for index, angle in enumerate(angles)])
        ratios = times / self.teacher_times
        if not np.isfinite(ratios).all():
            raise ArithmeticError("Hitting-time ratios are not finite")
        return {
            "times": times.tolist(), "ratios": ratios.tolist(),
            "summary": {
                "mean_ratio": float(np.mean(ratios)),
                "median_ratio": float(np.median(ratios)),
                "p90_ratio": float(np.quantile(ratios, 0.9)),
                "max_ratio": float(np.max(ratios)),
                "min_ratio": float(np.min(ratios)),
                "count": int(len(ratios)),
            },
        }

    def verify_predictions(self, angles, indices=None, tolerance=1e-8):
        """Check selected predictions with expm of the original state generator.

        ``indices=None`` verifies all supplied instances. An empty selection is
        rejected rather than reporting a vacuous pass. The reported residual is
        |D(t)-epsilon| for positive hitting times; for t=0 it is the positive part
        of D(0)-epsilon, since an already acceptable state need not sit exactly on
        the threshold. ``valid`` is a numerical check, not a formal certificate.
        """
        angles = self._angles(angles)
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("tolerance must be finite and positive")
        if indices is None:
            indices = list(range(len(self.features)))
        else:
            try:
                indices = list(indices)
            except TypeError as exc:
                raise ValueError("indices must be a nonempty sequence of integer row indices") from exc
            if (not indices or any(isinstance(index, (bool, np.bool_))
                                   or not isinstance(index, Integral) for index in indices)):
                raise ValueError("indices must be a nonempty sequence of integer row indices")
            indices = [int(index) for index in indices]
            if len(set(indices)) != len(indices):
                raise ValueError("indices must not contain duplicates")
            if min(indices) < 0 or max(indices) >= len(self.features):
                raise ValueError("verification index outside supplied instances")
        rows = []
        for index in indices:
            problem = self.problems[index]
            rho = self._state(angles[index])
            elapsed = self._time(index, angles[index])
            energy_rho = problem.energy_vectors.conj().T @ rho @ problem.energy_vectors
            direct_energy = (expm(elapsed * problem.liouvillian)
                             @ energy_rho.reshape(-1)).reshape(energy_rho.shape)
            if not np.isfinite(direct_energy).all():
                raise ArithmeticError("Independent original-generator evolution is not finite")
            hermitian_energy = (direct_energy + direct_energy.conj().T) / 2
            delta = hermitian_energy - np.diag(problem.gibbs_eigenvalues)
            distance = float(np.abs(np.linalg.eigvalsh(delta)).sum() / 2)
            direct = problem.energy_vectors @ direct_energy @ problem.energy_vectors.conj().T
            spectral = problem.evolve(rho, elapsed)
            residual = abs(distance - self.epsilon) if elapsed > 0 else max(0.0, distance - self.epsilon)
            mismatch = float(np.linalg.norm(direct - spectral))
            trace_error = float(abs(np.trace(direct_energy) - 1))
            hermiticity_error = float(np.linalg.norm(direct_energy - direct_energy.conj().T))
            minimum_eigenvalue = float(np.linalg.eigvalsh(hermitian_energy).min())
            valid = (residual <= tolerance and mismatch <= tolerance
                     and trace_error <= tolerance and hermiticity_error <= tolerance
                     and minimum_eigenvalue >= -tolerance)
            rows.append({
                "index": int(index), "features": self.features[index].tolist(),
                "theta": float(angles[index]), "reported_time": elapsed,
                "direct_trace_distance": distance, "trace_distance_residual": residual,
                "direct_spectral_norm": mismatch, "trace_error": trace_error,
                "hermiticity_error": hermiticity_error,
                "minimum_eigenvalue": minimum_eigenvalue, "valid": bool(valid),
            })
        return {
            "valid": bool(all(row["valid"] for row in rows)),
            "count": len(rows), "epsilon": self.epsilon, "tolerance": float(tolerance),
            "max_trace_distance_residual": max(row["trace_distance_residual"] for row in rows),
            "max_direct_spectral_norm": max(row["direct_spectral_norm"] for row in rows),
            "method": "expm_of_original_schrodinger_generator", "rows": rows,
        }
