"""Uniform-chain observable sweeps with reflected, bounded patch geometries."""

from collections import defaultdict
from numbers import Integral
from time import perf_counter

import numpy as np

from ..krylov_patch.backend import _hamiltonian, _layout, _pauli_energy, _pauli_permutation, build_problem
from ..patch_study.backend import _real_array
from .local_curves import initial_moments, product_kets, projection_curve


def _canonical_spec(width, relative_spec):
    reflected = tuple((width - 1 - site, axis) for site, axis in reversed(relative_spec))
    return (reflected, True) if reflected < relative_spec else (relative_spec, False)


def _real_observable(spec):
    # Real starts and the real Ising sampler preserve the complex-conjugation
    # sector. Odd-Y observables then have exactly zero expectation.
    return sum(axis == "y" for _, axis in spec) % 2 == 0


def _project_product_starts(basis, coefficients, scaled_kets):
    curves = np.empty((len(scaled_kets), coefficients.shape[1]))
    # Limit temporary weighted density storage independently of chain length.
    for start in range(0, len(scaled_kets), 24):
        kets = scaled_kets[start:start + 24]
        weights = (kets[:, :, None] * kets[:, None, :]).reshape(len(kets), -1)
        curves[start:start + len(kets)] = (weights @ basis) @ coefficients
    return curves


class PatchSweep:
    """Project each uniform patch observable once for every job in a batch.

    Beta, times, and Hamiltonian coefficients are fixed for an instance.
    Use evaluate_many to share a projection across chain sizes and buffers.
    References use open-chain thermal patches, independently of the dynamics.
    """

    def __init__(self, beta, times, *, max_dynamic_width=8, max_thermal_width=10,
                 hx=.6, hz=.2, J=1., dynamics_method="auto"):
        times = _real_array(times, "times")
        if times.ndim != 1 or not times.size or times[0] < 0 or np.any(np.diff(times) <= 0):
            raise ValueError("Times must be finite, nonnegative, and strictly increasing")
        coefficients = _real_array([beta, hx, hz, J], "beta, hx, hz, J")
        if coefficients.shape != (4,) or coefficients[0] <= 0:
            raise ValueError("Beta must be positive and Hamiltonian parameters finite")
        for width, maximum in ((max_dynamic_width, 8), (max_thermal_width, 10)):
            if isinstance(width, bool) or not isinstance(width, Integral) or not 1 <= width <= maximum:
                raise ValueError(f"Set a positive integer maximum patch width of at most {maximum}")
        self.beta, self.hx, self.hz, self.J = map(float, coefficients)
        self.max_dynamic_width = max_dynamic_width
        self.max_thermal_width = max_thermal_width
        if dynamics_method not in ("auto", "kms", "direct"):
            raise ValueError("Set dynamics_method to auto, kms, or direct")
        if dynamics_method == "auto":
            # Keep the original method throughout the previous beta grid.
            dynamics_method = "kms" if self.beta <= 1.15 else "direct"
        self.dynamics_method = dynamics_method
        self.times = times.copy()
        self.times.flags.writeable = False
        self.diagnostics = {}

    def evaluate(self, theta, dynamics_buffer=3, thermal_buffer=4):
        """Evaluate one real Ry product-state angle vector and both baselines."""
        return self.evaluate_many([(theta, dynamics_buffer, thermal_buffer)])[0]

    def evaluate_many(self, jobs):
        """Evaluate a sequence of (theta, dynamics_buffer, thermal_buffer).

        Each result includes three (time, observable) moment arrays, the two
        (observable,) thermal reference vectors, and the Pauli specifications.
        A buffer of None requests the whole chain within the respective cap.
        """
        start_time = perf_counter()
        dynamic_groups = defaultdict(lambda: defaultdict(list))
        thermal_groups = defaultdict(lambda: defaultdict(list))
        results, input_angles = [], []
        for job, (angles, dynamics_buffer, thermal_buffer) in enumerate(jobs):
            theta = _real_array(angles, "theta").copy()
            if theta.ndim != 1 or not len(theta):
                raise ValueError("Each theta must be a single finite Ry angle vector")
            n = len(theta)
            specs, dynamics_intervals, _ = _layout(n, dynamics_buffer, None, self.max_dynamic_width)
            _, thermal_intervals, _ = _layout(n, thermal_buffer, specs, self.max_thermal_width)
            input_angles.append(theta)
            shape = (len(self.times), len(specs))
            results.append({
                "specs": specs,
                "moments": {name: np.zeros(shape) for name in ("nn", "zero", "mixed")},
                "own_targets": np.zeros(len(specs)),
                "thermal_targets": np.zeros(len(specs)),
                "diagnostics": {
                    "max_dynamic_width": max(end - start + 1 for start, end in dynamics_intervals),
                    "max_thermal_width": max(end - start + 1 for start, end in thermal_intervals),
                    "dynamic_full_chain_fraction": dynamics_intervals.count((0, n - 1)) / len(specs),
                    "thermal_full_chain_fraction": thermal_intervals.count((0, n - 1)) / len(specs),
                    "dynamics_method": self.dynamics_method,
                    "maximum_krylov_bound": 0.,
                    "maximum_direct_error_estimate": 0.,
                    "maximum_direct_projection_change": 0.,
                    "maximum_direct_quadrature_change": 0.,
                    "maximum_basis_size": 0,
                },
            })
            for index, spec in enumerate(specs):
                if not _real_observable(spec):
                    continue
                start, end = dynamics_intervals[index]
                width = end - start + 1
                relative = tuple((site - start, axis) for site, axis in spec)
                canonical, reflected = _canonical_spec(width, relative)
                local_angles = theta[start:end + 1]
                if reflected:
                    local_angles = local_angles[::-1]
                dynamic_groups[width][canonical].append((job, index, tuple(local_angles)))

                start, end = thermal_intervals[index]
                width = end - start + 1
                relative = tuple((site - start, axis) for site, axis in spec)
                canonical, _ = _canonical_spec(width, relative)
                thermal_groups[width][canonical].append((job, index))
        if not results:
            raise ValueError("Give at least one patch sweep job")

        self._dynamic_moments(dynamic_groups, results)
        self._thermal_moments(thermal_groups, results)
        for theta, result in zip(input_angles, results, strict=True):
            diagnostics = result["diagnostics"]
            if self.times[0] == 0:
                moments, specs = result["moments"], result["specs"]
                angles = np.stack((theta, np.zeros_like(theta)))
                initial = initial_moments(angles, np.zeros_like(angles), specs)
                measured = np.stack((moments["nn"][0], moments["zero"][0], moments["mixed"][0]))
                error = float(np.max(np.abs(measured - np.vstack((initial, np.zeros(len(specs)))))))
                if error > 1e-8:
                    raise ArithmeticError(f"Patch initial moment check failed by {error:.3g}")
                diagnostics["initial_moment_error"] = error
            diagnostics["patch_mismatch_rms"] = float(np.sqrt(np.mean(
                (result["own_targets"] - result["thermal_targets"]) ** 2)))
        self.diagnostics = {
            "dynamic_problem_count": len(dynamic_groups),
            "thermal_problem_count": len(thermal_groups),
            "projection_count": sum(map(len, dynamic_groups.values())),
            "thermal_observable_count": sum(map(len, thermal_groups.values())),
            "last_time": float(self.times[-1]),
            "dynamics_method": self.dynamics_method,
            "maximum_krylov_bound": max(r["diagnostics"]["maximum_krylov_bound"] for r in results),
            "maximum_direct_error_estimate": max(r["diagnostics"]["maximum_direct_error_estimate"] for r in results),
            "maximum_direct_projection_change": max(r["diagnostics"]["maximum_direct_projection_change"] for r in results),
            "maximum_direct_quadrature_change": max(r["diagnostics"]["maximum_direct_quadrature_change"] for r in results),
            "maximum_basis_size": max(r["diagnostics"]["maximum_basis_size"] for r in results),
            "wall_seconds": perf_counter() - start_time,
        }
        return results

    def _dynamic_moments(self, dynamic_groups, results):
        direct = self.dynamics_method == "direct"
        if direct:
            from .sweep_patch_direct import DirectPatch, direct_projection

        for width, observables in sorted(dynamic_groups.items()):
            problem_class = DirectPatch if direct else build_problem
            problem = problem_class(self.hx, [self.hz] * width, self.beta, self.J, self.max_dynamic_width)
            d = 2**width
            zeros = (0.,) * width
            local_angles = dict.fromkeys(row[2] for rows in observables.values() for row in rows)
            local_angles.setdefault(zeros, None)
            angles = np.asarray(list(local_angles))
            kets = product_kets(angles, np.zeros_like(angles), 0, width - 1).real @ problem.energy_vectors
            ket_indices = {key: i for i, key in enumerate(local_angles)}
            mixed_weights = np.full(d, 1. / d)
            if not direct:
                kets /= problem.gibbs_eigenvalues**.25
                mixed_weights /= np.diag(problem.scale)
            for spec, rows in observables.items():
                observable = _pauli_energy(spec, width, problem.energy_vectors)
                target = float(np.diag(observable).real @ problem.gibbs_eigenvalues)
                try:
                    if direct:
                        basis, coefficients, diagnostic = direct_projection(problem, observable, self.times)
                    else:
                        basis, coefficients, phase, diagnostic = projection_curve(problem, observable, self.times)
                        if phase != 1:
                            raise ArithmeticError("Expected a real, even-Y observable")
                except ArithmeticError as error:
                    raise ArithmeticError(
                        f"Patch projection failed at beta={self.beta:g}, width={width}, "
                        f"observable={spec}, t={self.times[-1]:g}: {error}"
                    ) from error
                used_angles = dict.fromkeys(row[2] for row in rows)
                used_angles.setdefault(zeros, None)
                output_indices = {key: i for i, key in enumerate(used_angles)}
                selected = kets[[ket_indices[key] for key in used_angles]]
                pure = _project_product_starts(basis, coefficients, selected)
                mixed = (mixed_weights @ basis[::d+1]) @ coefficients
                if (not np.isfinite(pure).all() or not np.isfinite(mixed).all()
                        or max(np.abs(pure).max(), np.abs(mixed).max()) > 1. + 1e-8):
                    raise ArithmeticError("A patch moment is outside the physical range")
                for job, index, theta in rows:
                    row = results[job]
                    row["own_targets"][index] = target
                    row["moments"]["nn"][:, index] = pure[output_indices[theta]]
                    row["moments"]["zero"][:, index] = pure[output_indices[zeros]]
                    row["moments"]["mixed"][:, index] = mixed
                    info = row["diagnostics"]
                    if direct:
                        for key in ("error_estimate", "projection_change", "quadrature_change"):
                            field = f"maximum_direct_{key}"
                            info[field] = max(info[field], diagnostic[key])
                    else:
                        info["maximum_krylov_bound"] = max(info["maximum_krylov_bound"],
                                                          diagnostic["max_error_bound_estimate"])
                    info["maximum_basis_size"] = max(info["maximum_basis_size"], diagnostic["iterations"])
                # Only the next canonical observable's basis must be kept in memory.
                del basis

    def _thermal_moments(self, thermal_groups, results):
        for width, observables in sorted(thermal_groups.items()):
            energies, vectors = np.linalg.eigh(_hamiltonian(self.hx, [self.hz]*width, self.J))
            probabilities = np.exp(-self.beta * (energies - energies[0]))
            probabilities /= probabilities.sum()
            for spec, rows in observables.items():
                permutation, signs, phase = _pauli_permutation(spec, width)
                diagonal = phase.real * np.einsum("ij,ij->j", vectors, (signs[:, None] * vectors)[permutation])
                target = float(diagonal @ probabilities)
                for job, index in rows:
                    results[job]["thermal_targets"][index] = target
