"""Multistart optimization of exact cached observables over product states."""

from dataclasses import dataclass
from numbers import Integral
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from ..angle_study.objective import _local_product


def _angles(value, n=None):
    angles = np.asarray(value)
    if (angles.ndim != 2 or angles.shape[1] != 2 or len(angles) < 1
            or (n is not None and len(angles) != n)
            or angles.dtype.kind not in "fiu" or not np.isfinite(angles).all()):
        raise ValueError("Angles must be finite real [site, (theta, phi)] values")
    return angles.astype(np.float64, copy=False)


def _wrap(angles):
    return (angles + np.pi) % (2 * np.pi) - np.pi


def _complex_product(angles, derivatives):
    """Ket and derivatives for cos(theta/2)|0> + exp(i phi)sin(theta/2)|1>."""
    theta, phi = angles.T
    cosine, sine, phase = np.cos(theta / 2), np.sin(theta / 2), np.exp(1j * phi)
    local = np.column_stack((cosine, phase * sine))
    prefix = [np.ones(1, dtype=np.complex128)]
    for amplitudes in local:
        prefix.append(np.multiply.outer(prefix[-1], amplitudes).reshape(-1))
    if not derivatives:
        return prefix[-1], None
    local_theta = 0.5 * np.column_stack((-sine, phase * cosine))
    local_phi = np.column_stack((np.zeros(len(angles)), 1j * local[:, 1]))
    changes = np.empty((len(angles), 2, len(prefix[-1])), dtype=np.complex128)
    suffix = np.ones(1, dtype=np.complex128)
    for site in range(len(angles) - 1, -1, -1):
        for parameter, local_changes in enumerate((local_theta, local_phi)):
            changes[site, parameter] = (
                prefix[site][:, None, None] * local_changes[site, None, :, None]
                * suffix[None, None, :]
            ).reshape(-1)
        suffix = np.multiply.outer(local[site], suffix).reshape(-1)
    return prefix[-1], changes.reshape(2 * len(angles), -1)


class ProductLoss:
    """Weighted square error for Hermitian observables in a common basis.

    Each component compares the signed expectation of one cached operator with
    its target. Set weights explicitly to combine observables at different
    times or include a slow-mode component. Weights default to 1/m and are
    otherwise used as supplied. For energy-basis operators, give eigenvectors
    as columns of `energy_vectors` in the computational basis.
    """

    def __init__(self, operators, target, weights=None, *, energy_vectors=None):
        operators = np.asarray(operators)
        if (operators.ndim != 3 or operators.shape[1] != operators.shape[2]
                or not len(operators) or operators.dtype.kind not in "fciu"):
            raise ValueError("Provide a nonempty array of Hermitian operators [observation, d, d]")
        self.d = int(operators.shape[1])
        self.n = self.d.bit_length() - 1
        if self.n < 1 or 2**self.n != self.d:
            raise ValueError("Operator dimension must be a positive power of two for a qubit chain")
        m = len(operators)
        self.target = self._vector(target, m, "target")
        self.weights = np.full(m, 1 / m) if weights is None else self._vector(weights, m, "weights")
        if (self.weights < 0).any() or not (self.weights > 0).any():
            raise ValueError("Weights must be nonnegative, with at least one strictly positive")

        self._diagonal = np.arange(self.d)
        self._upper = np.triu_indices(self.d, k=1)
        self._lower = self._upper[::-1]
        real_rows, imaginary_rows = [], []
        real, imaginary = [], []
        for index, operator in enumerate(operators):
            if not np.isfinite(operator).all():
                raise ValueError(f"Nonfinite cached observable {index}")
            if np.max(np.abs(operator - operator.conj().T)) > 1e-9 * max(1., np.max(np.abs(operator))):
                raise ValueError(f"Cached observable {index} is not Hermitian")
            top, bottom = operator[self._upper], operator[self._lower]
            re = np.concatenate((operator.diagonal().real, (top.real + bottom.real) / 2))
            im = (top.imag - bottom.imag) / 2
            if re.any():
                real_rows.append(index)
                real.append(re)
            if im.any():
                imaginary_rows.append(index)
                imaginary.append(im)
        off_diagonal_size = len(self._upper[0])
        self._real_rows = np.asarray(real_rows, dtype=np.int64)
        self._imaginary_rows = np.asarray(imaginary_rows, dtype=np.int64)
        self._real = np.asarray(real, dtype=np.float64).reshape(-1, self.d + off_diagonal_size)
        self._imaginary = np.asarray(imaginary, dtype=np.float64).reshape(-1, off_diagonal_size)

        self._vectors = None
        if energy_vectors is not None:
            basis = np.asarray(energy_vectors)
            if (basis.shape != (self.d, self.d) or basis.dtype.kind not in "fciu"
                    or not np.isfinite(basis).all()
                    or not np.allclose(basis.conj().T @ basis, np.eye(self.d), atol=1e-10, rtol=0)):
                raise ValueError("energy_vectors must be a unitary matrix of basis vectors")
            self._vectors = np.array(basis if basis.imag.any() else basis.real)
            self._analysis = self._vectors.conj().T.copy()

    @staticmethod
    def _vector(raw, m, name):
        values = np.asarray(raw)
        if values.shape != (m,) or values.dtype.kind not in "fiu" or not np.isfinite(values).all():
            raise ValueError(f"{name} must have {m} finite real components")
        return np.array(values, dtype=np.float64, copy=True)

    def _ket(self, angles, derivatives, vary_phi):
        # In the real Ry restriction, conjugation-odd operators vanish if the
        # cache basis is real. Keep their residuals in the objective.
        can_use_real = (not vary_phi and not angles[:, 1].any()
                        and (self._vectors is None or not np.iscomplexobj(self._vectors)))
        if can_use_real:
            theta = angles[:, 0]
            local = np.column_stack((np.cos(theta / 2), np.sin(theta / 2)))
            ket, changes = _local_product(local, derivatives)
        else:
            ket, changes = _complex_product(angles, derivatives)
            if derivatives and not vary_phi:
                changes = changes[::2]
        if self._vectors is not None:
            ket = self._analysis @ ket
            if derivatives:
                changes = changes @ self._analysis.T
        return ket, changes

    def _expectations(self, ket):
        i, j = self._upper
        density_ab = ket[i].conj() * ket[j]
        if np.iscomplexobj(ket):
            diagonal = ket.real**2 + ket.imag**2
        else:
            diagonal = ket**2
        observations = np.zeros(len(self.target))
        observations[self._real_rows] = self._real @ np.r_[diagonal, 2 * density_ab.real]
        if np.iscomplexobj(ket) and len(self._imaginary_rows):
            observations[self._imaginary_rows] += self._imaginary @ (-2 * density_ab.imag)
        return observations

    def features(self, angles):
        """Return the signed expectations of the cached operators in order."""
        ket, _ = self._ket(_angles(angles, self.n), derivatives=False, vary_phi=False)
        return self._expectations(ket)

    def value(self, angles):
        residual = self.features(angles) - self.target
        return float(residual @ (self.weights * residual))

    def value_and_grad(self, angles, *, vary_phi=True):
        """Return the loss and its derivatives, shape (n,2), in radians."""
        ket, changes = self._ket(_angles(angles, self.n), derivatives=True, vary_phi=vary_phi)
        residual = self._expectations(ket) - self.target
        weighted = self.weights * residual

        # If A=sum_i w_i r_i O_i, d(loss)=4 Re(<dpsi|A|psi>).
        combined_real = self._real.T @ weighted[self._real_rows]
        combined = np.empty((self.d, self.d), dtype=ket.dtype)
        upper = combined_real[self.d:]
        if np.iscomplexobj(ket) and len(self._imaginary_rows):
            upper = upper + 1j * (self._imaginary.T @ weighted[self._imaginary_rows])
        combined[self._upper] = upper
        combined[self._lower] = upper.conj()
        combined[self._diagonal, self._diagonal] = combined_real[:self.d]
        active_gradient = 4 * (changes.conj() @ (combined @ ket)).real
        if vary_phi:
            gradient = active_gradient.reshape(self.n, 2)
        else:
            gradient = np.column_stack((active_gradient, np.zeros(self.n)))
        return float(residual @ weighted), gradient


def make_starts(field_theta, seed, vary_phi=False, nested=None):
    """Six prespecified seeds; phase optimization replaces one with nested."""
    theta = np.asarray(field_theta, dtype=float)
    if theta.ndim != 1 or not len(theta) or not np.isfinite(theta).all():
        raise ValueError("field_theta must be a nonempty finite vector")
    n = len(theta)
    theta_seed, phase_seed = np.random.SeedSequence(seed).spawn(2)
    theta_rng, phase_rng = np.random.default_rng(theta_seed), np.random.default_rng(phase_seed)
    polar = {
        "field": theta,
        "plus": np.full(n, np.pi / 2),
        "perturbed_field": theta + theta_rng.normal(0., .45, n),
    }
    polar.update({f"random_{i}": theta_rng.uniform(-np.pi, np.pi, n) for i in range(3)})
    starts = {}
    for name, values in polar.items():
        use_phase = vary_phi and name not in ("field", "plus")
        phases = phase_rng.uniform(-np.pi, np.pi, n) if use_phase else np.zeros(n)
        starts[name] = np.column_stack((values, phases))
    if nested is not None:
        if not vary_phi:
            raise ValueError("The nested seed is only needed for the theta+phi search")
        planar = _angles(nested, n)
        if planar[:, 1].any():
            raise ValueError("The nested seed must come from the theta-only search")
        starts.pop("random_2")
        starts["nested_theta"] = planar.copy()
    return starts


@dataclass(frozen=True)
class OptimizationResult:
    angles: np.ndarray
    loss: float
    winning_start: str
    runs: tuple[dict, ...]
    evaluations: int
    seconds: float


class _BudgetReached(Exception):
    """Stop before exceeding the declared per-start evaluation budget."""


def optimize(loss, starts, *, vary_phi, max_evaluations=100, scale=1e5):
    """Retain the best feasible point visited, including all input seeds."""
    if (isinstance(max_evaluations, bool) or not isinstance(max_evaluations, Integral)
            or max_evaluations < 1 or not np.isfinite(scale) or scale <= 0 or not starts):
        raise ValueError("Need nonempty starts, a positive integer budget and a positive finite scale")
    before = perf_counter()
    runs = []
    for name, initial in starts.items():
        initial = _angles(initial, loss.n)
        if not vary_phi and initial[:, 1].any():
            raise ValueError("The theta-only optimization fixes all phi to zero")
        calls, best_value, best_angles, seed_value = 0, np.inf, None, None
        best_call, best_gradient_norm = None, None

        def query(active_angles):
            nonlocal calls, best_value, best_angles, seed_value, best_call, best_gradient_norm
            if calls >= max_evaluations:
                raise _BudgetReached
            if vary_phi:
                candidate = active_angles.reshape(loss.n, 2)
            else:
                candidate = np.column_stack((active_angles, np.zeros(loss.n)))
            value, gradient = loss.value_and_grad(candidate, vary_phi=vary_phi)
            active_gradient = gradient.reshape(-1) if vary_phi else gradient[:, 0]
            if not np.isfinite(value) or not np.isfinite(active_gradient).all():
                raise ArithmeticError("Nonfinite objective or derivative during product-state optimization")
            calls += 1
            if calls == 1:
                seed_value = value
            if value < best_value:
                best_angles, best_value = candidate.copy(), value
                best_call = calls
                best_gradient_norm = float(np.linalg.norm(active_gradient))
            return scale * value, scale * active_gradient

        seed = initial.reshape(-1) if vary_phi else initial[:, 0]
        try:
            solution = minimize(
                query, seed, method="L-BFGS-B", jac=True,
                options={"maxfun": max_evaluations, "maxiter": max_evaluations,
                         "ftol": 1e-13, "gtol": 1e-8},
            )
            converged, status = bool(solution.success), str(solution.message)
        except _BudgetReached:
            converged, status = False, "Hard value-and-gradient evaluation budget reached"
        runs.append({"start": name, "initial_angles": _wrap(initial).tolist(),
                     "initial_loss": float(seed_value), "best_angles": _wrap(best_angles).tolist(),
                     "loss": float(best_value), "best_call": best_call,
                     "best_gradient_norm": best_gradient_norm, "evaluations": calls,
                     "converged": converged, "status": status})
    winner = min(runs, key=lambda row: row["loss"])
    return OptimizationResult(np.array(winner["best_angles"]), winner["loss"], winner["start"],
                              tuple(runs), sum(row["evaluations"] for row in runs),
                              perf_counter() - before)
