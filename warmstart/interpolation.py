"""Classical circular interpolation baselines without physics dependencies.

Fit only on the training split.  Inputs use the fixed physical domain, and
angles are interpolated through their cosine and sine rather than across a
chosen angular branch cut.  Hyperparameter selection belongs to validation.
"""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Real

import numpy as np
from scipy.interpolate import LinearNDInterpolator, RBFInterpolator
from scipy.spatial import cKDTree, QhullError


FEATURE_NAMES = ("hx_over_J", "hz_over_J", "beta_J")
_EMBEDDING_NORM_TOL = 1e-12


def _bounds_array(input_bounds: Mapping) -> np.ndarray:
    if not isinstance(input_bounds, Mapping) or set(input_bounds) != set(FEATURE_NAMES):
        raise ValueError(f"input_bounds must specify exactly {FEATURE_NAMES}")
    try:
        bounds = np.asarray([input_bounds[name] for name in FEATURE_NAMES])
        if bounds.dtype.kind not in "fiu":
            raise ValueError("bounds must be real numeric values")
        bounds = bounds.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("input_bounds must contain three real [lower, upper] pairs") from exc
    if bounds.shape != (3, 2) or not np.isfinite(bounds).all():
        raise ValueError("input_bounds must contain three finite [lower, upper] pairs")
    widths = bounds[:, 1] - bounds[:, 0]
    if np.any(widths <= 0) or not np.isfinite(widths).all():
        raise ValueError("each upper input bound must exceed its lower bound by a finite amount")
    return bounds


def _features_array(features: np.ndarray, bounds: np.ndarray, name: str) -> np.ndarray:
    values = np.asarray(features)
    if values.ndim != 2 or values.shape[1] != 3 or values.shape[0] == 0:
        raise ValueError(f"{name} must have nonempty shape (N, 3)")
    if values.dtype.kind not in "fiu":
        raise ValueError(f"{name} must contain real numeric values")
    values = np.array(values, dtype=np.float64, copy=True)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must be finite")
    if np.any(values < bounds[:, 0]) or np.any(values > bounds[:, 1]):
        raise ValueError(f"{name} lie outside input_bounds")
    return 2.0 * (values - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0]) - 1.0


def _wrap_angles(angles: np.ndarray) -> np.ndarray:
    return (angles + np.pi) % (2.0 * np.pi) - np.pi


class CircularInterpolator:
    """Interpolate unit-circle targets in a fixed normalized feature domain.

    ``method`` is ``'rbf'``, ``'linear'``, or ``'nearest'``.  The global RBF
    uses all training points and supports ``'thin_plate_spline'`` and
    ``'cubic'`` kernels with nonnegative scalar smoothing.  Both kernels
    include SciPy's default degree-one polynomial.  Linear interpolation
    uses a three-dimensional triangulation and nearest neighbors outside
    its convex hull.  RBF evaluation outside the training convex hull is
    allowed within the declared physical domain.

    Every method uses the same fixed normalization to [-1, 1].  Nearest
    neighbors are selected by Euclidean distance in these coordinates.
    An undefined circular direction (embedding norm <= 1e-12) or nonfinite
    interpolated embedding also triggers nearest-neighbor fallback.

    ``predict`` returns float64 angles in [-pi, pi).  ``fallback_count``
    counts rows replaced with nearest neighbors in the latest call; it is
    zero for the deliberately selected ``'nearest'`` baseline.  Geometry
    failures during fitting raise an error instead of changing the method.
    """

    def __init__(
        self,
        train_features: np.ndarray,
        train_angles: np.ndarray,
        input_bounds: dict,
        method: str = "rbf",
        kernel: str = "thin_plate_spline",
        smoothing: float = 0,
    ) -> None:
        if not isinstance(method, str) or method not in ("rbf", "linear", "nearest"):
            raise ValueError("method must be 'rbf', 'linear', or 'nearest'")
        if not isinstance(kernel, str) or kernel not in ("thin_plate_spline", "cubic"):
            raise ValueError("kernel must be 'thin_plate_spline' or 'cubic'")
        if isinstance(smoothing, (bool, np.bool_)) or not isinstance(smoothing, Real):
            raise ValueError("smoothing must be a finite nonnegative real scalar")
        if not np.isfinite(smoothing) or smoothing < 0:
            raise ValueError("smoothing must be a finite nonnegative real scalar")
        self.method = method
        self.kernel = kernel
        self.smoothing = float(smoothing)
        self.fallback_count = 0
        self._bounds = _bounds_array(input_bounds)
        self._train_features = _features_array(train_features, self._bounds, "train_features")
        angles = np.asarray(train_angles)
        if angles.shape != (len(self._train_features),) or angles.dtype.kind not in "fiu":
            raise ValueError("train_angles must be a real array of shape (N,) aligned with train_features")
        angles = np.array(angles, dtype=np.float64, copy=True)
        if not np.isfinite(angles).all():
            raise ValueError("train_angles must be finite")
        self._train_angles = _wrap_angles(angles)
        if len(np.unique(self._train_features, axis=0)) != len(self._train_features):
            raise ValueError("train_features must contain distinct rows")
        self._nearest = cKDTree(self._train_features)
        self._interpolator = None
        if method == "nearest":
            return
        polynomial = np.column_stack((np.ones(len(self._train_features)), self._train_features))
        if np.linalg.matrix_rank(polynomial) < 4:
            raise ValueError(f"{method} requires at least four affinely independent training points in 3D")
        embedding = np.column_stack((np.cos(self._train_angles), np.sin(self._train_angles)))
        try:
            if method == "rbf":
                self._interpolator = RBFInterpolator(
                    self._train_features, embedding, kernel=kernel, smoothing=self.smoothing
                )
            else:
                self._interpolator = LinearNDInterpolator(self._train_features, embedding)
        except (ValueError, np.linalg.LinAlgError, QhullError) as exc:
            raise ValueError(f"Cannot fit {method} circular interpolator: {exc}") from exc

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Predict angles for nonempty finite (N, 3) physical input triples."""
        self.fallback_count = 0
        normalized = _features_array(features, self._bounds, "features")
        if self.method == "nearest":
            indices = self._nearest.query(normalized)[1]
            return self._train_angles[indices].copy()
        embedding = np.asarray(self._interpolator(normalized), dtype=np.float64)
        norm = np.hypot(embedding[:, 0], embedding[:, 1])
        fallback = ~np.isfinite(embedding).all(axis=1) | (norm <= _EMBEDDING_NORM_TOL)
        angles = np.empty(len(normalized), dtype=np.float64)
        valid = ~fallback
        angles[valid] = _wrap_angles(np.arctan2(embedding[valid, 1], embedding[valid, 0]))
        self.fallback_count = int(np.count_nonzero(fallback))
        if self.fallback_count:
            indices = self._nearest.query(normalized[fallback])[1]
            angles[fallback] = self._train_angles[indices]
        return angles
