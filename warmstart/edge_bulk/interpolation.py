"""Two-angle classical baselines built from the frozen circular interpolator.

Only caller-supplied training arrays are used for fitting. This module has no
dataset, checkpoint, or physics access. Both output components receive the
same interpolation settings, with separate cosine/sine embeddings.
"""

from __future__ import annotations

import numpy as np

from ..interpolation import CircularInterpolator


class TwoAngleInterpolator:
    """Predict [theta_edge, theta_bulk] using two circular interpolators.

    Inputs have shape (N, 3); training targets and predictions have shape
    (N, 2), ordered [edge, bulk]. The underlying interpolators enforce the
    fixed physical domain and return angles in [-pi, pi).

    ``component_fallback_counts`` reports {"edge": count, "bulk": count}
    for the latest prediction call. ``fallback_count`` is their sum: it
    counts component predictions, not unique rows, so a row can contribute
    twice. The deliberate nearest-neighbor method reports zero fallbacks.
    """

    def __init__(self, train_features: np.ndarray, train_angles: np.ndarray,
                 input_bounds: dict, method: str = "rbf",
                 kernel: str = "thin_plate_spline", smoothing: float = 0) -> None:
        features = np.asarray(train_features)
        if features.ndim != 2 or features.shape[1] != 3 or not len(features):
            raise ValueError("train_features must have nonempty shape (N, 3)")
        angles = np.asarray(train_angles)
        if angles.shape != (len(features), 2) or angles.dtype.kind not in "fiu":
            raise ValueError("train_angles must be a real array of shape (N, 2), ordered [edge, bulk]")
        angles = np.array(angles, dtype=np.float64, copy=True)
        if not np.isfinite(angles).all():
            raise ValueError("train_angles must be finite")
        self.method = method
        self.kernel = kernel
        self.smoothing = smoothing
        self.component_fallback_counts = {"edge": 0, "bulk": 0}
        self._components = tuple(
            CircularInterpolator(features, angles[:, column], input_bounds,
                                 method=method, kernel=kernel, smoothing=smoothing)
            for column in range(2))

    @property
    def fallback_count(self) -> int:
        """Total fallback component predictions; this is not a unique-row count."""
        return sum(self.component_fallback_counts.values())

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Return float64 (N, 2) angles and update per-component diagnostics."""
        self.component_fallback_counts = {"edge": 0, "bulk": 0}
        result = np.column_stack([component.predict(features) for component in self._components])
        self.component_fallback_counts = {
            name: int(component.fallback_count)
            for name, component in zip(("edge", "bulk"), self._components)}
        return result
