"""Small shared-angle predictor with no simulator or spectral dependencies.

The network maps physical input triples to one unrestricted angle in radians.
Its fixed domain bounds travel with the weights as registered buffers, so
inference uses the same normalization as training.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import pickle

import numpy as np
import torch
from torch import nn


FEATURE_NAMES = ("hx_over_J", "hz_over_J", "beta_J")
ARCHITECTURE = {
    "layers": [3, 16, 16, 1],
    "hidden_activation": "tanh",
    "dtype": "float64",
}


def _validate_bounds(input_bounds: Mapping) -> np.ndarray:
    if not isinstance(input_bounds, Mapping) or set(input_bounds) != set(FEATURE_NAMES):
        raise ValueError(f"input_bounds must specify exactly {FEATURE_NAMES}")
    try:
        bounds = np.asarray([input_bounds[name] for name in FEATURE_NAMES])
        if np.iscomplexobj(bounds) or bounds.dtype.kind not in "fiu":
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


class SharedAngleMLP(nn.Module):
    """A 353-parameter ``3 -> 16 -> 16 -> 1`` tanh network.

    The constructor creates float64 parameters and buffers on CPU.  Inputs
    have shape ``(N, 3)`` in the order given by :data:`FEATURE_NAMES`; outputs
    have shape ``(N,)`` and are not wrapped or clipped.  The fixed physical
    domain is enforced, including at inference; no extrapolation is implied.
    """

    def __init__(self, input_bounds: dict) -> None:
        super().__init__()
        bounds = _validate_bounds(input_bounds)
        self.register_buffer("lower_bounds", torch.tensor(bounds[:, 0], dtype=torch.float64, device="cpu"))
        self.register_buffer("upper_bounds", torch.tensor(bounds[:, 1], dtype=torch.float64, device="cpu"))
        self.network = nn.Sequential(
            nn.Linear(3, 16, dtype=torch.float64, device="cpu"),
            nn.Tanh(),
            nn.Linear(16, 16, dtype=torch.float64, device="cpu"),
            nn.Tanh(),
            nn.Linear(16, 1, dtype=torch.float64, device="cpu"),
        )

    def normalize_features(self, raw_features: torch.Tensor) -> torch.Tensor:
        """Apply the stored domain map to [-1, 1] without fitting or clipping."""
        if not isinstance(raw_features, torch.Tensor) or not raw_features.is_floating_point():
            raise TypeError("raw_features must be a real floating-point torch.Tensor")
        if raw_features.ndim != 2 or raw_features.shape[1] != 3 or raw_features.shape[0] == 0:
            raise ValueError("raw_features must have nonempty shape (N, 3)")
        if raw_features.device != self.lower_bounds.device:
            raise ValueError("raw_features and the model must be on the same device")
        features = raw_features.to(dtype=self.lower_bounds.dtype)
        if not bool(torch.isfinite(features).all()):
            raise ValueError("raw_features must be finite")
        if bool(((features < self.lower_bounds) | (features > self.upper_bounds)).any()):
            raise ValueError("raw_features lie outside the model input bounds")
        return 2.0 * (features - self.lower_bounds) / (self.upper_bounds - self.lower_bounds) - 1.0

    def forward(self, raw_features: torch.Tensor) -> torch.Tensor:
        """Predict one shared Ry preparation angle per physical input triple."""
        return self.network(self.normalize_features(raw_features)).squeeze(-1)


def circular_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Return mean ``1-cos(pred-target)`` using its stable sine-squared form.

    The two tensors must have identical nonempty shapes.  Equivalent angles
    modulo 2*pi incur zero loss up to floating-point roundoff.  This loss
    measures teacher-angle agreement, not physical relaxation performance.
    """
    if not isinstance(pred, torch.Tensor) or not isinstance(target, torch.Tensor):
        raise TypeError("pred and target must be torch.Tensors")
    if not pred.is_floating_point() or not target.is_floating_point():
        raise TypeError("pred and target must have real floating-point dtypes")
    if pred.shape != target.shape or pred.numel() == 0:
        raise ValueError("pred and target must have identical nonempty shapes")
    if pred.device != target.device:
        raise ValueError("pred and target must be on the same device")
    delta = pred - target
    if not bool(torch.isfinite(delta).all()):
        raise ValueError("angle differences must be finite")
    return (2.0 * torch.sin(delta / 2.0).square()).mean()


def _builtin_metadata(value: object) -> bool:
    if value is None or type(value) in (str, bytes, bool, int, float):
        return True
    if type(value) in (list, tuple):
        return all(_builtin_metadata(item) for item in value)
    if type(value) is dict:
        return all(type(key) in (str, bytes, bool, int, float)
                   and _builtin_metadata(item) for key, item in value.items())
    return False


def load_model(checkpoint_path: str | Path) -> tuple[SharedAngleMLP, dict]:
    """Load a schema-v1 state-dict checkpoint safely on CPU in evaluation mode.

    This always uses ``torch.load(weights_only=True)`` and never falls back
    to unrestricted pickle loading.  Architecture, float64 weights, and
    normalization buffers must agree with checkpoint metadata.  The returned
    metadata contains every checkpoint entry except ``model_state_dict``.
    """
    try:
        checkpoint = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
    except (OSError, RuntimeError, ValueError, TypeError, pickle.UnpicklingError) as exc:
        raise ValueError(f"Cannot load weights-only checkpoint: {exc}") from exc
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint must be a dictionary")
    required = {"schema_version", "architecture", "input_bounds", "model_state_dict"}
    if not required <= checkpoint.keys():
        raise ValueError(f"checkpoint is missing keys: {sorted(required - checkpoint.keys())}")
    metadata = {key: value for key, value in checkpoint.items() if key != "model_state_dict"}
    if not _builtin_metadata(metadata):
        raise ValueError("checkpoint metadata must contain only built-in scalar/container values")
    if type(checkpoint["schema_version"]) is not int or checkpoint["schema_version"] != 1:
        raise ValueError("unsupported checkpoint schema_version; expected 1")
    if checkpoint["architecture"] != ARCHITECTURE:
        raise ValueError(f"unsupported checkpoint architecture; expected {ARCHITECTURE}")
    state = checkpoint["model_state_dict"]
    if not isinstance(state, Mapping):
        raise ValueError("model_state_dict must be a mapping of named tensors")
    # Constructing a restored model should not perturb a caller's RNG stream.
    with torch.random.fork_rng(devices=[]):
        model = SharedAngleMLP(checkpoint["input_bounds"])
    expected_state = model.state_dict()
    if set(state) != set(expected_state):
        raise ValueError("model_state_dict keys do not match the supported architecture")
    for name, tensor in state.items():
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float64:
            raise ValueError(f"model_state_dict[{name!r}] must be a float64 tensor")
        if tensor.shape != expected_state[name].shape or not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"model_state_dict[{name!r}] has an invalid shape or nonfinite values")
    for name in ("lower_bounds", "upper_bounds"):
        if not torch.equal(state[name], expected_state[name]):
            raise ValueError("checkpoint normalization buffers disagree with input_bounds metadata")
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, metadata


def predict_angles(model: SharedAngleMLP, features: np.ndarray) -> np.ndarray:
    """Predict from finite, in-domain ``(N, 3)`` features without physics calls.

    Returns a float64 NumPy array of unrestricted angles.  The model's prior
    training/evaluation flag is restored after inference.
    """
    if not isinstance(model, SharedAngleMLP):
        raise TypeError("model must be a SharedAngleMLP")
    raw = np.asarray(features)
    if raw.ndim != 2 or raw.shape[1] != 3 or raw.shape[0] == 0:
        raise ValueError("features must have nonempty shape (N, 3)")
    if raw.dtype.kind not in "fiu":
        raise TypeError("features must contain real numeric values")
    values = np.array(raw, dtype=np.float64, copy=True)
    if not np.isfinite(values).all():
        raise ValueError("features must be finite")
    tensor = torch.from_numpy(values).to(device=model.lower_bounds.device)
    was_training = model.training
    try:
        model.eval()
        with torch.inference_mode():
            predictions = model(tensor).cpu().numpy().copy()
    finally:
        model.train(was_training)
    if not np.isfinite(predictions).all():
        raise ValueError("model produced nonfinite predictions")
    return predictions
