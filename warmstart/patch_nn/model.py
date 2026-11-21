"""Reflection-equivariant shared-chain angle predictor, using real CPU float64."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

RESIDUAL_SCALE = 2 ** -.5

class _MessageRound(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.self_map = nn.Linear(width, width, bias=True, dtype=torch.float64)
        self.neighbor_map = nn.Linear(width, width, bias=False, dtype=torch.float64)

    def forward(self, hidden):
        zero = torch.zeros_like(hidden[:, :1])
        left = torch.cat((zero, hidden[:, :-1]), dim=1)
        right = torch.cat((hidden[:, 1:], zero), dim=1)
        message = self.self_map(hidden) + self.neighbor_map((left + right) / 2)
        return (hidden + torch.tanh(message)) * RESIDUAL_SCALE


class ReflectionChainNN(nn.Module):
    """Predict one unbounded Ry angle per site, added to field alignment.

    ``forward`` accepts the fixed training interface [B,7]=[hx,hz0,...,hz5].
    ``forward_chain(hx[B],hz[B,n])`` uses the same shared weights at another
    length, but its existence is not evidence of accuracy or size transfer.
    Neighbor summation and shared maps make the model exactly reflection
    equivariant up to floating-point roundoff. Five rounds cover the n=6 path.
    """
    def __init__(self, input_bounds, width=32, depth=5):
        super().__init__()
        if isinstance(width, bool) or type(width) is not int or width < 1:
            raise ValueError("width must be a positive integer")
        if isinstance(depth, bool) or type(depth) is not int or depth < 1:
            raise ValueError("depth must be a positive integer")
        try:
            bounds = np.asarray([input_bounds["hx"], input_bounds["hz_sites"]], dtype=np.float64)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("input_bounds must supply hx and hz_sites [lower,upper]") from error
        if bounds.shape != (2, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
            raise ValueError("Input bounds must be finite increasing pairs")
        self.width, self.depth = width, depth
        self.input_bounds = {"hx": bounds[0].tolist(), "hz_sites": bounds[1].tolist()}
        self.register_buffer("bounds_low", torch.tensor(bounds[:, 0], dtype=torch.float64))
        self.register_buffer("bounds_high", torch.tensor(bounds[:, 1], dtype=torch.float64))
        self.encoder = nn.Linear(3, width, dtype=torch.float64)
        self.rounds = nn.ModuleList([_MessageRound(width) for _ in range(depth)])
        self.head = nn.Linear(width, 1, dtype=torch.float64)
        # Every seed begins at the physical field-aligned baseline. Other
        # weights are independently initialized, so learning remains seeded.
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    @property
    def architecture(self):
        return {"name": "reflection_chain", "width": self.width, "depth": self.depth,
                "dtype": "float64", "activation": "tanh", "residual_scale": RESIDUAL_SCALE}

    def forward(self, features):
        if not isinstance(features, torch.Tensor) or features.ndim != 2 or features.shape[1] != 7 or not len(features):
            raise ValueError("features must be a nonempty torch tensor of shape (B,7)")
        return self.forward_chain(features[:, 0], features[:, 1:])

    def forward_chain(self, hx, hz):
        if (not isinstance(hx, torch.Tensor) or not isinstance(hz, torch.Tensor)
                or hx.ndim != 1 or hz.ndim != 2 or len(hx) != len(hz) or not len(hx) or hz.shape[1] < 1
                or hx.is_complex() or hz.is_complex() or not torch.isfinite(hx).all() or not torch.isfinite(hz).all()):
            raise ValueError("hx[B] and hz[B,n] must be aligned finite real tensors")
        hx, hz = hx.to(dtype=self.bounds_low.dtype), hz.to(dtype=self.bounds_low.dtype)
        if hx.device != self.bounds_low.device or hz.device != self.bounds_low.device:
            raise ValueError("Inputs and model must be on the same device")
        normalized_hx = 2 * (hx - self.bounds_low[0]) / (self.bounds_high[0] - self.bounds_low[0]) - 1
        normalized_hz = 2 * (hz - self.bounds_low[1]) / (self.bounds_high[1] - self.bounds_low[1]) - 1
        degree = torch.full_like(hz, 2.)
        degree[:, 0] -= 1
        degree[:, -1] -= 1
        inputs = torch.stack((normalized_hx[:, None].expand_as(hz), normalized_hz, degree / 2), dim=-1)
        hidden = torch.tanh(self.encoder(inputs))
        for layer in self.rounds:
            hidden = layer(hidden)
        return torch.atan2(hx[:, None].expand_as(hz), hz) + self.head(hidden).squeeze(-1)


def circular_loss(prediction, target):
    if prediction.shape != target.shape or prediction.ndim != 2 or not prediction.numel():
        raise ValueError("Prediction and target must be aligned nonempty angle matrices")
    return (2 * torch.sin((prediction - target) / 2).square()).mean()


def load_model(checkpoint_path):
    checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("schema_version") != 1:
        raise ValueError("Unsupported checkpoint schema")
    architecture = checkpoint.get("architecture")
    if not isinstance(architecture, dict):
        raise ValueError("Checkpoint architecture is missing")
    model = ReflectionChainNN(checkpoint.get("input_bounds"), architecture.get("width"), architecture.get("depth"))
    if architecture != model.architecture:
        raise ValueError("Unsupported checkpoint architecture")
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, dict) or not all(isinstance(value, torch.Tensor) and value.dtype == torch.float64
                                            and torch.isfinite(value).all() for value in state.values()):
        raise ValueError("Checkpoint state_dict is missing or nonfinite")
    model.load_state_dict(state, strict=True)
    expected_low = torch.tensor([model.input_bounds["hx"][0], model.input_bounds["hz_sites"][0]], dtype=torch.float64)
    expected_high = torch.tensor([model.input_bounds["hx"][1], model.input_bounds["hz_sites"][1]], dtype=torch.float64)
    if not torch.equal(model.bounds_low, expected_low) or not torch.equal(model.bounds_high, expected_high):
        raise ValueError("Checkpoint normalization buffers disagree with declared bounds")
    model.eval()
    return model, {key: value for key, value in checkpoint.items() if key != "model_state_dict"}


def predict_angles(model, features):
    raw = np.asarray(features)
    if raw.dtype.kind not in "fiu" or raw.ndim != 2 or raw.shape[1] != 7 or not len(raw) or not np.isfinite(raw).all():
        raise ValueError("features must be a nonempty finite real array (B,7)")
    bounds = model.input_bounds
    if (np.any(raw[:, 0] < bounds["hx"][0]) or np.any(raw[:, 0] > bounds["hx"][1])
            or np.any(raw[:, 1:] < bounds["hz_sites"][0]) or np.any(raw[:, 1:] > bounds["hz_sites"][1])):
        raise ValueError("Prediction features lie outside the declared training bounds")
    with torch.no_grad():
        prediction = model(torch.as_tensor(raw, dtype=torch.float64, device=model.bounds_low.device))
    return prediction.detach().cpu().numpy().copy()
