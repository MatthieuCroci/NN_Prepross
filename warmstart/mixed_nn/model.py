"""Reflection-equivariant mixed-length chain network, using CPU float64.

The pooled context is a fixed-dimensional summary, not an exact substitute for
global physical dynamics. Training at several lengths and supplying boundary
and length features are architectural choices whose accuracy must be tested.
"""
from __future__ import annotations

from numbers import Integral
from pathlib import Path
import warnings

import numpy as np
import torch
from torch import nn


RESIDUAL_SCALE = 2 ** -.5


class _MessageRound(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.self_map = nn.Linear(width, width, dtype=torch.float64)
        self.neighbor_map = nn.Linear(width, width, bias=False, dtype=torch.float64)

    def forward(self, hidden, context):
        zero = torch.zeros_like(hidden[:, :1])
        left = torch.cat((zero, hidden[:, :-1]), dim=1)
        right = torch.cat((hidden[:, 1:], zero), dim=1)
        message = self.self_map(hidden) + self.neighbor_map((left + right) / 2) + context[:, None, :]
        return (hidden + torch.tanh(message)) * RESIDUAL_SCALE


class MixedChainNN(nn.Module):
    """One unrestricted Ry angle per site, added to the local field angle.

    ``forward(features)`` accepts [B,n+1]=[hx,hz0,...,hz(n-1)], all of one n.
    ``forward_chain(hx,hz)`` accepts [B] and [B,n]. Internal normalization uses
    fixed declared bounds. The prediction wrapper enforces the declared domain.

    Each node receives normalized fields, degree/2, d/(1+d) for distance d to
    its nearer boundary, and normalized chain length. Mean pooling and shared
    site maps preserve reflection equivariance. Message maps differ by round;
    the two-layer context map is shared by all rounds. Width64/depth8 has74,817
    trainable parameters. A zero initial head gives exact field alignment.
    """

    def __init__(self, input_bounds, width=64, depth=8, size_bounds=(6, 20)):
        super().__init__()
        if (isinstance(width, bool) or not isinstance(width, Integral) or width < 1
                or isinstance(depth, bool) or not isinstance(depth, Integral) or depth < 1):
            raise ValueError("width and depth must be positive integers")
        if (not isinstance(size_bounds, (tuple, list)) or len(size_bounds) != 2
                or any(isinstance(x, bool) or not isinstance(x, Integral) for x in size_bounds)
                or not 1 <= size_bounds[0] < size_bounds[1]):
            raise ValueError("size_bounds must contain two increasing positive integers")
        try:
            bounds = np.asarray([input_bounds["hx"], input_bounds["hz_sites"]], dtype=np.float64)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("input_bounds must supply hx and hz_sites [lower,upper]") from error
        if bounds.shape != (2, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
            raise ValueError("Input bounds must be finite increasing pairs")
        self.width, self.depth = int(width), int(depth)
        self.size_bounds = [int(x) for x in size_bounds]
        self.input_bounds = {"hx": bounds[0].tolist(), "hz_sites": bounds[1].tolist()}
        self.training_sizes = []
        self.register_buffer("bounds_low", torch.tensor(bounds[:, 0], dtype=torch.float64))
        self.register_buffer("bounds_high", torch.tensor(bounds[:, 1], dtype=torch.float64))
        self.register_buffer("length_bounds", torch.tensor(self.size_bounds, dtype=torch.float64))
        self.encoder = nn.Linear(5, self.width, dtype=torch.float64)
        self.rounds = nn.ModuleList([_MessageRound(self.width) for _ in range(self.depth)])
        self.context = nn.Sequential(nn.Linear(self.width, self.width, dtype=torch.float64), nn.Tanh(),
                                     nn.Linear(self.width, self.width, dtype=torch.float64), nn.Tanh())
        self.head = nn.Linear(self.width, 1, dtype=torch.float64)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    @property
    def architecture(self):
        return {"name": "mixed_chain_context", "width": self.width, "depth": self.depth,
                "size_bounds": self.size_bounds.copy(), "dtype": "float64"}

    @property
    def model_details(self):
        return {"node_features": ["normalized_hx", "normalized_hz", "degree_over_two",
                                  "nearest_boundary_distance_over_one_plus_distance", "normalized_length"],
                "activation": "tanh", "neighbor_aggregation": "left_plus_right_divided_by_two",
                "context": "two_layer_mean_pooled_context_recomputed_each_round_shared_round_weights",
                "message_round_weights": "untied_across_rounds_shared_across_sites",
                "residual_scale": RESIDUAL_SCALE, "output": "field_angle_plus_unbounded_residual",
                "initial_output": "field_aligned", "reflection_equivariant": True}

    def forward(self, features):
        if (not isinstance(features, torch.Tensor) or features.ndim != 2
                or features.shape[1] < 2 or not len(features)):
            raise ValueError("features must be a nonempty tensor [B,n+1] with n>=1")
        return self.forward_chain(features[:, 0], features[:, 1:])

    def forward_chain(self, hx, hz):
        if (not isinstance(hx, torch.Tensor) or not isinstance(hz, torch.Tensor)
                or hx.ndim != 1 or hz.ndim != 2 or len(hx) != len(hz) or not len(hx) or hz.shape[1] < 1
                or hx.is_complex() or hz.is_complex() or not torch.isfinite(hx).all() or not torch.isfinite(hz).all()):
            raise ValueError("hx[B] and hz[B,n] must be finite aligned real tensors")
        if hx.device != self.bounds_low.device or hz.device != self.bounds_low.device:
            raise ValueError("Inputs and model must use the same device")
        hx, hz = hx.to(dtype=self.bounds_low.dtype), hz.to(dtype=self.bounds_low.dtype)
        n = hz.shape[1]
        normalized_hx = 2 * (hx - self.bounds_low[0]) / (self.bounds_high[0] - self.bounds_low[0]) - 1
        normalized_hz = 2 * (hz - self.bounds_low[1]) / (self.bounds_high[1] - self.bounds_low[1]) - 1
        degree = torch.full_like(hz, 2.)
        degree[:, 0] -= 1
        degree[:, -1] -= 1
        positions = torch.arange(n, dtype=hz.dtype, device=hz.device)
        distance = torch.minimum(positions, n - 1 - positions)
        boundary = (distance / (1 + distance))[None, :].expand_as(hz)
        length = 2 * (n - self.length_bounds[0]) / (self.length_bounds[1] - self.length_bounds[0]) - 1
        inputs = torch.stack((normalized_hx[:, None].expand_as(hz), normalized_hz, degree / 2,
                              boundary, length.expand_as(hz)), dim=-1)
        hidden = torch.tanh(self.encoder(inputs))
        for layer in self.rounds:
            hidden = layer(hidden, self.context(hidden.mean(dim=1)))
        return torch.atan2(hx[:, None].expand_as(hz), hz) + self.head(hidden).squeeze(-1)


def circular_loss(prediction, target):
    if prediction.shape != target.shape or prediction.ndim != 2 or not prediction.numel():
        raise ValueError("Prediction and target must be aligned nonempty angle matrices")
    return (2 * torch.sin((prediction - target) / 2).square()).mean()


def load_model(checkpoint_path):
    checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("schema_version") != 1:
        raise ValueError("Unsupported mixed-network checkpoint schema")
    architecture = checkpoint.get("architecture")
    if not isinstance(architecture, dict):
        raise ValueError("Checkpoint architecture is missing")
    model = MixedChainNN(checkpoint.get("input_bounds"), architecture.get("width"),
                         architecture.get("depth"), architecture.get("size_bounds"))
    if architecture != model.architecture or checkpoint.get("model_details", model.model_details) != model.model_details:
        raise ValueError("Unsupported mixed-network architecture or fixed feature/context conventions")
    state = checkpoint.get("model_state_dict")
    if (not isinstance(state, dict) or not state
            or not all(isinstance(value, torch.Tensor) and value.dtype == torch.float64 and torch.isfinite(value).all()
                       for value in state.values())):
        raise ValueError("Checkpoint requires finite float64 model tensors")
    model.load_state_dict(state, strict=True)
    expected_low = torch.tensor([model.input_bounds["hx"][0], model.input_bounds["hz_sites"][0]], dtype=torch.float64)
    expected_high = torch.tensor([model.input_bounds["hx"][1], model.input_bounds["hz_sites"][1]], dtype=torch.float64)
    if (not torch.equal(model.bounds_low, expected_low) or not torch.equal(model.bounds_high, expected_high)
            or not torch.equal(model.length_bounds, torch.tensor(model.size_bounds, dtype=torch.float64))):
        raise ValueError("Checkpoint normalization buffers disagree with declared bounds")
    sizes = checkpoint.get("training_sizes", [])
    if (not isinstance(sizes, list) or len(set(sizes)) != len(sizes)
            or any(type(n) is not int or not model.size_bounds[0] <= n <= model.size_bounds[1] for n in sizes)):
        raise ValueError("Invalid checkpoint training_sizes")
    model.training_sizes = sizes.copy()
    model.eval()
    return model, {key: value for key, value in checkpoint.items() if key != "model_state_dict"}


def predict_angles(model, features, allow_extrapolation=False):
    raw = np.asarray(features)
    if (raw.dtype.kind not in "fiu" or raw.ndim != 2 or raw.shape[1] < 2 or not len(raw)
            or not np.isfinite(raw).all()):
        raise ValueError("features must be a nonempty finite real array [B,n+1]")
    if type(allow_extrapolation) is not bool:
        raise ValueError("allow_extrapolation must be a boolean")
    bounds, n = model.input_bounds, raw.shape[1] - 1
    departures = []
    if not model.size_bounds[0] <= n <= model.size_bounds[1]:
        departures.append(f"n={n} outside {model.size_bounds}")
    if np.any(raw[:, 0] < bounds["hx"][0]) or np.any(raw[:, 0] > bounds["hx"][1]):
        departures.append("hx outside declared bounds")
    if np.any(raw[:, 1:] < bounds["hz_sites"][0]) or np.any(raw[:, 1:] > bounds["hz_sites"][1]):
        departures.append("site fields outside declared bounds")
    if departures:
        message = "; ".join(departures)
        if not allow_extrapolation:
            raise ValueError(message + "; extrapolation requires an explicit flag")
        warnings.warn("Unvalidated extrapolation: " + message, RuntimeWarning, stacklevel=2)
    with torch.no_grad():
        prediction = model(torch.as_tensor(np.array(raw, dtype=np.float64, copy=True),
                                           dtype=torch.float64, device=model.bounds_low.device))
    return prediction.detach().cpu().numpy().copy()
