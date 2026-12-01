"""Fit a shared local correction to the phase-balanced mean-field preparation.

Each row of an xz array is the (X,Z) Bloch vector of one mixed qubit in one
branch. A fair global spin flip generates the other branch. The training
targets are warm-start preparations produced by the fast-side teacher.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn


FEATURES = (
    "degree/4", "tanh(beta*g)", "tanh(beta*sum(J))", "mean(tanh(beta*J))",
    "std(tanh(beta*J))", "bond-weighted neighbour tanh(beta*g)",
    "mean-field X", "mean-field Z", "bond-weighted neighbour X",
    "bond-weighted neighbour Z",
)


@dataclass
class TrainingCase:
    J: np.ndarray
    g: np.ndarray
    beta: float
    mf_xz: np.ndarray
    teacher_xz: np.ndarray


def _branch(xz, n):
    a = np.array(xz, dtype=float, copy=True)
    if a.shape != (n, 2) or not np.isfinite(a).all():
        raise ValueError("Bloch vectors must form a finite n by 2 array")
    if (np.linalg.norm(a, axis=1) > 1 + 1e-8).any():
        raise ValueError("A local Bloch vector is longer than one")
    # A simultaneous sign change of all z components leaves the physical
    # state exactly invariant. Use a single convention for teacher imitation.
    if a[:, 1].sum() < 0:
        a[:, 1] *= -1
    return a


def _features(J, g, beta, mf_xz):
    J, g = np.asarray(J, dtype=float), np.asarray(g, dtype=float)
    if g.ndim != 1 or g.size == 0 or J.shape != (g.size, g.size):
        raise ValueError("Expected n fields and a symmetric n by n bond array")
    if (not np.isfinite(beta) or beta < 0 or not np.isfinite(g).all()
            or not np.isfinite(J).all() or (J < 0).any()
            or not np.allclose(J, J.T) or np.any(np.diag(J))):
        raise ValueError("Expected finite fields, nonnegative beta and symmetric ferromagnetic bonds")
    mf = _branch(mf_xz, g.size)
    degree = (J > 0).sum(axis=1)
    count = np.maximum(degree, 1)
    strength = J.sum(axis=1)
    weights = J / np.where(strength > 0, strength, 1)[:, None]
    thermal_J = np.tanh(beta * J)
    thermal_g = np.tanh(beta * g)
    average = thermal_J.sum(axis=1) / count
    variance = (thermal_J**2).sum(axis=1) / count - average**2
    f = np.column_stack((degree / 4, thermal_g, np.tanh(beta * strength),
                         average, np.sqrt(np.maximum(variance, 0)),
                         weights @ thermal_g, mf, weights @ mf))
    return f, mf


class LocalWarmStart(nn.Module):
    """Same nonlinear map at every site, invariant under relabeling its neighbours."""

    def __init__(self, width=12):
        super().__init__()
        self.width = width
        self.training_metadata = {}
        self.hidden = nn.Linear(len(FEATURES), width, dtype=torch.float64)
        self.head = nn.Linear(width, 2, dtype=torch.float64)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, features, mf):
        # r=tanh(|v|) enforces positive qubit density matrices for every input.
        # Invert this chart at mean field so zero correction recovers mean field.
        r = torch.linalg.vector_norm(mf, dim=1, keepdim=True)
        safe = r.clamp(max=1 - 1e-12)
        inverse = torch.where(r > 1e-8, torch.atanh(safe) / r.clamp(min=1e-15),
                              1 + r.square() / 3)
        vector = mf * inverse + self.head(torch.tanh(self.hidden(features)))
        length = torch.linalg.vector_norm(vector, dim=1, keepdim=True)
        factor = torch.where(length > 1e-8, torch.tanh(length) / length.clamp(min=1e-15),
                             1 - length.square() / 3)
        return factor * vector


def _tensor(a):
    # List transfer also works with the project's older CPU PyTorch build.
    return torch.tensor(a.tolist(), dtype=torch.float64)


def _pack(cases):
    features, bases, targets, weights = [], [], [], []
    for case in cases:
        f, mf = _features(case.J, case.g, case.beta, case.mf_xz)
        target = _branch(case.teacher_xz, len(mf))
        features.append(f)
        bases.append(mf)
        targets.append(target)
        # Give each example equal weight even when lattice sizes differ.
        weights.append(np.full((len(mf), 1), 1 / (len(mf) * len(cases))))
    return tuple(_tensor(np.concatenate(items)) for items in (features, bases, targets, weights))


def _loss(model, packed):
    f, mf, target, weights = packed
    return ((model(f, mf) - target).square() * weights).sum() / 2


def _hamiltonian_key(case):
    return (np.asarray(case.J, dtype="<f8").tobytes(),
            np.asarray(case.g, dtype="<f8").tobytes())


def fit_network(train, validation, *, beta_max, seed=1729, epochs=350, width=12,
                learning_rate=0.01):
    """Full-batch supervised fit. Select the epoch on separate fast Hamiltonians."""
    train, validation = list(train), list(validation)
    if not train or not validation or epochs < 1:
        raise ValueError("Provide nonempty training and validation sets and positive epochs")
    if (not np.isfinite(beta_max)
            or any(c.beta > beta_max + 1e-12 for c in [*train, *validation])):
        raise ValueError("A fit or selection case falls outside the declared fast-side domain")
    if {_hamiltonian_key(c) for c in train} & {_hamiltonian_key(c) for c in validation}:
        raise ValueError("Training and validation must use disjoint Hamiltonians")
    train_arrays, valid_arrays = _pack(train), _pack(validation)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = LocalWarmStart(width)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    with torch.no_grad():
        best_validation = _loss(model, valid_arrays).item()
        history = [{"epoch": 0, "train_mse": _loss(model, train_arrays).item(),
                    "validation_mse": best_validation}]
    best_epoch, best = 0, deepcopy(model.state_dict())
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        _loss(model, train_arrays).backward()
        optimizer.step()
        with torch.no_grad():
            score = _loss(model, valid_arrays).item()
            history.append({"epoch": epoch, "train_mse": _loss(model, train_arrays).item(),
                            "validation_mse": score})
        if score < best_validation:
            best_epoch, best_validation, best = epoch, score, deepcopy(model.state_dict())
    model.load_state_dict(best)
    model.eval()
    model.training_metadata = {
        "seed": seed, "epochs": epochs, "best_epoch": best_epoch,
        "best_validation_mse": best_validation, "beta_max": beta_max,
        "fit_betas": sorted({float(c.beta) for c in train}),
        "fit_sizes": sorted({len(c.g) for c in train}),
        "train_examples": len(train), "validation_examples": len(validation),
        "train_hamiltonians": len({_hamiltonian_key(c) for c in train}),
        "validation_hamiltonians": len({_hamiltonian_key(c) for c in validation}),
        "optimizer": "AdamW", "learning_rate": learning_rate, "weight_decay": 1e-4,
        "loss": "mean squared Bloch component error, equal weight per case",
        "width": width, "parameters": sum(p.numel() for p in model.parameters()),
        "features": list(FEATURES), "dtype": "float64",
    }
    return model, history


def predict(model, J, g, beta, mf_xz):
    f, mf = _features(J, g, beta, mf_xz)
    with torch.inference_mode():
        return np.array(model(_tensor(f), _tensor(mf)).tolist())


def save_model(model, path):
    torch.save({"version": 1, "width": model.width, "state": model.state_dict(),
                "training_metadata": model.training_metadata}, Path(path))


def load_model(path):
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if payload["version"] != 1:
        raise ValueError("Unknown square Ising checkpoint version")
    model = LocalWarmStart(payload["width"])
    model.load_state_dict(payload["state"])
    model.training_metadata = payload["training_metadata"]
    return model.eval()
