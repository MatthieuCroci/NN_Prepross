"""A shared chain network for classical Ising initialization probabilities."""

from __future__ import annotations

from math import isfinite

import torch
from torch import nn


class ClassicalChainNN(nn.Module):
    """Predict one spin-up probability per site on an open Ising chain.

    The inputs are float64 tensors with shapes (batch, sites) for the fields
    and (batch, sites - 1) for the bonds. All sites use the same learned maps.
    The two neighboring messages enter through their bond-weighted sum, so
    reversing the fields and bonds reverses the output probabilities.
    """

    def __init__(self, beta: float = 0.75):
        super().__init__()
        self.beta = float(beta)
        if not isfinite(self.beta) or self.beta < 0:
            raise ValueError("beta must be finite and nonnegative")

        width = 32
        self.encoder = nn.Linear(2, width, dtype=torch.float64)
        self.self_maps = nn.ModuleList(
            nn.Linear(width, width, dtype=torch.float64) for _ in range(3)
        )
        self.neighbor_maps = nn.ModuleList(
            nn.Linear(width, width, bias=False, dtype=torch.float64) for _ in range(3)
        )
        self.head = nn.Linear(width, 1, dtype=torch.float64)
        # Start at the noninteracting Gibbs product distribution. Training
        # learns a correction to its log odds using the interacting chain.
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, fields: torch.Tensor, couplings: torch.Tensor) -> torch.Tensor:
        if fields.ndim != 2 or not fields.shape[1]:
            raise ValueError("fields must have shape (batch, sites) with at least one site")
        if couplings.shape != (fields.shape[0], fields.shape[1] - 1):
            raise ValueError("couplings must have shape (batch, sites - 1)")

        degree = torch.ones_like(fields)
        degree[:, 0] -= 0.5
        degree[:, -1] -= 0.5
        # Scale the field to approximately [-1, 1] over the pilot interval.
        features = torch.stack(((fields - 0.2) / 0.1, degree), dim=-1)
        hidden = torch.tanh(self.encoder(features))
        bond_weights = couplings.unsqueeze(-1)
        zeros = torch.zeros_like(hidden[:, :1])
        for self_map, neighbor_map in zip(self.self_maps, self.neighbor_maps):
            from_left = torch.cat((zeros, bond_weights * hidden[:, :-1]), dim=1)
            from_right = torch.cat((bond_weights * hidden[:, 1:], zeros), dim=1)
            hidden = torch.tanh(self_map(hidden) + neighbor_map(from_left + from_right))

        correction = self.head(hidden).squeeze(-1)
        return torch.sigmoid(2 * self.beta * fields + correction)
