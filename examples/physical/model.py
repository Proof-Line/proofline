"""A single semantic definition for inspecting physical kernel selection."""

from __future__ import annotations

import torch


class Projection(torch.nn.Module):
    def forward(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return torch.relu(x @ weight)
