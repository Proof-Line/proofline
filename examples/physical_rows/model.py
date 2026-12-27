"""Bind the normalization width at the query, not in the model definition."""

from __future__ import annotations

import torch
from torch.nn import functional as F


class ResidualNorm(torch.nn.Module):
    def forward(
        self, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor:
        return F.rms_norm(x + residual, x.shape[-1:], weight, 1e-5)


class CenteredNorm(torch.nn.Module):
    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
    ) -> torch.Tensor:
        return F.layer_norm(x + residual, x.shape[-1:], weight, bias, 1e-5)


class Probabilities(torch.nn.Module):
    def forward(self, x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        return torch.softmax(x + residual, dim=-1)
