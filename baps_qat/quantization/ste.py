"""Straight-through estimator operations used by fake quantizers."""

from __future__ import annotations

import torch


def round_ste(x: torch.Tensor) -> torch.Tensor:
    """Round in the forward pass and use identity gradients in the backward pass."""
    return (x.round() - x).detach() + x


def clamp_ste(x: torch.Tensor, min_value: float, max_value: float) -> torch.Tensor:
    """Clamp in the forward pass while preserving in-range gradients."""
    return torch.clamp(x, min_value, max_value)

