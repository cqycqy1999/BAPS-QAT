"""Reconstruction and distillation losses for block-local QAT."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from baps_qat.core.base import LossFunction
from baps_qat.core.registry import LOSS_REGISTRY


@LOSS_REGISTRY.register("mse")
class MSEReconstructionLoss(LossFunction):
    """Mean-squared hidden-state reconstruction loss."""

    def __call__(self, student: torch.Tensor, teacher: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Compute MSE between student and teacher activations."""
        return F.mse_loss(student, teacher)


@LOSS_REGISTRY.register("fisher_mse")
class FisherMSELoss(LossFunction):
    """BRECQ-style Fisher-weighted reconstruction loss."""

    def __call__(self, student: torch.Tensor, teacher: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Compute weighted MSE using ``fisher`` when supplied."""
        fisher = kwargs.get("fisher")
        diff = (student - teacher).pow(2)
        if fisher is None:
            return diff.mean()
        weight = fisher.to(device=diff.device, dtype=diff.dtype)
        return (diff * weight).mean()


@LOSS_REGISTRY.register("kd")
class KDLoss(LossFunction):
    """KL-divergence distillation loss for logits."""

    def __init__(self, temperature: float = 1.0):
        """Initialize KD loss."""
        self.temperature = float(temperature)

    def __call__(self, student: torch.Tensor, teacher: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Compute temperature-scaled KL divergence."""
        temp = self.temperature
        student_log_probs = F.log_softmax(student / temp, dim=-1)
        teacher_probs = F.softmax(teacher / temp, dim=-1)
        return F.kl_div(student_log_probs, teacher_probs, reduction="batchmean") * (temp * temp)

