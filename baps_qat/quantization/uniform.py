"""Uniform fake quantizer with EfficientQAT-style learnable step size."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from baps_qat.core.base import Quantizer
from baps_qat.core.registry import QUANTIZER_REGISTRY
from baps_qat.quantization.ste import round_ste


@QUANTIZER_REGISTRY.register("uniform")
class UniformQuantizer(nn.Module, Quantizer):
    """Learnable uniform fake quantizer for weights or activations."""

    def __init__(
        self,
        bits: int,
        group_size: int = -1,
        symmetric: bool = True,
        eps: float = 1e-8,
        **kw: Any,
    ):
        """Initialize the quantizer.

        Args:
            bits: Quantization bit width. Values >=16 act as identity.
            group_size: Future extension point for group-wise quantization.
            symmetric: Whether to use signed symmetric quantization.
            eps: Lower bound for the learnable scale.
            **kw: Ignored compatibility kwargs from YAML configs.
        """
        super().__init__()
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.symmetric = bool(symmetric)
        self.eps = float(eps)
        self.register_parameter("scale", nn.Parameter(torch.ones(())))
        self.register_buffer("zero_point", torch.zeros(()))

    def init_from_weight(self, w: torch.Tensor) -> None:
        """Initialize scale and zero-point from a tensor's observed range."""
        if self.bits >= 16:
            with torch.no_grad():
                self.scale.data = torch.ones((), device=w.device, dtype=w.dtype)
                self.zero_point.data = torch.zeros((), device=w.device, dtype=w.dtype)
            return

        with torch.no_grad():
            if self.symmetric:
                qmax = float(2 ** (self.bits - 1) - 1)
                max_abs = w.detach().abs().max().clamp_min(self.eps)
                scale = max_abs / qmax
                zero_point = torch.zeros((), device=w.device, dtype=w.dtype)
            else:
                qmin = 0.0
                qmax = float(2**self.bits - 1)
                w_min = w.detach().min()
                w_max = w.detach().max()
                scale = (w_max - w_min).clamp_min(self.eps) / (qmax - qmin)
                zero_point = torch.clamp(round_ste(qmin - w_min / scale), qmin, qmax)
            self.scale.data = scale.to(device=w.device, dtype=w.dtype).reshape(())
            self.zero_point.data = zero_point.to(device=w.device, dtype=w.dtype).reshape(())

    def quantize(self, x: torch.Tensor) -> torch.Tensor:
        """Fake-quantize a tensor with STE rounding."""
        if self.bits >= 16:
            return x
        scale = self.scale.to(device=x.device, dtype=x.dtype).clamp_min(self.eps)
        if self.symmetric:
            qmin = -(2 ** (self.bits - 1))
            qmax = 2 ** (self.bits - 1) - 1
            q = torch.clamp(round_ste(x / scale), qmin, qmax)
            return q * scale
        qmin = 0
        qmax = 2**self.bits - 1
        zero_point = self.zero_point.to(device=x.device, dtype=x.dtype)
        q = torch.clamp(round_ste(x / scale + zero_point), qmin, qmax)
        return (q - zero_point) * scale

    @property
    def learnable_params(self) -> list[torch.nn.Parameter]:
        """Return the learnable quantizer scale parameter."""
        return [self.scale]

    def extra_repr(self) -> str:
        """Return debug representation."""
        return f"bits={self.bits}, group_size={self.group_size}, symmetric={self.symmetric}"
