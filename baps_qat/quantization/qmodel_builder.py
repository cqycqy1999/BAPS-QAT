"""Build quantized model copies by recursively wrapping linear layers."""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from baps_qat.core.registry import QUANTIZER_REGISTRY
from baps_qat.quantization.uniform import UniformQuantizer


class QuantizedLinear(nn.Module):
    """Linear layer with fake-quantized weights and optional activation quantization."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        weight_quantizer: UniformQuantizer | None = None,
        activation_quantizer: UniformQuantizer | None = None,
    ):
        """Create a quantized linear layer."""
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None
        self.weight_quantizer = weight_quantizer or UniformQuantizer(bits=4, group_size=-1, symmetric=True)
        self.activation_quantizer = activation_quantizer
        self.reset_parameters()

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        weight_quantizer: UniformQuantizer,
        activation_quantizer: UniformQuantizer | None = None,
    ) -> "QuantizedLinear":
        """Create a quantized wrapper initialized from a full-precision linear layer."""
        wrapped = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            bias=linear.bias is not None,
            weight_quantizer=weight_quantizer,
            activation_quantizer=activation_quantizer,
        )
        wrapped = wrapped.to(device=linear.weight.device, dtype=linear.weight.dtype)
        wrapped.weight.data.copy_(linear.weight.data)
        if linear.bias is not None and wrapped.bias is not None:
            wrapped.bias.data.copy_(linear.bias.data)
        wrapped.weight_quantizer.init_from_weight(wrapped.weight.data)
        return wrapped

    def reset_parameters(self) -> None:
        """Initialize parameters like ``nn.Linear``."""
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / fan_in**0.5 if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply optional activation fake quantization and quantized weights."""
        if self.activation_quantizer is not None:
            x = self.activation_quantizer.quantize(x)
        weight = self.weight_quantizer.quantize(self.weight)
        return F.linear(x, weight, self.bias)


def build_quantized_model(
    model: nn.Module,
    quantizer_cfg: dict[str, Any] | None = None,
    inplace: bool = False,
    skip_lm_head: bool = True,
) -> nn.Module:
    """Return a model whose ``nn.Linear`` modules are replaced by ``QuantizedLinear``.

    Args:
        model: Full-precision source model.
        quantizer_cfg: Registry config for the weight quantizer. ``kwargs`` may
            include ``activation_bits`` for activation fake quantization.
        inplace: Modify the given model when true; otherwise use ``deepcopy``.
        skip_lm_head: Keep modules named ``lm_head`` in full precision.
    """
    q_model = model if inplace else copy.deepcopy(model)
    cfg = quantizer_cfg or {"name": "uniform", "kwargs": {"bits": 4, "group_size": -1, "symmetric": True}}
    _replace_linears(q_model, cfg, skip_lm_head=skip_lm_head)
    return q_model


def build_quantized_block(
    block: nn.Module,
    bits: int = 4,
    quantizer_name: str = "uniform",
    group_size: int = -1,
    symmetric: bool = True,
    activation_bits: int = 16,
    inplace: bool = False,
    **kwargs: Any,
) -> nn.Module:
    """Return a quantized copy of one decoder block.

    Args:
        block: Full-precision block to wrap.
        bits: Weight bit width.
        quantizer_name: Registry key for the weight quantizer.
        group_size: Quantization group size.
        symmetric: Whether to use symmetric quantization.
        activation_bits: Optional activation bit width.
        inplace: Modify ``block`` when true.
        **kwargs: Extra quantizer kwargs.
    """
    cfg = {
        "name": quantizer_name,
        "kwargs": {
            "bits": bits,
            "group_size": group_size,
            "symmetric": symmetric,
            "activation_bits": activation_bits,
            **kwargs,
        },
    }
    if isinstance(block, nn.Linear):
        source = block if inplace else copy.deepcopy(block)
        weight_quantizer = QUANTIZER_REGISTRY.build(
            {
                "name": quantizer_name,
                "kwargs": {
                    "bits": bits,
                    "group_size": group_size,
                    "symmetric": symmetric,
                    **kwargs,
                },
            }
        )
        activation_quantizer = None
        if int(activation_bits) < 16:
            activation_quantizer = QUANTIZER_REGISTRY.build(
                {"name": "uniform", "kwargs": {"bits": int(activation_bits), "group_size": -1}}
            )
        return QuantizedLinear.from_linear(
            source,
            weight_quantizer=weight_quantizer,
            activation_quantizer=activation_quantizer,
        )

    q_block = block if inplace else copy.deepcopy(block)
    _replace_linears(q_block, cfg, skip_lm_head=False)
    return q_block


def collect_quantizer_params(model: nn.Module) -> list[nn.Parameter]:
    """Collect learnable quantizer parameters from a wrapped model."""
    params: list[nn.Parameter] = []
    for module in model.modules():
        if isinstance(module, QuantizedLinear):
            params.extend(module.weight_quantizer.learnable_params)
            if module.activation_quantizer is not None:
                params.extend(module.activation_quantizer.learnable_params)
    return params


def _replace_linears(module: nn.Module, cfg: dict[str, Any], skip_lm_head: bool) -> None:
    """Recursively replace linear children."""
    for name, child in list(module.named_children()):
        if skip_lm_head and name == "lm_head":
            continue
        if isinstance(child, nn.Linear):
            kwargs = dict(cfg.get("kwargs", {}))
            bits = int(kwargs.pop("bits")) if "bits" in kwargs else int(kwargs.pop("weight_bits", 4))
            activation_bits = kwargs.pop("activation_bits", kwargs.pop("act_bits", 16))
            weight_cfg = {"name": cfg.get("name", "uniform"), "kwargs": {"bits": bits, **kwargs}}
            weight_quantizer = QUANTIZER_REGISTRY.build(weight_cfg)
            activation_quantizer = None
            if int(activation_bits) < 16:
                activation_quantizer = QUANTIZER_REGISTRY.build(
                    {"name": "uniform", "kwargs": {"bits": int(activation_bits), "group_size": -1}}
                )
            setattr(
                module,
                name,
                QuantizedLinear.from_linear(
                    child,
                    weight_quantizer=weight_quantizer,
                    activation_quantizer=activation_quantizer,
                ),
            )
        else:
            _replace_linears(child, cfg, skip_lm_head=skip_lm_head)
