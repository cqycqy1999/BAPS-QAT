import torch
import torch.nn as nn

import baps_qat.quantization  # noqa: F401
from baps_qat.core.base import Quantizer
from baps_qat.core.registry import QUANTIZER_REGISTRY
from baps_qat.quantization.qmodel_builder import QuantizedLinear, build_quantized_model


class TinyBlockModel(nn.Module):
    def __init__(self, dim: int = 8):
        super().__init__()
        self.blocks = nn.ModuleList(
            [nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim)) for _ in range(2)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x


def test_uniform_quantizer_registry_and_grad() -> None:
    quantizer = QUANTIZER_REGISTRY.build(
        {"name": "uniform", "kwargs": {"bits": 4, "group_size": -1, "symmetric": True}}
    )
    assert isinstance(quantizer, Quantizer)
    x = torch.randn(4, 4, requires_grad=True)
    quantizer.init_from_weight(x)
    y = quantizer.quantize(x).sum()
    y.backward()
    assert x.grad is not None
    assert quantizer.learnable_params[0].grad is not None


def test_build_quantized_model_forward() -> None:
    model = TinyBlockModel()
    q_model = build_quantized_model(
        model,
        {"name": "uniform", "kwargs": {"bits": 4, "group_size": -1, "symmetric": True}},
    )
    assert any(isinstance(module, QuantizedLinear) for module in q_model.modules())
    x = torch.randn(2, 3, 8)
    y = q_model(x)
    assert y.shape == x.shape

