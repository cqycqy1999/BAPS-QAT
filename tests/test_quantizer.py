import torch
import torch.nn as nn

import baps_qat.quantization  # noqa: F401
from baps_qat.core.base import Quantizer
from baps_qat.core.registry import QUANTIZER_REGISTRY
from baps_qat.quantization.gptq import GPTQQuantizer
from baps_qat.quantization.qmodel_builder import (
    QuantizedLinear,
    build_quantized_block,
    build_quantized_model,
    collect_quantizer_params,
)
from baps_qat.quantization.ste import clamp_ste
from baps_qat.quantization.uniform import UniformQuantizer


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


def test_uniform_quantizer_symmetric_matches_manual_values() -> None:
    quantizer = UniformQuantizer(bits=4, group_size=-1, symmetric=True)
    x = torch.linspace(-1.0, 1.0, 256)
    quantizer.scale.data.fill_(0.25)

    qmin = -8
    qmax = 7
    expected = torch.clamp(torch.round(x / 0.25), qmin, qmax) * 0.25

    assert torch.allclose(quantizer.quantize(x), expected)


def test_uniform_quantizer_asymmetric_matches_manual_values() -> None:
    quantizer = UniformQuantizer(bits=2, group_size=-1, symmetric=False)
    x = torch.tensor([-1.0, -0.75, -0.2, 0.2, 0.8, 1.0])
    quantizer.scale.data.fill_(0.5)
    quantizer.zero_point.data.fill_(2.0)

    expected = (torch.clamp(torch.round(x / 0.5 + 2.0), 0, 3) - 2.0) * 0.5

    assert torch.allclose(quantizer.quantize(x), expected)


def test_uniform_quantizer_identity_and_init_paths() -> None:
    x = torch.linspace(-1.0, 1.0, 8)
    fp_quantizer = UniformQuantizer(bits=16, group_size=-1, symmetric=True)
    fp_quantizer.init_from_weight(x)
    assert torch.allclose(fp_quantizer.quantize(x), x)

    asym = UniformQuantizer(bits=3, group_size=-1, symmetric=False)
    asym.init_from_weight(torch.tensor([-2.0, 0.0, 2.0]))
    assert asym.scale.item() > 0
    assert 0 <= asym.zero_point.item() <= 7


def test_clamp_ste_and_gptq_shim() -> None:
    x = torch.tensor([-2.0, 0.5, 3.0])
    assert torch.equal(clamp_ste(x, -1.0, 1.0), torch.tensor([-1.0, 0.5, 1.0]))
    quantizer = GPTQQuantizer(bits=4, damping=0.05)
    assert quantizer.damping == 0.05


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
    assert collect_quantizer_params(q_model)


def test_build_quantized_block_forward_differs_from_fp() -> None:
    torch.manual_seed(0)
    block = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 8))
    q_block = build_quantized_block(block, bits=3, symmetric=True)
    x = torch.randn(2, 4, 8)
    out_fp = block(x)
    out_q = q_block(x)
    rel_error = (out_fp - out_q).norm() / out_fp.norm().clamp_min(1e-8)
    assert not torch.allclose(out_fp, out_q)
    assert rel_error < 0.5
