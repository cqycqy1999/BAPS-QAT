import os

import pytest
import torch
import torch.nn as nn

from baps_qat.models.adapter import HFBlockAdapter
from baps_qat.models.block_extractor import (
    extract_blocks,
    freeze_except_blocks,
    iter_block_windows,
    replace_blocks,
)
from baps_qat.models.llama_adapter import LlamaAdapter
from baps_qat.quantization.qmodel_builder import QuantizedLinear, build_quantized_block


class ToyHFModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4)])
        self.model.embed_tokens = nn.Embedding(8, 4)
        self.lm_head = nn.Linear(4, 8)


def test_hf_adapter_and_block_extractor_contracts() -> None:
    adapter = HFBlockAdapter()
    model = ToyHFModel()
    assert len(adapter.get_blocks(model)) == 2

    replacement = nn.Linear(4, 4)
    adapter.replace_block(model, 0, replacement)
    assert adapter.get_blocks(model)[0] is replacement
    embed, head = adapter.get_embed_and_head(model)
    assert isinstance(embed, nn.Embedding)
    assert isinstance(head, nn.Linear)

    x = torch.randn(2, 4)
    assert adapter.forward_block(replacement, x).shape == x.shape

    blocks = extract_blocks(adapter, model, [0])
    assert blocks == [replacement]
    replace_blocks(adapter, model, {1: nn.Identity()})
    assert isinstance(adapter.get_blocks(model)[1], nn.Identity)
    assert list(iter_block_windows(5, window_size=2, stride=2)) == [[0, 1], [2, 3], [4]]

    freeze_except_blocks(model, [replacement])
    assert all(param.requires_grad for param in replacement.parameters())
    frozen_params = [param for block in adapter.get_blocks(model)[1:] for param in block.parameters()]
    assert all(not param.requires_grad for param in frozen_params)


def test_model_adapter_quantizer_integration_on_toy_block() -> None:
    torch.manual_seed(0)
    model = ToyHFModel()
    block = LlamaAdapter().get_blocks(model)[0]
    q_block = build_quantized_block(block, bits=4)
    assert any(isinstance(module, QuantizedLinear) for module in q_block.modules())

    x = torch.randn(3, 4)
    out_fp = block(x)
    out_q = q_block(x)
    rel_error = (out_fp - out_q).norm() / out_fp.norm().clamp_min(1e-8)
    assert not torch.allclose(out_fp, out_q)
    assert rel_error < 0.3


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("RUN_TINYLLAMA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="Set RUN_TINYLLAMA_TESTS=1 on GPU CI to run the real TinyLlama block test",
)
def test_quantize_real_tinyllama_block_smoke() -> None:
    transformers = pytest.importorskip("transformers")
    adapter = LlamaAdapter()
    model = adapter.load(
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        dtype=torch.float16,
        device="cuda",
    )
    block = adapter.get_blocks(model)[0].eval()
    q_block = build_quantized_block(block, bits=4).eval().to("cuda")
    x = torch.randn(1, 32, model.config.hidden_size, device="cuda", dtype=torch.float16)
    with torch.no_grad():
        out_fp = adapter.forward_block(block, x)
        out_q = adapter.forward_block(q_block, x)
    rel_error = (out_fp - out_q).norm() / out_fp.norm().clamp_min(1e-8)
    assert not torch.allclose(out_fp, out_q)
    assert rel_error < 0.3
    del transformers, model, q_block
