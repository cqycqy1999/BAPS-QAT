"""Qwen2-family model adapter."""

from __future__ import annotations

from baps_qat.core.registry import MODEL_REGISTRY
from baps_qat.models.adapter import HFBlockAdapter


@MODEL_REGISTRY.register("qwen2")
class Qwen2Adapter(HFBlockAdapter):
    """Adapter for Qwen2 causal language models."""

    block_paths = ("model.layers", "base_model.model.layers")
    embed_paths = ("model.embed_tokens", "base_model.model.embed_tokens")
    head_paths = ("lm_head",)

