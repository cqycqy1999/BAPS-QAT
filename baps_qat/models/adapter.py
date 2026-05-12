"""Common HuggingFace causal-LM adapter helpers."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from baps_qat.core.base import ModelAdapter


class HFBlockAdapter(ModelAdapter):
    """Base implementation for decoder-only HuggingFace model families."""

    block_paths: tuple[str, ...] = ("model.layers",)
    embed_paths: tuple[str, ...] = ("model.embed_tokens",)
    head_paths: tuple[str, ...] = ("lm_head",)

    def load(self, name_or_path: str, dtype: torch.dtype, device: torch.device | str) -> nn.Module:
        """Load a HuggingFace causal LM."""
        try:
            from transformers import AutoModelForCausalLM
        except ImportError as exc:
            raise ImportError("Model loading requires transformers") from exc
        model = AutoModelForCausalLM.from_pretrained(name_or_path, torch_dtype=dtype)
        return model.to(device)

    def get_blocks(self, model: nn.Module) -> list[nn.Module]:
        """Return decoder blocks from the first matching family path."""
        blocks = _get_nested_attr(model, self.block_paths)
        return list(blocks)

    def replace_block(self, model: nn.Module, idx: int, new_block: nn.Module) -> None:
        """Replace a decoder block in-place."""
        blocks = _get_nested_attr(model, self.block_paths)
        blocks[idx] = new_block

    def get_embed_and_head(self, model: nn.Module) -> tuple[nn.Module, nn.Module]:
        """Return embedding and LM head modules."""
        embed = _get_nested_attr(model, self.embed_paths)
        head = _get_nested_attr(model, self.head_paths)
        return embed, head

    def forward_block(self, block: nn.Module, hidden_states: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Run one block and normalize tuple outputs to a hidden-state tensor."""
        output = block(hidden_states, **kwargs)
        if isinstance(output, tuple):
            return output[0]
        if hasattr(output, "last_hidden_state"):
            return output.last_hidden_state
        return output


def _get_nested_attr(root: object, paths: tuple[str, ...]) -> Any:
    """Resolve the first dotted attribute path that exists."""
    for path in paths:
        current = root
        found = True
        for part in path.split("."):
            if not hasattr(current, part):
                found = False
                break
            current = getattr(current, part)
        if found:
            return current
    raise AttributeError(f"None of the attribute paths exist: {paths}")

