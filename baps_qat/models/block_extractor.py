"""Utilities for extracting, replacing, and freezing decoder blocks."""

from __future__ import annotations

from collections.abc import Iterator

import torch.nn as nn

from baps_qat.core.base import ModelAdapter


def extract_blocks(adapter: ModelAdapter, model: nn.Module, indices: list[int] | None = None) -> list[nn.Module]:
    """Extract decoder blocks by index.

    Args:
        adapter: Family adapter.
        model: Model containing decoder blocks.
        indices: Optional subset of indices. All blocks are returned when omitted.
    """
    blocks = adapter.get_blocks(model)
    if indices is None:
        return blocks
    return [blocks[idx] for idx in indices]


def replace_blocks(
    adapter: ModelAdapter,
    model: nn.Module,
    replacements: dict[int, nn.Module],
) -> None:
    """Replace multiple decoder blocks in-place."""
    for idx, block in replacements.items():
        adapter.replace_block(model, idx, block)


def iter_block_windows(num_blocks: int, window_size: int, stride: int) -> Iterator[list[int]]:
    """Yield block-index windows for local QAT."""
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    if stride <= 0:
        raise ValueError("stride must be positive")
    start = 0
    while start < num_blocks:
        end = min(start + window_size, num_blocks)
        yield list(range(start, end))
        if end == num_blocks:
            break
        start += stride


def freeze_except_blocks(model: nn.Module, trainable_blocks: list[nn.Module]) -> None:
    """Freeze all parameters except those inside the provided blocks."""
    trainable_ids = {id(param) for block in trainable_blocks for param in block.parameters()}
    for param in model.parameters():
        param.requires_grad = id(param) in trainable_ids

