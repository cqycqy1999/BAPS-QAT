"""Typed data contracts for BAPS-QAT intermediate artifacts."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DocLossRecord:
    """Per-document normalized losses across bit widths."""

    doc_id: str
    text: str
    losses: dict[int, float]
    n_tokens: int


@dataclass
class BlockTrainResult:
    """Training metrics for one block or multi-block group."""

    block_indices: list[int]
    final_loss: float
    loss_curve: list[float]
    spike_count: int
    wall_time_sec: float

