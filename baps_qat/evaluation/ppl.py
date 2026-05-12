"""Perplexity evaluation for causal language models."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import torch

from baps_qat.selection.loss_collector import collect_doc_losses


def compute_perplexity(
    model: torch.nn.Module,
    tokenizer: Any,
    docs: Iterable[str],
    max_length: int = 2048,
    device: str | torch.device | None = None,
) -> dict[str, float]:
    """Compute mean token-normalized loss and perplexity."""
    records = collect_doc_losses(
        docs=docs,
        tokenizer=tokenizer,
        fp_model=model,
        quantized_models={},
        bits=[16],
        max_length=max_length,
        device=device,
    )
    losses = [record.losses[16] for record in records]
    mean_loss = float(sum(losses) / max(1, len(losses)))
    return {"loss": mean_loss, "ppl": float(math.exp(mean_loss)) if losses else float("inf")}

