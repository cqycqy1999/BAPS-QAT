"""Collect per-document normalized losses across full-precision and bit-width models."""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from baps_qat.core.types import DocLossRecord
from baps_qat.data.corpus import CorpusDocument
from baps_qat.utils.io import read_jsonl, write_jsonl


def collect_doc_losses(
    docs: Iterable[str | CorpusDocument],
    tokenizer: Any,
    fp_model: torch.nn.Module,
    quantized_models: dict[int, torch.nn.Module],
    bits: Sequence[int] | None = None,
    max_length: int = 2048,
    device: str | torch.device | None = None,
) -> Iterator[DocLossRecord]:
    """Collect normalized language-model losses for each document.

    Args:
        docs: Streaming document input.
        tokenizer: HuggingFace-style tokenizer.
        fp_model: Full-precision teacher used for bit ``16``.
        quantized_models: Mapping from bit width to quantized model.
        bits: Bit widths to evaluate. Defaults to union of ``16`` and
            ``quantized_models`` keys.
        max_length: Tokenizer truncation length.
        device: Optional device override.
    """
    eval_bits = list(bits) if bits is not None else sorted(set(quantized_models) | {16}, reverse=True)
    model_by_bit = {16: fp_model, **quantized_models}
    resolved_device = torch.device(device) if device is not None else _infer_device(fp_model)
    for model in model_by_bit.values():
        model.eval()
    for idx, doc in enumerate(docs):
        doc_id, text = _doc_fields(doc, idx)
        encoded = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            add_special_tokens=True,
        )
        input_ids = encoded["input_ids"].to(resolved_device)
        if input_ids.numel() < 2:
            continue
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(resolved_device)
        losses: dict[int, float] = {}
        for bit in eval_bits:
            model = model_by_bit[int(bit)].to(resolved_device)
            losses[int(bit)] = _normalized_lm_loss(model, input_ids, attention_mask)
        yield DocLossRecord(doc_id=doc_id, text=text, losses=losses, n_tokens=int(input_ids.shape[-1]))


def save_loss_records(records: Iterable[DocLossRecord], path: str | Path) -> None:
    """Save loss records as JSONL or Parquet based on suffix."""
    target = Path(path)
    if target.suffix == ".parquet":
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError("Saving parquet loss records requires pandas/pyarrow") from exc
        rows = [
            {
                "doc_id": record.doc_id,
                "text": record.text,
                "losses": {str(key): value for key, value in record.losses.items()},
                "n_tokens": record.n_tokens,
            }
            for record in records
        ]
        target.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(target)
    else:
        write_jsonl(records, target)


def load_loss_records(path: str | Path) -> Iterator[DocLossRecord]:
    """Stream loss records from JSONL or Parquet."""
    source = Path(path)
    if source.suffix == ".parquet":
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError("Reading parquet loss records requires pandas/pyarrow") from exc
        frame = pd.read_parquet(source)
        for row in frame.to_dict(orient="records"):
            yield _record_from_mapping(row)
    else:
        for row in read_jsonl(source):
            yield _record_from_mapping(row)


def _normalized_lm_loss(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
) -> float:
    """Compute per-token causal LM cross entropy."""
    with torch.no_grad():
        try:
            output = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
            loss = getattr(output, "loss", None)
            if loss is not None and math.isfinite(float(loss.detach().cpu())):
                return float(loss.detach().cpu())
            logits = getattr(output, "logits", output[0] if isinstance(output, tuple) else output)
        except TypeError:
            output = model(input_ids)
            logits = getattr(output, "logits", output[0] if isinstance(output, tuple) else output)
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = input_ids[..., 1:].contiguous()
        loss_tensor = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="mean",
        )
        return float(loss_tensor.detach().cpu())


def _infer_device(model: torch.nn.Module) -> torch.device:
    """Infer a model device with a CPU fallback."""
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _doc_fields(doc: str | CorpusDocument, idx: int) -> tuple[str, str]:
    """Normalize document inputs to id/text fields."""
    if isinstance(doc, CorpusDocument):
        return doc.doc_id, doc.text
    return str(idx), doc


def _record_from_mapping(row: dict[str, Any]) -> DocLossRecord:
    """Build a ``DocLossRecord`` from JSON/Parquet mappings."""
    return DocLossRecord(
        doc_id=str(row["doc_id"]),
        text=str(row["text"]),
        losses={int(key): float(value) for key, value in dict(row["losses"]).items()},
        n_tokens=int(row["n_tokens"]),
    )

