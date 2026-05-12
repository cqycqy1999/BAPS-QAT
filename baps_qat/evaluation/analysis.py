"""Diagnostic functions used for BAPS-QAT paper figures."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from baps_qat.core.types import DocLossRecord
from baps_qat.evaluation.loss_spike import detect_loss_spikes
from baps_qat.selection.metrics import jaccard_at_k, pearson, rankdata, spearman
from baps_qat.utils.io import save_json


def loss_distribution_across_bits(
    records: Iterable[DocLossRecord | dict[str, Any]],
    output_path: str | Path,
) -> dict[str, Any]:
    """Summarize loss distributions and FP-vs-INT divergence per bit.

    Args:
        records: Loss records.
        output_path: JSON path for the returned summary.

    Returns:
        Histogram, variance, IQR, and KL-to-FP summaries keyed by bit width.
    """
    normalized = list(_records(records))
    by_bit = _losses_by_bit(normalized)
    bits = sorted(by_bit)
    fp_bit = max(bits)
    fp_values = np.asarray(by_bit[fp_bit], dtype=float)
    summary: dict[str, Any] = {"fp_bit": fp_bit, "bits": {}}
    global_min = min(float(np.min(values)) for values in by_bit.values())
    global_max = max(float(np.max(values)) for values in by_bit.values())
    bins = np.linspace(global_min, global_max + 1e-12, 31)
    fp_hist = _smooth_hist(fp_values, bins)
    for bit in bits:
        values = np.asarray(by_bit[bit], dtype=float)
        hist = _smooth_hist(values, bins)
        summary["bits"][str(bit)] = {
            "histogram": hist.tolist(),
            "bin_edges": bins.tolist(),
            "variance": float(np.var(values)),
            "iqr": float(np.percentile(values, 75) - np.percentile(values, 25)),
            "kl_fp_to_bit": float(np.sum(fp_hist * np.log(fp_hist / hist))),
        }
    save_json(summary, output_path)
    return summary


def ranking_stability(
    records: Iterable[DocLossRecord | dict[str, Any]],
    top_k: int = 1000,
) -> dict[str, Any]:
    """Compare FP-loss ranking against each INT-bit loss ranking."""
    normalized = list(_records(records))
    by_bit = _losses_by_bit(normalized)
    bits = sorted(by_bit)
    fp_bit = max(bits)
    fp_values = by_bit[fp_bit]
    result: dict[str, Any] = {"fp_bit": fp_bit, "bits": {}}
    for bit in bits:
        if bit == fp_bit:
            continue
        values = by_bit[bit]
        result["bits"][str(bit)] = {
            "spearman": spearman(fp_values, values),
            "kendall_tau": kendall_tau(fp_values, values),
            "pearson": pearson(fp_values, values),
            "jaccard_at_k": jaccard_at_k(fp_values, values, top_k),
        }
    return result


def spike_attribution(
    loss_curves: Sequence[float] | dict[str, Sequence[float]],
    data_ids: Sequence[Any],
    bit: int,
    block_idx: int,
) -> dict[str, Any]:
    """Attribute detected spikes to batches and optional BAPS/loss metadata.

    Args:
        loss_curves: One curve or mapping containing a ``loss`` curve.
        data_ids: Batch ids or metadata aligned with curve steps.
        bit: Quantized bit width under analysis.
        block_idx: Block index whose curve is analyzed.
    """
    curve = loss_curves.get("loss", []) if isinstance(loss_curves, dict) else loss_curves
    spikes = detect_loss_spikes(curve)
    attributions = []
    for spike_index in spikes:
        batch_info = data_ids[spike_index] if spike_index < len(data_ids) else None
        item = {
            "spike_index": int(spike_index),
            "loss": float(curve[spike_index]),
            "data_id": _extract_batch_field(batch_info, "data_id", default=batch_info),
            "baps_score": _extract_batch_field(batch_info, "baps_score"),
            "per_bit_losses": _extract_batch_field(batch_info, "losses", default={}),
        }
        attributions.append(item)
    return {"bit": int(bit), "block_idx": int(block_idx), "spikes": attributions}


def kendall_tau(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute Kendall tau-b without SciPy for small diagnostic arrays."""
    rx = rankdata(x)
    ry = rankdata(y)
    concordant = 0
    discordant = 0
    for i in range(len(rx)):
        for j in range(i + 1, len(rx)):
            dx = rx[i] - rx[j]
            dy = ry[i] - ry[j]
            product = dx * dy
            if product > 0:
                concordant += 1
            elif product < 0:
                discordant += 1
    denom = concordant + discordant
    return float((concordant - discordant) / denom) if denom else 0.0


def _records(records: Iterable[DocLossRecord | dict[str, Any]]) -> Iterable[DocLossRecord]:
    """Normalize record-like inputs."""
    for item in records:
        if isinstance(item, DocLossRecord):
            yield item
        else:
            yield DocLossRecord(
                doc_id=str(item["doc_id"]),
                text=str(item["text"]),
                losses={int(key): float(value) for key, value in dict(item["losses"]).items()},
                n_tokens=int(item["n_tokens"]),
            )


def _losses_by_bit(records: Sequence[DocLossRecord]) -> dict[int, list[float]]:
    """Group losses by bit width."""
    by_bit: dict[int, list[float]] = {}
    for record in records:
        for bit, loss in record.losses.items():
            by_bit.setdefault(int(bit), []).append(float(loss))
    if not by_bit:
        raise ValueError("No losses found in records")
    return by_bit


def _smooth_hist(values: np.ndarray, bins: np.ndarray) -> np.ndarray:
    """Return a smoothed probability histogram."""
    hist, _ = np.histogram(values, bins=bins)
    hist = hist.astype(float) + 1e-12
    return hist / hist.sum()


def _extract_batch_field(batch_info: Any, field: str, default: Any = None) -> Any:
    """Extract a metadata field from dict-like batch info."""
    if isinstance(batch_info, dict):
        return batch_info.get(field, default)
    return default

