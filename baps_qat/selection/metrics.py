"""Selection metrics: correlations, ranking overlap, and signal-to-noise."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def pearson(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute Pearson correlation with stable handling of constant vectors."""
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    if a.size != b.size:
        raise ValueError("pearson inputs must have the same length")
    if a.size < 2 or np.isclose(a.std(), 0.0) or np.isclose(b.std(), 0.0):
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute Spearman correlation by applying average ranks then Pearson."""
    return pearson(rankdata(x), rankdata(y))


def rankdata(values: Sequence[float]) -> list[float]:
    """Return average ranks for a sequence, similar to ``scipy.stats.rankdata``."""
    arr = np.asarray(values, dtype=float)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(len(arr), dtype=float)
    sorted_values = arr[order]
    start = 0
    while start < len(arr):
        end = start + 1
        while end < len(arr) and sorted_values[end] == sorted_values[start]:
            end += 1
        avg_rank = (start + end - 1) / 2.0 + 1.0
        ranks[order[start:end]] = avg_rank
        start = end
    return ranks.tolist()


def jaccard_at_k(a_scores: Sequence[float], b_scores: Sequence[float], k: int) -> float:
    """Compute Jaccard overlap between top-k index sets."""
    if k <= 0:
        raise ValueError("k must be positive")
    k = min(k, len(a_scores), len(b_scores))
    a_top = set(np.argsort(np.asarray(a_scores))[-k:])
    b_top = set(np.argsort(np.asarray(b_scores))[-k:])
    union = a_top | b_top
    return float(len(a_top & b_top) / len(union)) if union else 0.0


def signal_to_noise(values: Sequence[float]) -> float:
    """Return absolute mean divided by standard deviation."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0 or np.isclose(arr.std(), 0.0):
        return 0.0
    return float(abs(arr.mean()) / arr.std())

