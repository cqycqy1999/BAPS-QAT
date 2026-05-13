"""Loss spike detection utilities."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def detect_jump_spikes(loss_curve: Sequence[float], k_sigma: float = 3.0) -> list[int]:
    """Return indices whose previous-step loss jump exceeds ``k_sigma`` sigma."""
    if len(loss_curve) < 3:
        return []
    curve = np.asarray(loss_curve, dtype=float)
    deltas = np.diff(curve)
    threshold = float(deltas.mean() + k_sigma * deltas.std())
    return [int(idx + 1) for idx, delta in enumerate(deltas) if delta > threshold]


def detect_local_peaks(
    loss_curve: Sequence[float],
    prominence_sigma: float = 0.5,
) -> list[int]:
    """Return local maxima with enough prominence over immediate neighbors.

    Args:
        loss_curve: Ordered loss values.
        prominence_sigma: Robust prominence multiplier. Smaller values mark
            more peaks. The threshold is ``median(prominence) + sigma * MAD``.
    """
    if len(loss_curve) < 3:
        return []
    curve = np.asarray(loss_curve, dtype=float)
    candidates: list[tuple[int, float]] = []
    for idx in range(1, len(curve) - 1):
        left = curve[idx - 1]
        center = curve[idx]
        right = curve[idx + 1]
        if center > left and center >= right:
            prominence = float(center - max(left, right))
            if prominence > 0:
                candidates.append((idx, prominence))
    if not candidates:
        return []
    prominences = np.asarray([prominence for _, prominence in candidates], dtype=float)
    median = float(np.median(prominences))
    mad = float(np.median(np.abs(prominences - median)))
    threshold = median + prominence_sigma * mad
    return [idx for idx, prominence in candidates if prominence >= threshold]


def detect_high_loss_points(loss_curve: Sequence[float], quantile: float = 0.90) -> list[int]:
    """Return points whose loss is at or above a per-curve quantile."""
    if len(loss_curve) == 0:
        return []
    if not 0.0 < quantile <= 1.0:
        raise ValueError("quantile must be in (0, 1]")
    curve = np.asarray(loss_curve, dtype=float)
    threshold = float(np.quantile(curve, quantile))
    return [int(idx) for idx, loss in enumerate(curve) if loss >= threshold]


def classify_loss_points(
    loss_curve: Sequence[float],
    jump_k_sigma: float = 3.0,
    local_prominence_sigma: float = 0.5,
    high_loss_quantile: float = 0.90,
) -> dict[str, list[int]]:
    """Classify loss curve points into jump spikes, local peaks, and high-loss points."""
    return {
        "jump_spikes": detect_jump_spikes(loss_curve, k_sigma=jump_k_sigma),
        "local_peaks": detect_local_peaks(loss_curve, prominence_sigma=local_prominence_sigma),
        "high_loss_points": detect_high_loss_points(loss_curve, quantile=high_loss_quantile),
    }


def detect_loss_spikes(loss_curve: Sequence[float], k_sigma: float = 3.0) -> list[int]:
    """Backward-compatible alias for jump-spike detection."""
    return detect_jump_spikes(loss_curve, k_sigma=k_sigma)
