"""Loss spike detection utilities."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def detect_loss_spikes(loss_curve: Sequence[float], k_sigma: float = 3.0) -> list[int]:
    """Return indices whose previous-step loss jump exceeds ``k_sigma`` sigma."""
    if len(loss_curve) < 3:
        return []
    curve = np.asarray(loss_curve, dtype=float)
    deltas = np.diff(curve)
    threshold = float(deltas.mean() + k_sigma * deltas.std())
    return [int(idx + 1) for idx, delta in enumerate(deltas) if delta > threshold]

