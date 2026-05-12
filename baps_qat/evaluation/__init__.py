"""Evaluation and diagnostic tooling."""

from baps_qat.evaluation.analysis import (
    loss_distribution_across_bits,
    ranking_stability,
    spike_attribution,
)
from baps_qat.evaluation.loss_spike import detect_loss_spikes
from baps_qat.evaluation.ppl import compute_perplexity

__all__ = [
    "compute_perplexity",
    "detect_loss_spikes",
    "loss_distribution_across_bits",
    "ranking_stability",
    "spike_attribution",
]

