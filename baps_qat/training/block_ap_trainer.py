"""EfficientQAT-style one-block reconstruction trainer."""

from __future__ import annotations

from typing import Any

from baps_qat.core.registry import TRAINER_REGISTRY
from baps_qat.training.multi_block_trainer import MultiBlockTrainer


@TRAINER_REGISTRY.register("block_ap")
class BlockAPTrainer(MultiBlockTrainer):
    """Block-wise reconstruction baseline with one block per window."""

    def __init__(self, **kwargs: Any):
        """Initialize a one-block trainer."""
        kwargs.setdefault("window_size", 1)
        kwargs.setdefault("stride", 1)
        super().__init__(**kwargs)

    def run(self) -> dict[str, Any]:
        """Run block-wise training."""
        metrics = super().run()
        metrics["trainer"] = "block_ap"
        return metrics

