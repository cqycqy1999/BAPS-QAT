"""EfficientQAT-style end-to-end quantizer-parameter tuning."""

from __future__ import annotations

from typing import Any

from baps_qat.core.registry import TRAINER_REGISTRY
from baps_qat.training.multi_block_trainer import MultiBlockTrainer


@TRAINER_REGISTRY.register("e2e_qp")
class E2EQPTrainer(MultiBlockTrainer):
    """Tune all blocks as one window while keeping the trainer API."""

    def __init__(self, **kwargs: Any):
        """Initialize an E2E trainer."""
        kwargs.setdefault("stride", 10**9)
        super().__init__(**kwargs)

    def setup(self, fp_model: Any, q_model: Any, data_iter: Any) -> None:
        """Attach models and make the window span the full block stack."""
        super().setup(fp_model, q_model, data_iter)
        self.window_size = len(self.q_blocks)

    def run(self) -> dict[str, Any]:
        """Run E2E-QP training."""
        metrics = super().run()
        metrics["trainer"] = "e2e_qp"
        return metrics

