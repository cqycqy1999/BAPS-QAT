"""Core contracts and component registries."""

from baps_qat.core.base import DataSelector, LossFunction, ModelAdapter, QATTrainer, Quantizer, Scorer
from baps_qat.core.registry import (
    LOSS_REGISTRY,
    MODEL_REGISTRY,
    QUANTIZER_REGISTRY,
    SCORER_REGISTRY,
    SELECTOR_REGISTRY,
    TRAINER_REGISTRY,
    Registry,
)
from baps_qat.core.types import BlockTrainResult, DocLossRecord

__all__ = [
    "BlockTrainResult",
    "DataSelector",
    "DocLossRecord",
    "LOSS_REGISTRY",
    "LossFunction",
    "MODEL_REGISTRY",
    "ModelAdapter",
    "QATTrainer",
    "QUANTIZER_REGISTRY",
    "Quantizer",
    "Registry",
    "SCORER_REGISTRY",
    "SELECTOR_REGISTRY",
    "Scorer",
    "TRAINER_REGISTRY",
]

