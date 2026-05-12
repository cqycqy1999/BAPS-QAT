"""Abstract contracts shared by all replaceable BAPS-QAT components."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from typing import Any

import torch
import torch.nn as nn


class ModelAdapter(ABC):
    """Wraps any HF causal LM to expose a uniform block-level interface."""

    @abstractmethod
    def load(self, name_or_path: str, dtype: torch.dtype, device: torch.device | str) -> nn.Module:
        """Load a model checkpoint."""

    @abstractmethod
    def get_blocks(self, model: nn.Module) -> list[nn.Module]:
        """Return the model's transformer decoder blocks."""

    @abstractmethod
    def replace_block(self, model: nn.Module, idx: int, new_block: nn.Module) -> None:
        """Replace a decoder block in-place."""

    @abstractmethod
    def get_embed_and_head(self, model: nn.Module) -> tuple[nn.Module, nn.Module]:
        """Return token embedding module and LM head module."""

    @abstractmethod
    def forward_block(self, block: nn.Module, hidden_states: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Run one decoder block and normalize tuple outputs to a tensor."""


class Quantizer(ABC):
    """A single weight/activation quantizer attached to a Linear/Conv."""

    @abstractmethod
    def __init__(self, bits: int, group_size: int, symmetric: bool, **kw: Any):
        """Initialize the quantizer."""

    @abstractmethod
    def init_from_weight(self, w: torch.Tensor) -> None:
        """Initialize quantization state from a full-precision weight tensor."""

    @abstractmethod
    def quantize(self, x: torch.Tensor) -> torch.Tensor:
        """Return a fake-quantized tensor using a straight-through estimator."""

    @property
    @abstractmethod
    def learnable_params(self) -> list[torch.nn.Parameter]:
        """Return quantizer parameters optimized during QAT."""


class Scorer(ABC):
    """Text scorer used by selectors for scalable corpus filtering."""

    @abstractmethod
    def fit(self, texts: Iterable[str], labels: Iterable[int | float]) -> None:
        """Fit the scorer from text-label pairs."""

    @abstractmethod
    def score(self, docs: Iterable[str]) -> Iterator[float]:
        """Yield one scalar score per document."""

    @abstractmethod
    def save(self, path: str) -> None:
        """Persist scorer state."""

    @abstractmethod
    def load(self, path: str) -> None:
        """Load scorer state."""


class DataSelector(ABC):
    """Assigns a scalar score per document; higher = more useful for QAT."""

    @abstractmethod
    def fit(
        self,
        seed_corpus: Any,
        fp_model: nn.Module | None,
        quantized_models: dict[int, nn.Module] | None,
    ) -> None:
        """Fit selector state from a seed corpus and optional teacher/student models."""

    @abstractmethod
    def score(self, docs: Iterable[str]) -> Iterator[float]:
        """Yield one scalar score per document."""

    @abstractmethod
    def save(self, path: str) -> None:
        """Persist selector state."""

    @abstractmethod
    def load(self, path: str) -> None:
        """Load selector state."""


class LossFunction(ABC):
    """Callable training loss component registered through ``LOSS_REGISTRY``."""

    @abstractmethod
    def __call__(
        self,
        student: torch.Tensor,
        teacher: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Compute a scalar loss."""


class QATTrainer(ABC):
    """Shared interface for block-local and end-to-end QAT trainers."""

    @abstractmethod
    def setup(self, fp_model: nn.Module, q_model: nn.Module, data_iter: Iterable[Any]) -> None:
        """Attach models and training data to the trainer."""

    @abstractmethod
    def train_block_group(self, block_indices: list[int]) -> dict[str, Any]:
        """Train one group of block indices and return metrics."""

    @abstractmethod
    def run(self) -> dict[str, Any]:
        """Run the complete training loop and return aggregate metrics."""

