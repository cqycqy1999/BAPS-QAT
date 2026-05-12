"""Deterministic random selector baseline."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from baps_qat.core.base import DataSelector
from baps_qat.core.registry import SELECTOR_REGISTRY


@SELECTOR_REGISTRY.register("random")
class RandomSelector(DataSelector):
    """Assign deterministic pseudo-random scores based on document content."""

    def __init__(self, seed: int = 42):
        """Initialize the selector."""
        self.seed = int(seed)

    def fit(self, seed_corpus: Any, fp_model: Any = None, quantized_models: dict[int, Any] | None = None) -> None:
        """Random selection has no fitted state."""

    def score(self, docs: Iterable[str]) -> Iterator[float]:
        """Yield stable scores in ``[0, 1)``."""
        for doc in docs:
            digest = hashlib.sha256(f"{self.seed}:{doc}".encode("utf-8")).digest()
            yield int.from_bytes(digest[:8], "big") / float(2**64)

    def save(self, path: str) -> None:
        """Save selector seed."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            json.dump({"seed": self.seed}, handle)

    def load(self, path: str) -> None:
        """Load selector seed."""
        with Path(path).open("r", encoding="utf-8") as handle:
            self.seed = int(json.load(handle)["seed"])

