"""FP-vs-INT KD/loss-gap selector baseline."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any

from baps_qat.core.base import DataSelector, Scorer
from baps_qat.core.registry import SCORER_REGISTRY, SELECTOR_REGISTRY
from baps_qat.selection.baps_selector import _iter_records, _selector_base_path
from baps_qat.selection.scorer.fasttext_scorer import FastTextScorer  # noqa: F401


@SELECTOR_REGISTRY.register("kd_loss")
class KDLossSelector(DataSelector):
    """Train labels from the FP-to-low-bit loss gap."""

    def __init__(
        self,
        fp_bit: int = 16,
        int_bit: int = 4,
        top_pct: float = 0.10,
        bottom_pct: float = 0.10,
        scorer_cfg: dict[str, Any] | None = None,
    ):
        """Initialize the selector."""
        self.fp_bit = int(fp_bit)
        self.int_bit = int(int_bit)
        self.top_pct = float(top_pct)
        self.bottom_pct = float(bottom_pct)
        self.scorer_cfg = scorer_cfg or {"name": "fasttext", "kwargs": {}}
        self.scorer: Scorer = SCORER_REGISTRY.build(self.scorer_cfg)

    def fit(self, seed_corpus: Any, fp_model: Any = None, quantized_models: dict[int, Any] | None = None) -> None:
        """Fit labels from absolute quantized/full-precision loss gaps."""
        scored = []
        for record in _iter_records(seed_corpus):
            if self.fp_bit in record.losses and self.int_bit in record.losses:
                gap = abs(record.losses[self.int_bit] - record.losses[self.fp_bit])
                scored.append((record.text, gap))
        if not scored:
            raise ValueError("No paired FP/INT loss records available for KDLossSelector")
        scored.sort(key=lambda item: item[1])
        n_items = len(scored)
        n_top = max(1, int(round(n_items * self.top_pct)))
        n_bottom = max(1, int(round(n_items * self.bottom_pct)))
        texts = [text for text, _ in scored[:n_bottom]] + [text for text, _ in scored[-n_top:]]
        labels = [0] * n_bottom + [1] * n_top
        self.scorer.fit(texts, labels)

    def score(self, docs: Iterable[str]) -> Iterator[float]:
        """Yield scorer probabilities."""
        yield from self.scorer.score(docs)

    def save(self, path: str) -> None:
        """Save scorer state."""
        base = _selector_base_path(path)
        base.mkdir(parents=True, exist_ok=True)
        self.scorer.save(str(base / "scorer.json"))

    def load(self, path: str) -> None:
        """Load scorer state."""
        base = _selector_base_path(path)
        self.scorer = SCORER_REGISTRY.build(self.scorer_cfg)
        self.scorer.load(str(base / "scorer.json"))

