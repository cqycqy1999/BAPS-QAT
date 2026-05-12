"""Bit-Aware Predictive Strength data selector."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from baps_qat.core.base import DataSelector, Scorer
from baps_qat.core.registry import SCORER_REGISTRY, SELECTOR_REGISTRY
from baps_qat.core.types import DocLossRecord
from baps_qat.selection.loss_collector import load_loss_records
from baps_qat.selection.metrics import pearson, spearman
from baps_qat.selection.scorer.fasttext_scorer import FastTextScorer  # noqa: F401


@SELECTOR_REGISTRY.register("baps")
class BAPSSelector(DataSelector):
    """Bit-Aware Predictive Strength selector."""

    def __init__(
        self,
        bits: list[int],
        capability_proxy: str = "neg_bits",
        capability_values: dict[int, float] | None = None,
        correlation: str = "pearson",
        top_pct: float = 0.10,
        bottom_pct: float = 0.10,
        scorer_cfg: dict[str, Any] | None = None,
        min_tokens: int = 64,
    ):
        """Initialize the BAPS selector."""
        self.bits = [int(bit) for bit in bits]
        self.capability_proxy = capability_proxy
        self.capability_values = (
            {int(key): float(value) for key, value in capability_values.items()}
            if capability_values is not None
            else None
        )
        self.correlation = correlation
        self.top_pct = float(top_pct)
        self.bottom_pct = float(bottom_pct)
        self.scorer_cfg = scorer_cfg or {"name": "fasttext", "kwargs": {}}
        self.min_tokens = int(min_tokens)
        self.scorer: Scorer = SCORER_REGISTRY.build(self.scorer_cfg)
        self.thresholds: dict[str, float] = {}
        self.fitted = False

    def fit(self, seed_corpus: Any, fp_model: Any = None, quantized_models: dict[int, Any] | None = None) -> None:
        """Fit scorer labels from precomputed ``DocLossRecord`` inputs."""
        records = list(_iter_records(seed_corpus))
        scored = [
            (record, self.compute_baps(record))
            for record in records
            if record.n_tokens >= self.min_tokens and all(bit in record.losses for bit in self.bits)
        ]
        if not scored:
            raise ValueError("No usable DocLossRecord items for BAPS fitting")
        scored.sort(key=lambda item: item[1])
        n_items = len(scored)
        n_top = max(1, int(round(n_items * self.top_pct)))
        n_bottom = max(1, int(round(n_items * self.bottom_pct)))
        negatives = scored[:n_bottom]
        positives = scored[-n_top:]
        self.thresholds = {
            "bottom": float(negatives[-1][1]),
            "top": float(positives[0][1]),
        }
        texts = [record.text for record, _ in negatives] + [record.text for record, _ in positives]
        labels = [0] * len(negatives) + [1] * len(positives)
        self.scorer.fit(texts, labels)
        self.fitted = True

    def compute_baps(self, record: DocLossRecord) -> float:
        """Compute BAPS for one document."""
        losses = [float(record.losses[bit]) for bit in self.bits]
        capabilities = [self._capability(bit) for bit in self.bits]
        if self.correlation == "pearson":
            return pearson(losses, capabilities)
        if self.correlation == "spearman":
            return spearman(losses, capabilities)
        raise ValueError(f"Unsupported BAPS correlation: {self.correlation}")

    def score(self, docs: Iterable[str]) -> Iterator[float]:
        """Delegate scalable scoring to the trained scorer."""
        yield from self.scorer.score(docs)

    def save(self, path: str) -> None:
        """Save selector metadata and scorer state."""
        base = _selector_base_path(path)
        base.mkdir(parents=True, exist_ok=True)
        scorer_path = base / "scorer.json"
        self.scorer.save(str(scorer_path))
        metadata = {
            "bits": self.bits,
            "capability_proxy": self.capability_proxy,
            "capability_values": self.capability_values,
            "correlation": self.correlation,
            "top_pct": self.top_pct,
            "bottom_pct": self.bottom_pct,
            "scorer_cfg": self.scorer_cfg,
            "min_tokens": self.min_tokens,
            "thresholds": self.thresholds,
            "fitted": self.fitted,
            "scorer_path": scorer_path.name,
        }
        with (base / "selector.json").open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, sort_keys=True)

    def load(self, path: str) -> None:
        """Load selector metadata and scorer state."""
        base = _selector_base_path(path)
        with (base / "selector.json").open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        self.bits = [int(bit) for bit in metadata["bits"]]
        self.capability_proxy = metadata["capability_proxy"]
        capability_values = metadata.get("capability_values")
        self.capability_values = (
            {int(key): float(value) for key, value in capability_values.items()}
            if capability_values is not None
            else None
        )
        self.correlation = metadata["correlation"]
        self.top_pct = float(metadata["top_pct"])
        self.bottom_pct = float(metadata["bottom_pct"])
        self.scorer_cfg = metadata["scorer_cfg"]
        self.min_tokens = int(metadata["min_tokens"])
        self.thresholds = {key: float(value) for key, value in metadata.get("thresholds", {}).items()}
        self.fitted = bool(metadata.get("fitted", False))
        self.scorer = SCORER_REGISTRY.build(self.scorer_cfg)
        self.scorer.load(str(base / metadata["scorer_path"]))

    def _capability(self, bit: int) -> float:
        """Return capability proxy for a bit width."""
        if self.capability_values is not None:
            return self.capability_values[int(bit)]
        if self.capability_proxy == "neg_bits":
            return -float(bit)
        if self.capability_proxy == "bits":
            return float(bit)
        raise ValueError(
            "capability_values must be provided when capability_proxy is not 'neg_bits' or 'bits'"
        )


def _iter_records(seed_corpus: Any) -> Iterator[DocLossRecord]:
    """Normalize a seed corpus input into loss records."""
    if isinstance(seed_corpus, (str, Path)):
        yield from load_loss_records(seed_corpus)
        return
    for item in seed_corpus:
        if isinstance(item, DocLossRecord):
            yield item
        elif isinstance(item, dict):
            yield DocLossRecord(
                doc_id=str(item["doc_id"]),
                text=str(item["text"]),
                losses={int(key): float(value) for key, value in dict(item["losses"]).items()},
                n_tokens=int(item["n_tokens"]),
            )
        else:
            raise TypeError(f"Expected DocLossRecord or mapping, got {type(item)!r}")


def _selector_base_path(path: str) -> Path:
    """Interpret selector save paths uniformly as directories."""
    target = Path(path)
    if target.suffix:
        return target.parent / target.stem
    return target

