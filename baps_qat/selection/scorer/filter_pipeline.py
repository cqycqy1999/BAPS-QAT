"""Streaming corpus filtering using selector/scorer scores."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Protocol

from baps_qat.data.corpus import CorpusDocument


class SupportsScore(Protocol):
    """Minimal scoring protocol used by the filter pipeline."""

    def score(self, docs: Iterable[str]) -> Iterator[float]:
        """Yield scores for input documents."""


def filter_documents(
    docs: Iterable[CorpusDocument],
    scorer: SupportsScore,
    threshold: float = 0.5,
) -> Iterator[CorpusDocument]:
    """Yield documents whose scorer output is at least ``threshold``."""
    for doc in docs:
        score = next(scorer.score([doc.text]))
        if score >= threshold:
            yield doc
