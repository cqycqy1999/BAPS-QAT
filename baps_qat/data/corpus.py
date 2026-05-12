"""Corpus abstractions that keep large datasets streaming."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any


@dataclass
class CorpusDocument:
    """A text document with stable identity and optional metadata."""

    doc_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


class Corpus:
    """Re-iterable streaming corpus wrapper."""

    def __init__(self, factory: Callable[[], Iterable[CorpusDocument]]):
        """Create a corpus from a callable that returns a fresh iterator."""
        self._factory = factory

    def __iter__(self) -> Iterator[CorpusDocument]:
        """Iterate over documents."""
        yield from self._factory()

    def iter_texts(self) -> Iterator[str]:
        """Iterate over document text only."""
        for document in self:
            yield document.text

    def filter(self, predicate: Callable[[CorpusDocument], bool]) -> "Corpus":
        """Return a new streaming corpus filtered by a predicate."""

        def factory() -> Iterator[CorpusDocument]:
            for document in self:
                if predicate(document):
                    yield document

        return Corpus(factory)

