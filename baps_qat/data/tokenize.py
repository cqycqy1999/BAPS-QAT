"""Streaming tokenization utilities."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any

from baps_qat.data.corpus import CorpusDocument


def stream_tokenize(
    docs: Iterable[str | CorpusDocument],
    tokenizer: Any,
    max_length: int | None = None,
    add_special_tokens: bool = True,
) -> Iterator[dict[str, Any]]:
    """Tokenize documents one by one.

    Args:
        docs: Text strings or ``CorpusDocument`` instances.
        tokenizer: HuggingFace-style tokenizer.
        max_length: Optional truncation length.
        add_special_tokens: Whether to let the tokenizer add special tokens.

    Yields:
        Tokenizer dictionaries containing ``input_ids`` and document metadata.
    """
    for idx, doc in enumerate(docs):
        if isinstance(doc, CorpusDocument):
            doc_id = doc.doc_id
            text = doc.text
        else:
            doc_id = str(idx)
            text = doc
        encoded = tokenizer(
            text,
            truncation=max_length is not None,
            max_length=max_length,
            add_special_tokens=add_special_tokens,
        )
        encoded["doc_id"] = doc_id
        encoded["text"] = text
        yield encoded

