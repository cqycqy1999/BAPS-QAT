"""Fixed-length sequence packing for token streams."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any


def pack_token_stream(
    tokenized_docs: Iterable[dict[str, Any]],
    seq_len: int,
    drop_last: bool = True,
    eos_token_id: int | None = None,
) -> Iterator[dict[str, list[int]]]:
    """Pack tokenized documents into fixed-length sequences.

    Args:
        tokenized_docs: Iterator yielding dictionaries with ``input_ids``.
        seq_len: Target sequence length.
        drop_last: Drop a short trailing chunk when true.
        eos_token_id: Optional separator appended between documents.

    Yields:
        Dictionaries with ``input_ids`` and ``labels``.
    """
    buffer: list[int] = []
    for doc in tokenized_docs:
        ids = list(doc["input_ids"])
        if eos_token_id is not None:
            ids.append(eos_token_id)
        buffer.extend(ids)
        while len(buffer) >= seq_len:
            chunk = buffer[:seq_len]
            buffer = buffer[seq_len:]
            yield {"input_ids": chunk, "labels": list(chunk)}
    if buffer and not drop_last:
        yield {"input_ids": buffer, "labels": list(buffer)}

