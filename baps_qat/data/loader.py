"""Datatrove-style streaming readers for JSONL and Parquet corpora."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from baps_qat.data.corpus import CorpusDocument


class JsonlReader:
    """Stream documents from one JSONL file or all JSONL files in a directory."""

    def __init__(
        self,
        path: str | Path,
        text_key: str = "text",
        id_key: str = "id",
        glob: str = "*.jsonl",
    ):
        """Initialize a JSONL reader.

        Args:
            path: File or directory path.
            text_key: Field containing document text.
            id_key: Field containing document id when present.
            glob: Directory glob used when ``path`` is a directory.
        """
        self.path = Path(path)
        self.text_key = text_key
        self.id_key = id_key
        self.glob = glob

    def __iter__(self) -> Iterator[CorpusDocument]:
        """Yield documents without materializing the corpus."""
        for file_path in self._files():
            with file_path.open("r", encoding="utf-8") as handle:
                for line_idx, line in enumerate(handle):
                    stripped = line.strip()
                    if not stripped:
                        continue
                    row = json.loads(stripped)
                    text = str(row.get(self.text_key, ""))
                    doc_id = str(row.get(self.id_key, f"{file_path.stem}:{line_idx}"))
                    metadata = {key: value for key, value in row.items() if key != self.text_key}
                    yield CorpusDocument(doc_id=doc_id, text=text, metadata=metadata)

    def _files(self) -> list[Path]:
        """Return files to stream in deterministic order."""
        if self.path.is_dir():
            return sorted(self.path.glob(self.glob))
        return [self.path]


class ParquetReader:
    """Stream documents from Parquet row groups via PyArrow."""

    def __init__(
        self,
        path: str | Path,
        text_key: str = "text",
        id_key: str = "id",
        batch_size: int = 1024,
    ):
        """Initialize a Parquet reader."""
        self.path = Path(path)
        self.text_key = text_key
        self.id_key = id_key
        self.batch_size = batch_size

    def __iter__(self) -> Iterator[CorpusDocument]:
        """Yield Parquet documents in batches."""
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise ImportError("ParquetReader requires pyarrow") from exc

        files = sorted(self.path.glob("*.parquet")) if self.path.is_dir() else [self.path]
        for file_path in files:
            parquet_file = pq.ParquetFile(file_path)
            for batch in parquet_file.iter_batches(batch_size=self.batch_size):
                columns: dict[str, list[Any]] = batch.to_pydict()
                texts = columns.get(self.text_key, [])
                ids = columns.get(self.id_key)
                for row_idx, text in enumerate(texts):
                    doc_id = str(ids[row_idx]) if ids is not None else f"{file_path.stem}:{row_idx}"
                    metadata = {
                        key: values[row_idx]
                        for key, values in columns.items()
                        if key != self.text_key and row_idx < len(values)
                    }
                    yield CorpusDocument(doc_id=doc_id, text=str(text), metadata=metadata)

