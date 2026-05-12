"""Step 3: filter a large corpus with a trained scorer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import baps_qat.selection  # noqa: F401
from baps_qat.core.registry import SELECTOR_REGISTRY
from baps_qat.data.loader import JsonlReader, ParquetReader
from baps_qat.selection.scorer.filter_pipeline import filter_documents
from baps_qat.utils.io import write_jsonl
from baps_qat.utils.seed import seed_everything


def run(cfg: Any) -> Path:
    """Filter a corpus and write JSONL output."""
    seed_everything(int(cfg.get("seed", 42)))
    selector = SELECTOR_REGISTRY.build(cfg.selector)
    scorer_path = cfg.selector.kwargs.get("scorer_path", None)
    if scorer_path is None:
        scorer_path = cfg.output.get("scorer_path", None)
    if scorer_path is not None:
        selector.load(str(scorer_path))
    docs = _reader(cfg.data.input_path, cfg.data.get("format", "jsonl"))
    threshold = float(cfg.data.get("threshold", 0.5))
    output_dir = Path(cfg.data.output_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "part-00000.jsonl"
    write_jsonl(
        (
            {"id": doc.doc_id, "text": doc.text, **doc.metadata}
            for doc in filter_documents(docs, selector, threshold=threshold)
        ),
        output_file,
    )
    return output_file


def _reader(path: str, file_format: str) -> Any:
    """Build a streaming reader."""
    if file_format == "parquet":
        return ParquetReader(path)
    return JsonlReader(path)


try:
    import hydra
except ImportError:
    hydra = None


if hydra is not None:

    @hydra.main(version_base=None, config_path="../../configs", config_name="default")
    def main(cfg: Any) -> None:
        """Hydra entry point."""
        run(cfg)

else:

    def main() -> None:
        """Fallback entry point when Hydra is unavailable."""
        raise ImportError("Hydra is required for this CLI")


if __name__ == "__main__":
    main()

