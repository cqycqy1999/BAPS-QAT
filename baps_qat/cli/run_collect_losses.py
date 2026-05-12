"""Step 1: collect per-doc losses across bit widths."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

import baps_qat.models  # noqa: F401
import baps_qat.quantization  # noqa: F401
from baps_qat.core.registry import MODEL_REGISTRY
from baps_qat.data.loader import JsonlReader, ParquetReader
from baps_qat.quantization.qmodel_builder import build_quantized_model
from baps_qat.selection.loss_collector import collect_doc_losses, save_loss_records
from baps_qat.utils.seed import seed_everything


def run(cfg: Any) -> Path:
    """Collect loss records according to a Hydra config."""
    seed_everything(int(cfg.get("seed", 42)))
    adapter = MODEL_REGISTRY.build(cfg.model)
    dtype = _dtype(cfg.model.kwargs.get("dtype", "float16"))
    device = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    fp_model = adapter.load(cfg.model.kwargs["name_or_path"], dtype=dtype, device=device)
    tokenizer = _load_tokenizer(cfg.model.kwargs["name_or_path"])
    bits = [int(bit) for bit in cfg.quantizer.get("bits_to_evaluate", [16, cfg.quantizer.kwargs.bits])]
    q_models = {
        bit: build_quantized_model(
            fp_model,
            {"name": cfg.quantizer.name, "kwargs": {**dict(cfg.quantizer.kwargs), "bits": bit}},
        )
        for bit in bits
        if bit < 16
    }
    docs = _reader(cfg.data.seed_corpus_path, cfg.data.get("format", "jsonl"))
    records = collect_doc_losses(
        docs=docs,
        tokenizer=tokenizer,
        fp_model=fp_model,
        quantized_models=q_models,
        bits=bits,
        max_length=int(cfg.data.get("max_length", 2048)),
        device=device,
    )
    output_path = Path(cfg.output.dump_path)
    save_loss_records(records, output_path)
    return output_path


def _load_tokenizer(name_or_path: str) -> Any:
    """Load a HuggingFace tokenizer."""
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError("run_collect_losses requires transformers") from exc
    tokenizer = AutoTokenizer.from_pretrained(name_or_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _reader(path: str, file_format: str) -> Any:
    """Build a streaming corpus reader."""
    if file_format == "parquet":
        return ParquetReader(path)
    return JsonlReader(path)


def _dtype(name: str) -> torch.dtype:
    """Parse dtype names from config."""
    mapping = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    return mapping.get(name, torch.float16)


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

