"""Step 4: quantization-aware training on selected data."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

import baps_qat.models  # noqa: F401
import baps_qat.quantization  # noqa: F401
import baps_qat.training  # noqa: F401
from baps_qat.core.registry import MODEL_REGISTRY, TRAINER_REGISTRY
from baps_qat.quantization.qmodel_builder import build_quantized_model
from baps_qat.training.ckpt import save_checkpoint
from baps_qat.utils.io import save_json
from baps_qat.utils.seed import seed_everything


def run(cfg: Any) -> Path:
    """Run QAT and save metrics/checkpoint."""
    seed_everything(int(cfg.get("seed", 42)))
    output_dir = Path(cfg.get("output_dir", "outputs/qat_debug"))
    output_dir.mkdir(parents=True, exist_ok=True)
    adapter = MODEL_REGISTRY.build(cfg.model)
    dtype = _dtype(cfg.model.kwargs.get("dtype", "float16"))
    device = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    fp_model = adapter.load(cfg.model.kwargs["name_or_path"], dtype=dtype, device=device)
    q_model = build_quantized_model(fp_model, cfg.quantizer)
    trainer = TRAINER_REGISTRY.build(cfg.trainer)
    configured_hidden_size = cfg.training.get("hidden_size", None)
    hidden_size = int(
        configured_hidden_size
        if configured_hidden_size is not None
        else getattr(getattr(fp_model, "config", None), "hidden_size", 128)
    )
    data_iter = _hidden_state_batches(
        hidden_size=hidden_size,
        num_batches=int(cfg.training.get("num_synthetic_batches", 4)),
        batch_size=int(cfg.training.get("batch_size", 1)),
        seq_len=int(cfg.training.get("seq_len", 16)),
        device=device,
    )
    trainer.setup(fp_model, q_model, data_iter)
    metrics = trainer.run()
    save_json(metrics, output_dir / "metrics.json")
    save_checkpoint(output_dir / "q_model.pt", q_model, step=0, extra=metrics)
    return output_dir


def _hidden_state_batches(
    hidden_size: int,
    num_batches: int,
    batch_size: int,
    seq_len: int,
    device: str,
) -> list[dict[str, torch.Tensor]]:
    """Create synthetic hidden-state batches for smoke-testable QAT wiring."""
    return [
        {"hidden_states": torch.randn(batch_size, seq_len, hidden_size, device=device)}
        for _ in range(num_batches)
    ]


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
