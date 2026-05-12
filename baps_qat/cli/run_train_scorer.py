"""Step 2: train a selector scorer from loss records."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import baps_qat.selection  # noqa: F401
from baps_qat.core.registry import SELECTOR_REGISTRY
from baps_qat.utils.seed import seed_everything


def run(cfg: Any) -> Path:
    """Train and save a selector scorer."""
    seed_everything(int(cfg.get("seed", 42)))
    selector = SELECTOR_REGISTRY.build(cfg.selector)
    selector.fit(cfg.input.loss_records, fp_model=None, quantized_models=None)
    output_path = Path(cfg.output.scorer_path)
    selector.save(str(output_path))
    return output_path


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

