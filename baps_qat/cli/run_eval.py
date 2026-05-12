"""Step 5: evaluation entry point."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from baps_qat.evaluation.harness import run_lm_eval_harness
from baps_qat.utils.io import save_json
from baps_qat.utils.seed import seed_everything


def run(cfg: Any) -> Path:
    """Run configured evaluation tasks through lm-evaluation-harness."""
    seed_everything(int(cfg.get("seed", 42)))
    output_path = Path(cfg.output.get("eval_path", "outputs/eval/results.json"))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result = run_lm_eval_harness(
        model=cfg.eval.get("harness_model", "hf"),
        tasks=list(cfg.eval.get("tasks", [])),
        output_path=output_path,
        model_args=cfg.eval.get("model_args", ""),
        batch_size=str(cfg.eval.get("batch_size", "auto")),
        dry_run=bool(cfg.eval.get("dry_run", False)),
    )
    save_json(result, output_path)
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

