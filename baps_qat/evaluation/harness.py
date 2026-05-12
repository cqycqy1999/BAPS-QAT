"""lm-evaluation-harness wrapper."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any


def run_lm_eval_harness(
    model: str,
    tasks: list[str],
    output_path: str | Path,
    model_args: str = "",
    batch_size: str = "auto",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run lm-evaluation-harness as a subprocess.

    TODO: Add native result parsing once the exact harness version is pinned.
    Exact command:
    ``python -m lm_eval --model hf --model_args <model_args> --tasks <tasks> --batch_size <batch_size> --output_path <output_path>``
    """
    command = [
        "python",
        "-m",
        "lm_eval",
        "--model",
        model,
        "--tasks",
        ",".join(tasks),
        "--batch_size",
        batch_size,
        "--output_path",
        str(output_path),
    ]
    if model_args:
        command.extend(["--model_args", model_args])
    if dry_run:
        return {"command": command, "returncode": None}
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    return {"command": command, "returncode": completed.returncode, "stdout": completed.stdout}

