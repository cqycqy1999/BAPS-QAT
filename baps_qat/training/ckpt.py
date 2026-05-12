"""Checkpoint helpers for resumable training."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    step: int = 0,
    extra: dict[str, Any] | None = None,
) -> None:
    """Save model, optimizer, and metadata to a checkpoint."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"model": model.state_dict(), "step": int(step), "extra": extra or {}}
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    torch.save(payload, target)


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load a checkpoint into a model and optional optimizer."""
    payload = torch.load(Path(path), map_location=map_location)
    model.load_state_dict(payload["model"])
    if optimizer is not None and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
    return {"step": int(payload.get("step", 0)), "extra": payload.get("extra", {})}


def latest_checkpoint(directory: str | Path, pattern: str = "*.pt") -> Path | None:
    """Return the newest checkpoint in a directory."""
    paths = sorted(Path(directory).glob(pattern), key=lambda path: path.stat().st_mtime)
    return paths[-1] if paths else None

