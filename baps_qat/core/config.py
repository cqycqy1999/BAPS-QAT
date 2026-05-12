"""Config dataclasses and validation helpers for Hydra entry points."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from baps_qat.core.registry import Registry


@dataclass
class ComponentConfig:
    """Registry-buildable component config."""

    name: str
    kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunConfig:
    """Minimal top-level experiment config used by CLI scripts."""

    exp_name: str = "debug"
    seed: int = 42
    output_root: str = "outputs"


def validate_component_config(cfg: dict[str, Any] | ComponentConfig) -> None:
    """Validate that a component config has the registry-required shape.

    Args:
        cfg: Component config as a dataclass or mapping.

    Raises:
        ValueError: If the config is missing ``name``.
        TypeError: If ``kwargs`` is not a dictionary.
    """
    name = cfg.name if isinstance(cfg, ComponentConfig) else cfg.get("name")
    kwargs = cfg.kwargs if isinstance(cfg, ComponentConfig) else cfg.get("kwargs", {})
    if not name:
        raise ValueError("Component config must include a non-empty 'name'")
    if kwargs is not None and not isinstance(kwargs, dict):
        raise TypeError("Component config 'kwargs' must be a dict")


def build_component(registry: Registry, cfg: dict[str, Any] | ComponentConfig) -> Any:
    """Validate and instantiate a component from a registry."""
    validate_component_config(cfg)
    return registry.build(cfg)


def make_output_dir(exp_name: str, output_root: str = "outputs") -> Path:
    """Create ``outputs/{exp_name}/{timestamp}`` and return it."""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = Path(output_root) / exp_name / timestamp
    path.mkdir(parents=True, exist_ok=False)
    return path

