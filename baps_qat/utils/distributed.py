"""Small wrappers around Accelerate with a single-process fallback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class LocalAccelerator:
    """Subset of ``accelerate.Accelerator`` used by this prototype."""

    process_index: int = 0
    num_processes: int = 1
    is_main_process: bool = True
    device: str = "cpu"

    def prepare(self, *items: Any) -> Any:
        """Return items unchanged in local mode."""
        return items if len(items) != 1 else items[0]

    def wait_for_everyone(self) -> None:
        """Synchronize processes; no-op in local mode."""


def get_accelerator(**kwargs: Any) -> Any:
    """Return an Accelerate accelerator or a local fallback."""
    try:
        from accelerate import Accelerator

        return Accelerator(**kwargs)
    except ImportError:
        return LocalAccelerator()

