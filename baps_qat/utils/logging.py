"""Logging setup with optional Rich formatting."""

from __future__ import annotations

import logging


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure process logging and return the package logger."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(level=numeric_level, format="%(message)s", force=True)
    try:
        from rich.logging import RichHandler

        logging.basicConfig(
            level=numeric_level,
            format="%(message)s",
            handlers=[RichHandler(rich_tracebacks=True)],
            force=True,
        )
    except ImportError:
        pass
    return logging.getLogger("baps_qat")

