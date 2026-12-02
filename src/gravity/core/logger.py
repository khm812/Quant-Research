"""Rich-powered logging utility for Gravity."""

from __future__ import annotations

import logging
from rich.logging import RichHandler

_CONFIGURED = False


def get_logger(name: str = "gravity", level: int = logging.INFO) -> logging.Logger:
    global _CONFIGURED
    if not _CONFIGURED:
        logging.basicConfig(
            level=level,
            format="%(message)s",
            datefmt="[%Y-%m-%d %H:%M:%S]",
            handlers=[RichHandler(rich_tracebacks=True, markup=True, show_path=False)],
        )
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)
        _CONFIGURED = True
    return logging.getLogger(name)
