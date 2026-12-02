"""Core configuration, logging, and Qlib-style component registry."""

from gravity.core.config import GravityConfig, load_config
from gravity.core.logger import get_logger
from gravity.core.registry import (
    MODEL_REGISTRY,
    PROCESSOR_REGISTRY,
    STRATEGY_REGISTRY,
    init_instance_by_config,
)

__all__ = [
    "GravityConfig",
    "load_config",
    "get_logger",
    "MODEL_REGISTRY",
    "PROCESSOR_REGISTRY",
    "STRATEGY_REGISTRY",
    "init_instance_by_config",
]
