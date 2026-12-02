"""Qlib-style dynamic component registry and instantiation."""

from __future__ import annotations

import importlib
from typing import Any, Callable, TypeVar

T = TypeVar("T")


class Registry:
    """Named plugin registry supporting decorator registration and config-driven creation."""

    def __init__(self, category: str) -> None:
        self.category = category
        self._items: dict[str, type[Any]] = {}

    def register(self, name: str) -> Callable[[type[T]], type[T]]:
        key = name.strip().lower()

        def decorator(cls: type[T]) -> type[T]:
            self._items[key] = cls
            return cls

        return decorator

    def get(self, name: str) -> type[Any]:
        key = name.strip().lower()
        if key not in self._items:
            available = ", ".join(sorted(self._items.keys())) or "(none)"
            raise KeyError(f"Unknown {self.category} plugin '{name}'. Available: {available}")
        return self._items[key]

    def list_names(self) -> list[str]:
        return sorted(self._items.keys())


MODEL_REGISTRY = Registry("model")
STRATEGY_REGISTRY = Registry("strategy")
PROCESSOR_REGISTRY = Registry("processor")


def init_instance_by_config(
    config: dict[str, Any] | Any,
    registry: Registry | None = None,
    extra_kwargs: dict[str, Any] | None = None,
) -> Any:
    """Instantiate an object from a Qlib-style dictionary spec.

    Supports either:
      1) Registered short name:
         {"name": "lgbm", "kwargs": {"learning_rate": 0.03}}
      2) Explicit Python class path (Qlib style):
         {"class": "LGBModel", "module_path": "gravity.model.gbdt", "kwargs": {...}}
    """
    if hasattr(config, "model_dump"):
        cfg = config.model_dump(by_alias=True)
    elif isinstance(config, dict):
        cfg = dict(config)
    else:
        return config

    kwargs: dict[str, Any] = dict(cfg.get("kwargs") or {})
    if extra_kwargs:
        kwargs.update(extra_kwargs)

    cls_name = cfg.get("class") or cfg.get("class_name")
    module_path = cfg.get("module_path")
    plugin_name = cfg.get("name")

    if module_path and cls_name:
        module = importlib.import_module(module_path)
        target_cls = getattr(module, cls_name)
        return target_cls(**kwargs)

    if registry is not None:
        lookup = plugin_name or cls_name
        if lookup:
            target_cls = registry.get(str(lookup))
            return target_cls(**kwargs)

    raise ValueError(
        f"Cannot instantiate from config {cfg!r}: provide ('name') for registry or ('class' + 'module_path')."
    )
