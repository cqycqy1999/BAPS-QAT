"""Small typed registry used by every replaceable BAPS-QAT component."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Callable, TypeVar

T = TypeVar("T")


class Registry:
    """Maps string names to component classes and builds instances from config."""

    def __init__(self, name: str):
        """Initialize a registry.

        Args:
            name: Human-readable registry name used in error messages.
        """
        self.name = name
        self._items: dict[str, type[Any]] = {}

    def register(self, key: str) -> Callable[[type[T]], type[T]]:
        """Register a class under a stable key.

        Args:
            key: Config-facing component name.

        Returns:
            A decorator that records and returns the class unchanged.

        Raises:
            KeyError: If the key is already registered.
        """

        def decorator(cls: type[T]) -> type[T]:
            if key in self._items:
                current = self._items[key]
                raise KeyError(
                    f"{key!r} is already registered in {self.name} by {current.__name__}"
                )
            self._items[key] = cls
            return cls

        return decorator

    def build(self, cfg: Mapping[str, Any] | object) -> Any:
        """Instantiate a registered class from ``{'name': str, 'kwargs': dict}``.

        Args:
            cfg: Mapping or OmegaConf-style object with ``name`` and optional
                ``kwargs`` fields.

        Returns:
            Instantiated component.

        Raises:
            KeyError: If ``name`` is missing or not registered.
            TypeError: If the config cannot be interpreted.
        """
        data = _to_plain_mapping(cfg)
        if "name" not in data:
            raise KeyError(f"{self.name} config must contain a 'name' field")
        name = str(data["name"])
        if name not in self._items:
            available = ", ".join(self.list_keys()) or "<empty>"
            raise KeyError(f"Unknown {self.name} component {name!r}; available: {available}")
        kwargs = data.get("kwargs", {})
        if kwargs is None:
            kwargs = {}
        if not isinstance(kwargs, Mapping):
            raise TypeError(f"{self.name}.{name}.kwargs must be a mapping, got {type(kwargs)!r}")
        return self._items[name](**dict(kwargs))

    def get(self, key: str) -> type[Any]:
        """Return a registered class without instantiating it."""
        if key not in self._items:
            available = ", ".join(self.list_keys()) or "<empty>"
            raise KeyError(f"Unknown {self.name} component {key!r}; available: {available}")
        return self._items[key]

    def list_keys(self) -> list[str]:
        """Return registered keys sorted for deterministic diagnostics."""
        return sorted(self._items)


def _to_plain_mapping(cfg: Mapping[str, Any] | object) -> Mapping[str, Any]:
    """Convert mapping-like configs, including OmegaConf nodes, into mappings."""
    if isinstance(cfg, Mapping):
        return cfg
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(cfg):
            return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[return-value]
    except ImportError:
        pass
    if hasattr(cfg, "name"):
        return {"name": getattr(cfg, "name"), "kwargs": getattr(cfg, "kwargs", {})}
    raise TypeError(f"Expected mapping-like config for {type(cfg)!r}")


QUANTIZER_REGISTRY = Registry("quantizer")
SELECTOR_REGISTRY = Registry("selector")
TRAINER_REGISTRY = Registry("trainer")
MODEL_REGISTRY = Registry("model_adapter")
LOSS_REGISTRY = Registry("loss")
SCORER_REGISTRY = Registry("scorer")
