import pytest

from baps_qat.core.config import validate_component_config
from baps_qat.core.registry import Registry


def test_registry_error_paths() -> None:
    registry = Registry("toy")

    @registry.register("dummy")
    class Dummy:
        pass

    with pytest.raises(KeyError):
        registry.register("dummy")(Dummy)
    with pytest.raises(KeyError):
        registry.build({"kwargs": {}})
    with pytest.raises(KeyError):
        registry.get("missing")
    with pytest.raises(TypeError):
        registry.build({"name": "dummy", "kwargs": []})
    with pytest.raises(TypeError):
        registry.build(object())


def test_component_config_validation_errors() -> None:
    with pytest.raises(ValueError):
        validate_component_config({"name": "", "kwargs": {}})
    with pytest.raises(TypeError):
        validate_component_config({"name": "x", "kwargs": []})

