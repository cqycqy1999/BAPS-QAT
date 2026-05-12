from baps_qat.core.registry import Registry


def test_registry_round_trip() -> None:
    registry = Registry("toy")

    @registry.register("thing")
    class Thing:
        def __init__(self, value: int = 1):
            self.value = value

    built = registry.build({"name": "thing", "kwargs": {"value": 7}})
    assert isinstance(built, Thing)
    assert built.value == 7
    assert registry.list_keys() == ["thing"]

