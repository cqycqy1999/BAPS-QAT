from pathlib import Path

import baps_qat.selection  # noqa: F401
from baps_qat.core.registry import SELECTOR_REGISTRY
from baps_qat.core.types import DocLossRecord
from baps_qat.selection.baps_selector import BAPSSelector


def _records() -> list[DocLossRecord]:
    return [
        DocLossRecord("a", "stable quantization signal apple", {16: 0.1, 4: 0.3, 3: 0.4, 2: 0.5}, 80),
        DocLossRecord("b", "stable quantization signal banana", {16: 0.2, 4: 0.35, 3: 0.45, 2: 0.55}, 80),
        DocLossRecord("c", "noisy floating loss carrot", {16: 0.5, 4: 0.3, 3: 0.2, 2: 0.1}, 80),
        DocLossRecord("d", "noisy floating loss date", {16: 0.45, 4: 0.25, 3: 0.2, 2: 0.15}, 80),
    ]


def test_baps_selector_fit_score_save_load(tmp_path: Path) -> None:
    selector = SELECTOR_REGISTRY.build(
        {
            "name": "baps",
            "kwargs": {
                "bits": [16, 4, 3, 2],
                "top_pct": 0.5,
                "bottom_pct": 0.5,
                "min_tokens": 1,
            },
        }
    )
    assert isinstance(selector, BAPSSelector)
    selector.fit(_records(), None, None)
    positive, negative = list(
        selector.score(["stable quantization signal kiwi", "noisy floating loss kiwi"])
    )
    assert positive > negative

    path = tmp_path / "selector"
    selector.save(str(path))
    loaded = BAPSSelector(bits=[16, 4, 3, 2], min_tokens=1)
    loaded.load(str(path))
    assert list(loaded.score(["stable quantization signal kiwi"]))[0] > 0.5

