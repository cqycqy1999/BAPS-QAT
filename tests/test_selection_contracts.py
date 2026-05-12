import math
from pathlib import Path

import pytest

import baps_qat.selection  # noqa: F401
from baps_qat.core.types import DocLossRecord
from baps_qat.selection.baps_selector import BAPSSelector
from baps_qat.selection.kd_loss_selector import KDLossSelector
from baps_qat.selection.preselect_fp import PreselectFPSelector
from baps_qat.selection.random_selector import RandomSelector
from baps_qat.selection.scorer.filter_pipeline import filter_documents
from baps_qat.data.corpus import CorpusDocument


def _ten_records(constant: bool = False) -> list[DocLossRecord]:
    records = []
    for idx in range(10):
        if constant:
            losses = {16: 0.5, 4: 0.5, 2: 0.5}
        else:
            losses = {16: idx / 100.0, 4: idx / 50.0 + 0.1, 2: idx / 25.0 + 0.2}
        records.append(DocLossRecord(str(idx), f"doc {idx} token signal", losses, 64))
    return records


def test_baps_output_contract_and_constant_degeneracy() -> None:
    selector = BAPSSelector(bits=[16, 4, 2], top_pct=0.2, bottom_pct=0.2, min_tokens=1)
    constant_scores = [selector.compute_baps(record) for record in _ten_records(constant=True)]
    assert constant_scores == [0.0] * 10

    selector.fit(_ten_records(), None, None)
    scores = list(selector.score([record.text for record in _ten_records()]))
    assert len(scores) == 10
    assert all(math.isfinite(score) for score in scores)
    assert all(0.0 <= score <= 1.0 for score in scores)


def test_baps_spearman_and_error_paths() -> None:
    record = DocLossRecord("x", "x", {16: 0.1, 4: 0.2, 2: 0.3}, 64)
    selector = BAPSSelector(bits=[16, 4, 2], correlation="spearman", min_tokens=1)
    assert selector.compute_baps(record) > 0
    with pytest.raises(ValueError):
        BAPSSelector(bits=[16, 4, 2], correlation="bad", min_tokens=1).compute_baps(record)
    with pytest.raises(ValueError):
        BAPSSelector(bits=[16, 4, 2], capability_proxy="downstream_acc", min_tokens=1).compute_baps(record)


def test_selector_baselines_save_load_and_filter(tmp_path: Path) -> None:
    records = _ten_records()

    random_selector = RandomSelector(seed=7)
    random_scores = list(random_selector.score(["a", "b"]))
    assert len(random_scores) == 2
    random_path = tmp_path / "random.json"
    random_selector.save(str(random_path))
    loaded_random = RandomSelector(seed=0)
    loaded_random.load(str(random_path))
    assert list(loaded_random.score(["a"])) == list(random_selector.score(["a"]))

    preselect = PreselectFPSelector(top_pct=0.2, bottom_pct=0.2)
    preselect.fit(records, None, None)
    assert len(list(preselect.score(["doc high signal"]))) == 1
    preselect.save(str(tmp_path / "preselect"))
    preselect.load(str(tmp_path / "preselect"))

    kd = KDLossSelector(int_bit=4, top_pct=0.2, bottom_pct=0.2)
    kd.fit(records, None, None)
    assert len(list(kd.score(["doc high signal"]))) == 1
    kd.save(str(tmp_path / "kd"))
    kd.load(str(tmp_path / "kd"))

    docs = [CorpusDocument("a", "doc 9 token signal"), CorpusDocument("b", "unrelated")]
    filtered = list(filter_documents(docs, preselect, threshold=0.0))
    assert [doc.doc_id for doc in filtered] == ["a", "b"]
