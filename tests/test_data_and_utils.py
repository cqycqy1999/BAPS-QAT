import json
import logging
from pathlib import Path

import torch

from baps_qat.core.config import ComponentConfig, build_component, make_output_dir, validate_component_config
from baps_qat.core.registry import Registry
from baps_qat.data.corpus import Corpus, CorpusDocument
from baps_qat.data.loader import JsonlReader
from baps_qat.data.pack import pack_token_stream
from baps_qat.data.tokenize import stream_tokenize
from baps_qat.utils.distributed import LocalAccelerator, get_accelerator
from baps_qat.utils.io import ensure_dir, load_json, read_jsonl, save_json, write_jsonl
from baps_qat.utils.logging import setup_logging
from baps_qat.utils.seed import seed_everything


class DummyTokenizer:
    def __call__(self, text: str, **kwargs):
        return {"input_ids": [ord(char) % 10 for char in text]}


def test_jsonl_reader_corpus_tokenize_pack_and_io(tmp_path: Path) -> None:
    path = tmp_path / "docs.jsonl"
    rows = [{"id": "a", "text": "abcd", "source": "toy"}, {"id": "b", "text": "ef"}]
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")

    docs = list(JsonlReader(path))
    assert docs[0] == CorpusDocument("a", "abcd", {"id": "a", "source": "toy"})

    corpus = Corpus(lambda: iter(docs))
    assert list(corpus.iter_texts()) == ["abcd", "ef"]
    assert list(corpus.filter(lambda doc: doc.doc_id == "b"))[0].text == "ef"

    tokenized = list(stream_tokenize(corpus, DummyTokenizer(), max_length=8))
    assert tokenized[0]["doc_id"] == "a"
    packed = list(pack_token_stream(tokenized, seq_len=3, drop_last=False, eos_token_id=9))
    assert packed[0]["labels"] == packed[0]["input_ids"]

    out_dir = ensure_dir(tmp_path / "nested")
    save_json({"b": 2, "a": [1]}, out_dir / "payload.json")
    assert load_json(out_dir / "payload.json") == {"a": [1], "b": 2}
    write_jsonl(rows, out_dir / "rows.jsonl")
    assert list(read_jsonl(out_dir / "rows.jsonl")) == rows


def test_config_seed_logging_and_distributed(tmp_path: Path) -> None:
    validate_component_config(ComponentConfig(name="x", kwargs={}))

    registry = Registry("component")

    @registry.register("dummy")
    class Dummy:
        def __init__(self, value: int):
            self.value = value

    assert build_component(registry, {"name": "dummy", "kwargs": {"value": 3}}).value == 3
    out = make_output_dir("exp", output_root=str(tmp_path))
    assert out.exists()

    seed_everything(123)
    first = torch.rand(1)
    seed_everything(123)
    assert torch.allclose(first, torch.rand(1))

    logger = setup_logging("INFO")
    assert isinstance(logger, logging.Logger)

    local = LocalAccelerator()
    assert local.prepare(1) == 1
    assert local.prepare(1, 2) == (1, 2)
    accelerator = get_accelerator()
    assert hasattr(accelerator, "prepare")

