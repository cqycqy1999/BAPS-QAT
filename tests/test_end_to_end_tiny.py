from types import SimpleNamespace
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import baps_qat.quantization  # noqa: F401
import baps_qat.selection  # noqa: F401
import baps_qat.training  # noqa: F401
from baps_qat.core.registry import SELECTOR_REGISTRY, TRAINER_REGISTRY
from baps_qat.evaluation.analysis import ranking_stability
from baps_qat.evaluation.ppl import compute_perplexity
from baps_qat.quantization.qmodel_builder import build_quantized_model
from baps_qat.selection.loss_collector import collect_doc_losses


class TinyTokenizer:
    def __init__(self, vocab_size: int = 32):
        self.vocab_size = vocab_size
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"

    def __call__(self, text: str, return_tensors: str = "pt", **kwargs):
        ids = [2 + (ord(ch) % (self.vocab_size - 2)) for ch in text][:16]
        if len(ids) < 2:
            ids = [2, 3]
        return {
            "input_ids": torch.tensor([ids], dtype=torch.long),
            "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
        }


class TinyLM(nn.Module):
    def __init__(self, vocab_size: int = 32, dim: int = 8, num_blocks: int = 2):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=dim)
        self.embed = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList(
            [nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim)) for _ in range(num_blocks)]
        )
        self.lm_head = nn.Linear(dim, vocab_size)

    def forward(self, input_ids=None, attention_mask=None, labels=None):
        hidden = self.embed(input_ids)
        for block in self.blocks:
            hidden = block(hidden)
        logits = self.lm_head(hidden)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1))
        return SimpleNamespace(loss=loss, logits=logits)


def test_tiny_pipeline() -> None:
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    tokenizer = TinyTokenizer()
    teacher = TinyLM()
    q4 = build_quantized_model(
        teacher,
        {"name": "uniform", "kwargs": {"bits": 4, "group_size": -1, "symmetric": True}},
    )
    q2 = build_quantized_model(
        teacher,
        {"name": "uniform", "kwargs": {"bits": 2, "group_size": -1, "symmetric": True}},
    )
    docs = [
        "stable quantization text alpha",
        "stable quantization text beta",
        "noisy calibration text gamma",
        "noisy calibration text delta",
    ]
    records = list(collect_doc_losses(docs, tokenizer, teacher, {4: q4, 2: q2}, bits=[16, 4, 2]))
    assert len(records) == 4
    stability = ranking_stability(records, top_k=2)
    assert "bits" in stability

    selector = SELECTOR_REGISTRY.build(
        {"name": "baps", "kwargs": {"bits": [16, 4, 2], "top_pct": 0.5, "bottom_pct": 0.5, "min_tokens": 1}}
    )
    selector.fit(records, None, None)
    scores = list(selector.score(docs))
    assert len(scores) == len(docs)

    fp_ppl = compute_perplexity(teacher, tokenizer, docs)["ppl"]
    q4_ppl = compute_perplexity(q4, tokenizer, docs)["ppl"]
    assert q4_ppl < fp_ppl * 3.0

    train_student = build_quantized_model(
        teacher,
        {"name": "uniform", "kwargs": {"bits": 2, "group_size": -1, "symmetric": True}},
    )
    with torch.no_grad():
        for param in train_student.blocks.parameters():
            param.add_(0.05 * torch.randn_like(param))
    trainer = TRAINER_REGISTRY.build(
        {
            "name": "multi_block",
            "kwargs": {
                "window_size": 2,
                "stride": 1,
                "epochs_per_window": 15,
                "lr_step": 1e-2,
                "lr_weight": 5e-2,
            },
        }
    )
    data = [{"hidden_states": torch.randn(2, 6, teacher.config.hidden_size)} for _ in range(8)]
    start = time.perf_counter()
    trainer.setup(teacher, train_student, data)
    metrics = trainer.run()
    wall_clock = time.perf_counter() - start
    loss_curve = [loss for window in metrics["windows"] for loss in window["loss_curve"]]
    nan_or_inf_count = sum(not math.isfinite(loss) for loss in loss_curve)

    assert metrics["num_windows"] == 1
    assert wall_clock < 15 * 60
    if torch.cuda.is_available():
        peak_gb = torch.cuda.max_memory_allocated() / 1024**3
        assert peak_gb < 40
    assert loss_curve[-1] < loss_curve[0] * 0.8
    assert nan_or_inf_count == 0
