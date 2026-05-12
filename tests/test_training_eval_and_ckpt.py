from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

import baps_qat.training  # noqa: F401
from baps_qat.core.registry import TRAINER_REGISTRY
from baps_qat.core.types import DocLossRecord
from baps_qat.evaluation.analysis import loss_distribution_across_bits, ranking_stability, spike_attribution
from baps_qat.evaluation.harness import run_lm_eval_harness
from baps_qat.evaluation.loss_spike import detect_loss_spikes
from baps_qat.evaluation.ppl import compute_perplexity
from baps_qat.quantization.qmodel_builder import build_quantized_model
from baps_qat.training.ckpt import latest_checkpoint, load_checkpoint, save_checkpoint
from baps_qat.training.losses import FisherMSELoss, KDLoss, MSEReconstructionLoss
from baps_qat.training.schedulers import linear_warmup_decay


class TinyTokenizer:
    def __call__(self, text: str, return_tensors: str = "pt", **kwargs):
        return {
            "input_ids": torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
            "attention_mask": torch.ones(1, 4, dtype=torch.long),
        }


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=4)
        self.embed = nn.Embedding(8, 4)
        self.blocks = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4)])
        self.lm_head = nn.Linear(4, 8)

    def forward(self, input_ids=None, attention_mask=None, labels=None):
        hidden = self.embed(input_ids)
        for block in self.blocks:
            hidden = torch.tanh(block(hidden))
        logits = self.lm_head(hidden)
        loss = None
        if labels is not None:
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.size(-1)),
                labels[:, 1:].reshape(-1),
            )
        return SimpleNamespace(loss=loss, logits=logits)


def test_losses_scheduler_and_checkpoint(tmp_path: Path) -> None:
    student = torch.tensor([[1.0, 2.0]])
    teacher = torch.tensor([[0.0, 2.0]])
    assert MSEReconstructionLoss()(student, teacher).item() == 0.5
    assert FisherMSELoss()(student, teacher, fisher=torch.tensor([[2.0, 1.0]])).item() == 1.0
    assert KDLoss(temperature=2.0)(student, teacher).item() >= 0.0

    model = nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = linear_warmup_decay(optimizer, total_steps=4, warmup_steps=1)
    optimizer.step()
    scheduler.step()
    assert optimizer.param_groups[0]["lr"] >= 0.0

    ckpt_path = tmp_path / "ckpt.pt"
    save_checkpoint(ckpt_path, model, optimizer=optimizer, step=3, extra={"ok": True})
    assert latest_checkpoint(tmp_path) == ckpt_path
    loaded = load_checkpoint(ckpt_path, model, optimizer=optimizer)
    assert loaded == {"step": 3, "extra": {"ok": True}}


def test_eval_analysis_ppl_and_harness_dry_run(tmp_path: Path) -> None:
    records = [
        DocLossRecord("a", "a", {16: 0.1, 4: 0.2, 2: 0.4}, 4),
        DocLossRecord("b", "b", {16: 0.2, 4: 0.3, 2: 0.5}, 4),
        DocLossRecord("c", "c", {16: 0.3, 4: 0.4, 2: 0.6}, 4),
    ]
    summary = loss_distribution_across_bits(records, tmp_path / "dist.json")
    assert summary["fp_bit"] == 16
    stability = ranking_stability(records, top_k=2)
    assert "4" in stability["bits"]

    curve = [1.0, 0.9, 0.8, 3.0, 0.7]
    spikes = detect_loss_spikes(curve)
    attribution = spike_attribution(
        curve,
        [{"data_id": str(idx), "baps_score": idx / 10, "losses": {4: loss}} for idx, loss in enumerate(curve)],
        bit=4,
        block_idx=1,
    )
    assert len(attribution["spikes"]) == len(spikes)

    model = TinyLM()
    ppl = compute_perplexity(model, TinyTokenizer(), ["abcd"], max_length=8, device="cpu")
    assert ppl["ppl"] > 0

    harness = run_lm_eval_harness("hf", ["wikitext"], tmp_path / "eval.json", dry_run=True)
    assert "python" in harness["command"][0]


def test_trainers_block_ap_e2e_and_error_paths() -> None:
    torch.manual_seed(0)
    teacher = TinyLM()
    student = build_quantized_model(teacher, {"name": "uniform", "kwargs": {"bits": 4}})
    data = [{"hidden_states_by_block": {0: torch.randn(1, 2, 4), 1: torch.randn(1, 2, 4)}}]

    block_ap = TRAINER_REGISTRY.build({"name": "block_ap", "kwargs": {"epochs_per_window": 1}})
    block_ap.setup(teacher, student, data)
    assert block_ap.run()["trainer"] == "block_ap"

    e2e = TRAINER_REGISTRY.build({"name": "e2e_qp", "kwargs": {"epochs_per_window": 1}})
    e2e.setup(teacher, student, data)
    assert e2e.run()["trainer"] == "e2e_qp"

    with torch.no_grad():
        no_optimizer = TRAINER_REGISTRY.build(
            {"name": "multi_block", "kwargs": {"train_weights": False, "epochs_per_window": 1}}
        )
        no_optimizer.setup(nn.Sequential(nn.Identity()), nn.Sequential(nn.Identity()), [torch.randn(1, 2, 4)])
        result = no_optimizer.train_block_group([0])
        assert result["loss_curve"] == []
