import copy

import torch
import torch.nn as nn

import baps_qat.quantization  # noqa: F401
import baps_qat.training  # noqa: F401
from baps_qat.core.registry import TRAINER_REGISTRY
from baps_qat.quantization.qmodel_builder import build_quantized_model


class TinyBlockModel(nn.Module):
    def __init__(self, dim: int = 8, num_blocks: int = 3):
        super().__init__()
        self.blocks = nn.ModuleList(
            [nn.Sequential(nn.Linear(dim, dim), nn.Tanh(), nn.Linear(dim, dim)) for _ in range(num_blocks)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x


def test_multi_block_trainer_runs() -> None:
    torch.manual_seed(0)
    teacher = TinyBlockModel()
    student = build_quantized_model(
        copy.deepcopy(teacher),
        {"name": "uniform", "kwargs": {"bits": 4, "group_size": -1, "symmetric": True}},
    )
    data = [{"hidden_states": torch.randn(2, 5, 8)} for _ in range(3)]
    trainer = TRAINER_REGISTRY.build(
        {
            "name": "multi_block",
            "kwargs": {
                "window_size": 2,
                "stride": 1,
                "epochs_per_window": 1,
                "lr_step": 1e-3,
                "lr_weight": 1e-4,
            },
        }
    )
    trainer.setup(teacher, student, data)
    metrics = trainer.run()
    assert metrics["num_windows"] == 2
    assert metrics["final_loss"] >= 0.0

