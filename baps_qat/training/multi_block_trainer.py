"""Multi-block joint QAT trainer."""

from __future__ import annotations

import time
from collections.abc import Iterable, Iterator
from dataclasses import asdict
from typing import Any

import torch
import torch.nn as nn

from baps_qat.core.base import LossFunction, QATTrainer
from baps_qat.core.registry import LOSS_REGISTRY, TRAINER_REGISTRY
from baps_qat.core.types import BlockTrainResult
from baps_qat.models.block_extractor import iter_block_windows
from baps_qat.quantization.qmodel_builder import QuantizedLinear
import baps_qat.training.losses as _losses  # noqa: F401


@TRAINER_REGISTRY.register("multi_block")
class MultiBlockTrainer(QATTrainer):
    """Train k consecutive transformer blocks jointly against FP hidden states."""

    def __init__(
        self,
        window_size: int = 4,
        stride: int = 2,
        recon_loss: str = "mse",
        recon_target: str = "hidden",
        lr_step: float = 1e-4,
        lr_weight: float = 1e-5,
        epochs_per_window: int = 1,
        grad_accum: int = 1,
        spike_detector_cfg: dict[str, Any] | None = None,
        train_weights: bool = True,
    ):
        """Initialize the multi-block trainer."""
        self.window_size = int(window_size)
        self.stride = int(stride)
        self.recon_loss = recon_loss
        self.recon_target = recon_target
        self.lr_step = float(lr_step)
        self.lr_weight = float(lr_weight)
        self.epochs_per_window = int(epochs_per_window)
        self.grad_accum = int(grad_accum)
        self.spike_detector_cfg = spike_detector_cfg or {"k_sigma": 3.0}
        self.train_weights = bool(train_weights)
        self.loss_fn: LossFunction = LOSS_REGISTRY.build({"name": recon_loss, "kwargs": {}})
        self.fp_model: nn.Module | None = None
        self.q_model: nn.Module | None = None
        self.data_iter: Iterable[Any] | None = None
        self.fp_blocks: list[nn.Module] = []
        self.q_blocks: list[nn.Module] = []

    def setup(self, fp_model: nn.Module, q_model: nn.Module, data_iter: Iterable[Any]) -> None:
        """Attach teacher, student, and reconstruction data."""
        self.fp_model = fp_model.eval()
        self.q_model = q_model.train()
        self.data_iter = data_iter
        self.fp_blocks = _get_blocks(fp_model)
        self.q_blocks = _get_blocks(q_model)
        if len(self.fp_blocks) != len(self.q_blocks):
            raise ValueError("Teacher and student must expose the same number of blocks")

    def train_block_group(self, block_indices: list[int]) -> dict[str, Any]:
        """Train one window of consecutive blocks."""
        if self.data_iter is None:
            raise RuntimeError("Call setup before train_block_group")
        start_time = time.time()
        teacher_blocks = [self.fp_blocks[idx].eval() for idx in block_indices]
        student_blocks = [self.q_blocks[idx].train() for idx in block_indices]
        optimizer = self._build_optimizer(student_blocks)
        loss_curve: list[float] = []
        if optimizer is None:
            return asdict(
                BlockTrainResult(
                    block_indices=block_indices,
                    final_loss=0.0,
                    loss_curve=[],
                    spike_count=0,
                    wall_time_sec=time.time() - start_time,
                )
            )

        optimizer.zero_grad(set_to_none=True)
        step_in_accum = 0
        for _epoch in range(self.epochs_per_window):
            for batch in self._iter_batches():
                hidden = _batch_hidden(batch, block_indices[0])
                fisher = batch.get("fisher") if isinstance(batch, dict) else None
                with torch.no_grad():
                    target = _forward_blocks(teacher_blocks, hidden)
                pred = _forward_blocks(student_blocks, hidden)
                loss = self.loss_fn(pred, target, fisher=fisher) / self.grad_accum
                loss.backward()
                step_in_accum += 1
                if step_in_accum % self.grad_accum == 0:
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                loss_curve.append(float(loss.detach().cpu()) * self.grad_accum)
        if step_in_accum % self.grad_accum != 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        final_loss = loss_curve[-1] if loss_curve else 0.0
        result = BlockTrainResult(
            block_indices=block_indices,
            final_loss=final_loss,
            loss_curve=loss_curve,
            spike_count=_count_spikes(loss_curve, self.spike_detector_cfg.get("k_sigma", 3.0)),
            wall_time_sec=time.time() - start_time,
        )
        return asdict(result)

    def run(self) -> dict[str, Any]:
        """Run multi-block training over all block windows."""
        if not self.q_blocks:
            raise RuntimeError("Call setup before run")
        results = []
        for block_indices in iter_block_windows(len(self.q_blocks), self.window_size, self.stride):
            results.append(self.train_block_group(block_indices))
        final_loss = results[-1]["final_loss"] if results else 0.0
        return {
            "trainer": "multi_block",
            "num_windows": len(results),
            "final_loss": final_loss,
            "windows": results,
        }

    def _build_optimizer(self, blocks: list[nn.Module]) -> torch.optim.Optimizer | None:
        """Build optimizer with separate quantizer-step and weight groups."""
        quant_params: list[nn.Parameter] = []
        for block in blocks:
            for module in block.modules():
                if isinstance(module, QuantizedLinear):
                    quant_params.extend(module.weight_quantizer.learnable_params)
                    if module.activation_quantizer is not None:
                        quant_params.extend(module.activation_quantizer.learnable_params)
        quant_ids = {id(param) for param in quant_params}
        weight_params = [
            param
            for block in blocks
            for param in block.parameters()
            if param.requires_grad and id(param) not in quant_ids
        ]
        param_groups = []
        if quant_params:
            param_groups.append({"params": quant_params, "lr": self.lr_step})
        if self.train_weights and weight_params:
            param_groups.append({"params": weight_params, "lr": self.lr_weight})
        if not param_groups:
            return None
        return torch.optim.AdamW(param_groups)

    def _iter_batches(self) -> Iterator[Any]:
        """Return a fresh iterator over data when possible."""
        if self.data_iter is None:
            return iter(())
        if callable(self.data_iter):
            return iter(self.data_iter())
        return iter(self.data_iter)


def _get_blocks(model: nn.Module) -> list[nn.Module]:
    """Resolve block lists from toy and HF-style models."""
    if hasattr(model, "blocks"):
        return list(getattr(model, "blocks"))
    if hasattr(model, "layers"):
        return list(getattr(model, "layers"))
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return list(model.model.layers)
    if isinstance(model, nn.Sequential):
        return list(model)
    raise AttributeError("Model must expose blocks, layers, model.layers, or be nn.Sequential")


def _batch_hidden(batch: Any, block_start: int = 0) -> torch.Tensor:
    """Extract hidden states from trainer batches."""
    if isinstance(batch, torch.Tensor):
        return batch
    if isinstance(batch, dict):
        by_block = batch.get("hidden_states_by_block")
        if by_block is not None:
            if isinstance(by_block, dict):
                return by_block[block_start]
            return by_block[block_start]
        hidden = batch.get("hidden_states", batch.get("input"))
        if hidden is None:
            raise KeyError("Batch dict must contain 'hidden_states' or 'input'")
        return hidden
    raise TypeError(f"Unsupported trainer batch type: {type(batch)!r}")


def _forward_blocks(blocks: list[nn.Module], hidden: torch.Tensor) -> torch.Tensor:
    """Forward hidden states through a block list."""
    output = hidden
    for block in blocks:
        output = block(output)
        if isinstance(output, tuple):
            output = output[0]
        if hasattr(output, "last_hidden_state"):
            output = output.last_hidden_state
    return output


def _count_spikes(curve: list[float], k_sigma: float) -> int:
    """Count adjacent loss jumps larger than ``k_sigma`` standard deviations."""
    if len(curve) < 3:
        return 0
    deltas = torch.tensor([curve[idx] - curve[idx - 1] for idx in range(1, len(curve))])
    threshold = deltas.mean() + float(k_sigma) * deltas.std(unbiased=False)
    return int((deltas > threshold).sum().item())
