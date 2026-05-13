#!/usr/bin/env python3
"""Pilot experiment: quantify sharp reconstruction-loss spikes in Block-AP.

This script uses the repository's EfficientQAT-style ``block_ap`` trainer.
It is intentionally lightweight: a small transformer-like stack and a synthetic
calibration stream with periodic outlier batches make loss spikes easy to
observe before moving the same analysis to TinyLlama/C4.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn

import baps_qat.quantization  # noqa: F401
import baps_qat.training  # noqa: F401
from baps_qat.core.registry import TRAINER_REGISTRY
from baps_qat.evaluation.loss_spike import classify_loss_points
from baps_qat.quantization.qmodel_builder import build_quantized_model
from baps_qat.utils.io import save_json
from baps_qat.utils.seed import seed_everything


class ToyResidualBlock(nn.Module):
    """Small residual MLP block with transformer-like signal propagation."""

    def __init__(self, hidden_size: int):
        """Create one residual block."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply a residual update."""
        return hidden_states + 0.1 * self.net(hidden_states)


class ToyBlockModel(nn.Module):
    """Small decoder-block stack exposing ``.blocks`` like the trainers expect."""

    def __init__(self, hidden_size: int, num_blocks: int):
        """Create a toy block model."""
        super().__init__()
        self.blocks = nn.ModuleList([ToyResidualBlock(hidden_size) for _ in range(num_blocks)])

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Forward hidden states through all blocks."""
        output = hidden_states
        for block in self.blocks:
            output = block(output)
        return output


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default="outputs/pilot_efficientqat_spikes")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-blocks", type=int, default=6)
    parser.add_argument("--hidden-size", type=int, default=96)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-batches", type=int, default=24)
    parser.add_argument("--epochs-per-block", type=int, default=3)
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--lr-step", type=float, default=2e-3)
    parser.add_argument("--lr-weight", type=float, default=2e-3)
    parser.add_argument("--student-noise", type=float, default=0.03)
    parser.add_argument("--outlier-every", type=int, default=3)
    parser.add_argument("--outlier-scale", type=float, default=8.0)
    parser.add_argument("--k-sigma", type=float, default=0.75)
    parser.add_argument("--local-prominence-sigma", type=float, default=0.5)
    parser.add_argument("--high-loss-quantile", type=float, default=0.90)
    parser.add_argument("--plot", action="store_true", help="Write a PNG plot if matplotlib is installed.")
    return parser.parse_args()


def main() -> None:
    """Run the pilot experiment and write artifacts."""
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device(args.device)
    output_dir = make_output_dir(args.output_root)

    teacher = ToyBlockModel(args.hidden_size, args.num_blocks).to(device).eval()
    student = build_quantized_model(
        teacher,
        {
            "name": "uniform",
            "kwargs": {
                "bits": args.bits,
                "group_size": -1,
                "symmetric": True,
                "activation_bits": 16,
            },
        },
    ).to(device)
    perturb_student(student, args.student_noise)

    batches = build_hidden_batches(
        teacher=teacher,
        num_batches=args.num_batches,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        hidden_size=args.hidden_size,
        outlier_every=args.outlier_every,
        outlier_scale=args.outlier_scale,
        device=device,
    )

    trainer = TRAINER_REGISTRY.build(
        {
            "name": "block_ap",
            "kwargs": {
                "recon_loss": "mse",
                "lr_step": args.lr_step,
                "lr_weight": args.lr_weight,
                "epochs_per_window": args.epochs_per_block,
                "grad_accum": 1,
                "spike_detector_cfg": {"k_sigma": args.k_sigma},
            },
        }
    )
    start = time.perf_counter()
    trainer.setup(teacher, student, batches)
    metrics = trainer.run()
    wall_time_sec = time.perf_counter() - start

    analysis = analyze_block_curves(
        metrics,
        batches,
        k_sigma=args.k_sigma,
        local_prominence_sigma=args.local_prominence_sigma,
        high_loss_quantile=args.high_loss_quantile,
    )
    payload = {
        "experiment": "efficientqat_block_ap_spikes",
        "note": "Uses repository BlockAPTrainer, an EfficientQAT-style block reconstruction baseline.",
        "config": vars(args),
        "wall_time_sec": wall_time_sec,
        "trainer_metrics": metrics,
        "spike_analysis": analysis,
    }

    save_json(payload, output_dir / "metrics.json")
    write_loss_curves_csv(metrics, batches, analysis, output_dir / "loss_curves.csv")
    if args.plot:
        maybe_plot_curves(metrics, analysis, output_dir / "loss_curves.png")

    print_summary(output_dir, analysis, wall_time_sec)


def make_output_dir(output_root: str) -> Path:
    """Create a timestamped output directory."""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_dir = Path(output_root) / timestamp
    output_dir.mkdir(parents=True, exist_ok=False)
    return output_dir


def perturb_student(model: nn.Module, noise_std: float) -> None:
    """Perturb student weights to make reconstruction dynamics visible."""
    if noise_std <= 0:
        return
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "scale" in name:
                continue
            param.add_(noise_std * torch.randn_like(param))


def build_hidden_batches(
    teacher: ToyBlockModel,
    num_batches: int,
    batch_size: int,
    seq_len: int,
    hidden_size: int,
    outlier_every: int,
    outlier_scale: float,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Create cached block-input hidden states with periodic outlier batches."""
    batches: list[dict[str, Any]] = []
    with torch.no_grad():
        for batch_idx in range(num_batches):
            hidden = torch.randn(batch_size, seq_len, hidden_size, device=device)
            is_outlier = outlier_every > 0 and (batch_idx + 1) % outlier_every == 0
            if is_outlier:
                hidden = hidden * outlier_scale + outlier_scale

            hidden_by_block: dict[int, torch.Tensor] = {}
            current = hidden
            for block_idx, block in enumerate(teacher.blocks):
                hidden_by_block[block_idx] = current.detach().clone()
                current = block(current)

            batches.append(
                {
                    "hidden_states_by_block": hidden_by_block,
                    "data_id": f"batch-{batch_idx:04d}",
                    "batch_idx": batch_idx,
                    "is_outlier": is_outlier,
                }
            )
    return batches


def analyze_block_curves(
    metrics: dict[str, Any],
    batches: list[dict[str, Any]],
    k_sigma: float,
    local_prominence_sigma: float,
    high_loss_quantile: float,
) -> dict[str, Any]:
    """Detect jump spikes, local peaks, and high-loss points for each block."""
    block_summaries: list[dict[str, Any]] = []
    total_spikes = 0
    total_local_peaks = 0
    total_high_loss = 0
    total_steps = 0

    for window in metrics["windows"]:
        block_idx = int(window["block_indices"][0])
        curve = [float(value) for value in window["loss_curve"]]
        labels = classify_loss_points(
            curve,
            jump_k_sigma=k_sigma,
            local_prominence_sigma=local_prominence_sigma,
            high_loss_quantile=high_loss_quantile,
        )
        spike_indices = labels["jump_spikes"]
        local_peak_indices = labels["local_peaks"]
        high_loss_indices = labels["high_loss_points"]
        spike_set = set(spike_indices)
        outlier_steps = [
            step for step in range(len(curve)) if bool(batches[step % len(batches)]["is_outlier"])
        ]
        deltas = np.diff(np.asarray(curve, dtype=float)) if len(curve) > 1 else np.asarray([])
        median_loss = float(np.median(curve)) if curve else 0.0
        max_jump = float(np.max(deltas)) if deltas.size else 0.0
        spike_records = [
            {
                "step": int(step),
                "epoch": int(step // len(batches)),
                "batch_idx": int(step % len(batches)),
                "data_id": batches[step % len(batches)]["data_id"],
                "is_outlier": bool(batches[step % len(batches)]["is_outlier"]),
                "loss": float(curve[step]),
                "jump_from_previous": float(curve[step] - curve[step - 1]) if step > 0 else 0.0,
            }
            for step in spike_indices
        ]
        local_peak_records = [
            build_step_record(step, curve, batches)
            for step in local_peak_indices
        ]
        high_loss_records = [
            build_step_record(step, curve, batches)
            for step in high_loss_indices
        ]
        outlier_spike_hits = len(set(outlier_steps) & spike_set)
        outlier_spike_recall = outlier_spike_hits / max(1, len(outlier_steps))
        summary = {
            "block_idx": block_idx,
            "num_steps": len(curve),
            "num_spikes": len(spike_indices),
            "num_jump_spikes": len(spike_indices),
            "num_local_peaks": len(local_peak_indices),
            "num_high_loss_points": len(high_loss_indices),
            "spike_rate": len(spike_indices) / max(1, len(curve)),
            "jump_spike_rate": len(spike_indices) / max(1, len(curve)),
            "local_peak_rate": len(local_peak_indices) / max(1, len(curve)),
            "high_loss_rate": len(high_loss_indices) / max(1, len(curve)),
            "outlier_spike_recall": outlier_spike_recall,
            "initial_loss": float(curve[0]) if curve else 0.0,
            "final_loss": float(curve[-1]) if curve else 0.0,
            "median_loss": median_loss,
            "p95_loss": float(np.percentile(curve, 95)) if curve else 0.0,
            "max_jump": max_jump,
            "spikes": spike_records,
            "jump_spikes": spike_records,
            "local_peaks": local_peak_records,
            "high_loss_points": high_loss_records,
        }
        block_summaries.append(summary)
        total_spikes += len(spike_indices)
        total_local_peaks += len(local_peak_indices)
        total_high_loss += len(high_loss_indices)
        total_steps += len(curve)

    return {
        "k_sigma": k_sigma,
        "local_prominence_sigma": local_prominence_sigma,
        "high_loss_quantile": high_loss_quantile,
        "num_blocks": len(block_summaries),
        "total_spikes": total_spikes,
        "total_jump_spikes": total_spikes,
        "total_local_peaks": total_local_peaks,
        "total_high_loss_points": total_high_loss,
        "total_steps": total_steps,
        "overall_spike_rate": total_spikes / max(1, total_steps),
        "overall_jump_spike_rate": total_spikes / max(1, total_steps),
        "overall_local_peak_rate": total_local_peaks / max(1, total_steps),
        "overall_high_loss_rate": total_high_loss / max(1, total_steps),
        "blocks": block_summaries,
    }


def build_step_record(step: int, curve: list[float], batches: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a per-step marker record."""
    return {
        "step": int(step),
        "epoch": int(step // len(batches)),
        "batch_idx": int(step % len(batches)),
        "data_id": batches[step % len(batches)]["data_id"],
        "is_outlier": bool(batches[step % len(batches)]["is_outlier"]),
        "loss": float(curve[step]),
        "jump_from_previous": float(curve[step] - curve[step - 1]) if step > 0 else 0.0,
    }


def write_loss_curves_csv(
    metrics: dict[str, Any],
    batches: list[dict[str, Any]],
    analysis: dict[str, Any],
    path: Path,
) -> None:
    """Write per-step loss curves with spike labels."""
    spike_by_block = {
        int(block["block_idx"]): {int(spike["step"]) for spike in block["jump_spikes"]}
        for block in analysis["blocks"]
    }
    local_peak_by_block = {
        int(block["block_idx"]): {int(peak["step"]) for peak in block["local_peaks"]}
        for block in analysis["blocks"]
    }
    high_loss_by_block = {
        int(block["block_idx"]): {int(point["step"]) for point in block["high_loss_points"]}
        for block in analysis["blocks"]
    }
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "block_idx",
                "step",
                "epoch",
                "batch_idx",
                "data_id",
                "is_outlier",
                "is_spike",
                "is_jump_spike",
                "is_local_peak",
                "is_high_loss",
                "loss",
            ],
        )
        writer.writeheader()
        for window in metrics["windows"]:
            block_idx = int(window["block_indices"][0])
            for step, loss in enumerate(window["loss_curve"]):
                batch = batches[step % len(batches)]
                writer.writerow(
                    {
                        "block_idx": block_idx,
                        "step": step,
                        "epoch": step // len(batches),
                        "batch_idx": batch["batch_idx"],
                        "data_id": batch["data_id"],
                        "is_outlier": batch["is_outlier"],
                        "is_spike": step in spike_by_block[block_idx],
                        "is_jump_spike": step in spike_by_block[block_idx],
                        "is_local_peak": step in local_peak_by_block[block_idx],
                        "is_high_loss": step in high_loss_by_block[block_idx],
                        "loss": float(loss),
                    }
                )


def maybe_plot_curves(metrics: dict[str, Any], analysis: dict[str, Any], path: Path) -> None:
    """Plot loss curves if matplotlib is available."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipping PNG plot.")
        return

    num_blocks = len(metrics["windows"])
    fig, axes = plt.subplots(num_blocks, 1, figsize=(10, max(2, 1.8 * num_blocks)), sharex=True)
    if num_blocks == 1:
        axes = [axes]
    block_analysis = {block["block_idx"]: block for block in analysis["blocks"]}
    for axis, window in zip(axes, metrics["windows"], strict=False):
        block_idx = int(window["block_indices"][0])
        curve = [float(value) for value in window["loss_curve"]]
        axis.plot(curve, linewidth=1.2)
        high_loss = block_analysis[block_idx]["high_loss_points"]
        if high_loss:
            xs = [point["step"] for point in high_loss]
            axis.scatter(xs, [curve[step] for step in xs], s=22, color="#7030A0", marker="s")
        local_peaks = block_analysis[block_idx]["local_peaks"]
        if local_peaks:
            xs = [peak["step"] for peak in local_peaks]
            axis.scatter(xs, [curve[step] for step in xs], s=26, color="#F4A000", marker="^")
        jump_spikes = block_analysis[block_idx]["jump_spikes"]
        if jump_spikes:
            xs = [spike["step"] for spike in jump_spikes]
            axis.scatter(xs, [curve[step] for step in xs], s=22, color="#C00000", marker="o")
        axis.set_ylabel(f"block {block_idx}")
    axes[0].scatter([], [], s=22, color="#C00000", marker="o", label="jump spike")
    axes[0].scatter([], [], s=26, color="#F4A000", marker="^", label="local peak")
    axes[0].scatter([], [], s=22, color="#7030A0", marker="s", label="high loss")
    axes[0].legend(loc="upper right", ncol=3, fontsize=8, frameon=False)
    axes[-1].set_xlabel("training step")
    fig.suptitle("EfficientQAT-style Block-AP reconstruction loss spikes")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def print_summary(output_dir: Path, analysis: dict[str, Any], wall_time_sec: float) -> None:
    """Print a compact terminal summary."""
    print(f"Output directory: {output_dir}")
    print(f"Wall time: {wall_time_sec:.2f}s")
    print(
        "Overall spikes: "
        f"{analysis['total_spikes']}/{analysis['total_steps']} "
        f"({100.0 * analysis['overall_spike_rate']:.2f}%)"
    )
    for block in analysis["blocks"]:
        print(
            "block "
            f"{block['block_idx']:02d}: spikes={block['num_spikes']:02d}/"
            f"{block['num_steps']} rate={100.0 * block['spike_rate']:.2f}% "
            f"outlier_recall={100.0 * block['outlier_spike_recall']:.1f}% "
            f"max_jump={block['max_jump']:.4g}"
        )


if __name__ == "__main__":
    main()
