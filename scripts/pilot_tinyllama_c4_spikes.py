#!/usr/bin/env python3
"""Pilot experiment: TinyLlama/C4 Block-AP reconstruction-loss spikes.

This is the real-data counterpart of ``pilot_efficientqat_spikes.py``. It
loads TinyLlama, streams C4 validation documents, caches true decoder-block
activations, then runs an EfficientQAT-style one-block reconstruction loop on a
quantized student block. The output quantifies whether sharp loss spikes appear
in real block reconstruction curves.
"""

from __future__ import annotations

import argparse
import csv
import json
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
import torch.nn.functional as F

import baps_qat.quantization  # noqa: F401
from baps_qat.evaluation.loss_spike import classify_loss_points, detect_loss_spikes
from baps_qat.quantization.qmodel_builder import QuantizedLinear, build_quantized_block
from baps_qat.utils.io import save_json
from baps_qat.utils.seed import seed_everything


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default="outputs/pilot_tinyllama_c4_spikes")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model-name", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--dataset-name", default="allenai/c4")
    parser.add_argument("--dataset-config", default="en")
    parser.add_argument("--dataset-split", default="validation")
    parser.add_argument("--streaming", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num-batches", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--min-chars", type=int, default=256)
    parser.add_argument("--max-blocks", type=int, default=0, help="0 means all decoder blocks.")
    parser.add_argument("--epochs-per-block", type=int, default=1)
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--lr-step", type=float, default=1e-3)
    parser.add_argument("--lr-weight", type=float, default=1e-5)
    parser.add_argument("--train-weights", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--k-sigma", type=float, default=1.0)
    parser.add_argument("--local-prominence-sigma", type=float, default=0.5)
    parser.add_argument("--high-loss-quantile", type=float, default=0.90)
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--cache-device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--plot", action="store_true", help="Write a PNG plot if matplotlib is installed.")
    return parser.parse_args()


def main() -> None:
    """Run the TinyLlama/C4 spike pilot."""
    args = parse_args()
    seed_everything(args.seed)
    torch.set_grad_enabled(True)
    device = torch.device(args.device)
    cache_device = torch.device(args.cache_device if args.cache_device == "cpu" else args.device)
    output_dir = make_output_dir(args.output_root)

    print(f"Loading model/tokenizer: {args.model_name}", flush=True)
    teacher, tokenizer = load_model_and_tokenizer(args, device)
    print("Model loaded.", flush=True)

    max_blocks = args.max_blocks if args.max_blocks > 0 else len(teacher.model.layers)
    max_blocks = min(max_blocks, len(teacher.model.layers))
    print("Streaming C4 documents...", flush=True)
    texts = load_c4_texts(args)
    print(f"Collected {len(texts)} C4 documents.", flush=True)
    token_batches = tokenize_text_batches(
        tokenizer=tokenizer,
        texts=texts,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        num_batches=args.num_batches,
        device=device,
    )

    cache_start = time.perf_counter()
    print(f"Building true activation cache for {max_blocks} block(s)...", flush=True)
    activation_cache = build_activation_cache(
        model=teacher,
        token_batches=token_batches,
        max_blocks=max_blocks,
        cache_device=cache_device,
    )
    cache_wall_time_sec = time.perf_counter() - cache_start

    train_start = time.perf_counter()
    print("Running EfficientQAT-style Block-AP reconstruction...", flush=True)
    metrics = train_block_ap_from_cache(
        teacher=teacher,
        activation_cache=activation_cache,
        max_blocks=max_blocks,
        bits=args.bits,
        epochs_per_block=args.epochs_per_block,
        lr_step=args.lr_step,
        lr_weight=args.lr_weight,
        train_weights=args.train_weights,
        k_sigma=args.k_sigma,
        device=device,
    )
    train_wall_time_sec = time.perf_counter() - train_start

    analysis = analyze_real_curves(
        metrics,
        activation_cache,
        k_sigma=args.k_sigma,
        local_prominence_sigma=args.local_prominence_sigma,
        high_loss_quantile=args.high_loss_quantile,
    )
    payload = {
        "experiment": "tinyllama_c4_block_ap_spikes",
        "note": "TinyLlama/C4 real activation cache with EfficientQAT-style Block-AP reconstruction.",
        "config": vars(args),
        "cache_wall_time_sec": cache_wall_time_sec,
        "train_wall_time_sec": train_wall_time_sec,
        "activation_cache_summary": summarize_cache(activation_cache, max_blocks),
        "trainer_metrics": metrics,
        "spike_analysis": analysis,
    }

    save_json(payload, output_dir / "metrics.json")
    write_loss_curves_csv(metrics, activation_cache, analysis, output_dir / "loss_curves.csv")
    if args.plot:
        maybe_plot_curves(metrics, analysis, output_dir / "loss_curves.png")
    print_summary(output_dir, analysis, cache_wall_time_sec, train_wall_time_sec)


def make_output_dir(output_root: str) -> Path:
    """Create a timestamped output directory."""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_dir = Path(output_root) / timestamp
    output_dir.mkdir(parents=True, exist_ok=False)
    return output_dir


def dtype_from_name(name: str) -> torch.dtype:
    """Parse dtype names."""
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[name]


def load_model_and_tokenizer(args: argparse.Namespace, device: torch.device) -> tuple[nn.Module, Any]:
    """Load TinyLlama and its tokenizer."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        use_fast=True,
        local_files_only=args.local_files_only,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=dtype_from_name(args.dtype),
        low_cpu_mem_usage=True,
        local_files_only=args.local_files_only,
    ).to(device)
    model.eval()
    model.config.use_cache = False
    return model, tokenizer


def load_c4_texts(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Load enough C4 documents for the requested number of batches."""
    from datasets import load_dataset

    needed = args.num_batches * args.batch_size
    dataset = load_dataset(
        args.dataset_name,
        args.dataset_config,
        split=args.dataset_split,
        streaming=args.streaming,
    )
    rows: list[dict[str, Any]] = []
    for row in dataset:
        text = str(row.get("text", ""))
        if len(text) < args.min_chars:
            continue
        rows.append(
            {
                "text": text,
                "url": row.get("url", ""),
                "timestamp": row.get("timestamp", ""),
            }
        )
        if len(rows) >= needed:
            break
    if len(rows) < needed:
        raise RuntimeError(f"Only collected {len(rows)} C4 documents, need {needed}")
    return rows


def tokenize_text_batches(
    tokenizer: Any,
    texts: list[dict[str, Any]],
    batch_size: int,
    seq_len: int,
    num_batches: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Tokenize C4 rows into fixed-size batches."""
    batches: list[dict[str, Any]] = []
    for batch_idx in range(num_batches):
        rows = texts[batch_idx * batch_size : (batch_idx + 1) * batch_size]
        encoded = tokenizer(
            [row["text"] for row in rows],
            return_tensors="pt",
            truncation=True,
            padding="max_length",
            max_length=seq_len,
        )
        batches.append(
            {
                "input_ids": encoded["input_ids"].to(device),
                "attention_mask": encoded["attention_mask"].to(device),
                "data_id": f"c4-batch-{batch_idx:04d}",
                "batch_idx": batch_idx,
                "urls": [row["url"] for row in rows],
                "timestamps": [row["timestamp"] for row in rows],
                "texts": [row["text"] for row in rows],
            }
        )
    return batches


def build_activation_cache(
    model: nn.Module,
    token_batches: list[dict[str, Any]],
    max_blocks: int,
    cache_device: torch.device,
) -> list[dict[str, Any]]:
    """Run TinyLlama teacher and cache true block inputs/targets."""
    try:
        from transformers.models.llama.modeling_llama import create_causal_mask
    except ImportError as exc:
        raise ImportError("TinyLlama cache construction requires transformers Llama utilities") from exc

    cache: list[dict[str, Any]] = []
    layers = list(model.model.layers[:max_blocks])
    with torch.no_grad():
        for batch in token_batches:
            input_ids = batch["input_ids"]
            attention_mask = batch["attention_mask"]
            hidden = model.model.embed_tokens(input_ids)
            position_ids = torch.arange(hidden.shape[1], device=hidden.device, dtype=torch.long).unsqueeze(0)
            position_ids = position_ids.expand(hidden.shape[0], -1)
            causal_mask = create_causal_mask(
                config=model.model.config,
                inputs_embeds=hidden,
                attention_mask=attention_mask,
                past_key_values=None,
                position_ids=position_ids,
            )
            position_embeddings = model.model.rotary_emb(hidden, position_ids=position_ids)

            hidden_states: list[torch.Tensor] = [hidden.detach()]
            current = hidden
            for layer in layers:
                current = forward_llama_block(
                    layer,
                    current,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings,
                )
                hidden_states.append(current.detach())

            cache.append(
                {
                    "hidden_states": [tensor.to(cache_device).clone() for tensor in hidden_states],
                    "attention_mask": move_mask(causal_mask, cache_device),
                    "position_ids": position_ids.to(cache_device).clone(),
                    "position_embeddings": tuple(tensor.to(cache_device).clone() for tensor in position_embeddings),
                    "data_id": batch["data_id"],
                    "batch_idx": batch["batch_idx"],
                    "urls": batch["urls"],
                    "timestamps": batch["timestamps"],
                    "n_tokens": int(attention_mask.sum().item()),
                }
            )
    return cache


def move_mask(mask: Any, device: torch.device) -> Any:
    """Move tensor masks while leaving non-tensor BlockMask objects untouched."""
    if isinstance(mask, torch.Tensor):
        return mask.to(device).clone()
    return mask


def forward_llama_block(
    block: nn.Module,
    hidden_states: torch.Tensor,
    attention_mask: Any,
    position_ids: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Forward a TinyLlama decoder block and normalize output to tensor."""
    output = block(
        hidden_states,
        attention_mask=attention_mask,
        position_ids=position_ids,
        position_embeddings=position_embeddings,
        use_cache=False,
    )
    if isinstance(output, tuple):
        return output[0]
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    return output


def train_block_ap_from_cache(
    teacher: nn.Module,
    activation_cache: list[dict[str, Any]],
    max_blocks: int,
    bits: int,
    epochs_per_block: int,
    lr_step: float,
    lr_weight: float,
    train_weights: bool,
    k_sigma: float,
    device: torch.device,
) -> dict[str, Any]:
    """Train one quantized TinyLlama block at a time from cached activations."""
    windows = []
    teacher_layers = list(teacher.model.layers[:max_blocks])
    for block_idx, source_block in enumerate(teacher_layers):
        print(f"  training block {block_idx + 1}/{max_blocks}", flush=True)
        q_block = build_quantized_block(
            source_block,
            bits=bits,
            group_size=-1,
            symmetric=True,
            activation_bits=16,
            inplace=False,
        ).to(device)
        q_block.train()
        optimizer = build_block_optimizer(q_block, lr_step, lr_weight, train_weights)
        loss_curve: list[float] = []
        start = time.perf_counter()
        for _epoch in range(epochs_per_block):
            for batch in activation_cache:
                hidden = batch["hidden_states"][block_idx].to(device)
                target = batch["hidden_states"][block_idx + 1].to(device)
                attention_mask = move_to_device(batch["attention_mask"], device)
                position_ids = batch["position_ids"].to(device)
                position_embeddings = tuple(tensor.to(device) for tensor in batch["position_embeddings"])

                pred = forward_llama_block(
                    q_block,
                    hidden,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings,
                )
                loss = F.mse_loss(pred.float(), target.float())
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                loss_curve.append(float(loss.detach().cpu()))

        windows.append(
            {
                "block_indices": [block_idx],
                "final_loss": loss_curve[-1] if loss_curve else 0.0,
                "loss_curve": loss_curve,
                "spike_count": len(detect_loss_spikes(loss_curve, k_sigma=k_sigma)),
                "wall_time_sec": time.perf_counter() - start,
            }
        )
        q_block.eval()
        del optimizer, q_block
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "trainer": "block_ap_real_tinyllama_c4",
        "num_windows": len(windows),
        "final_loss": windows[-1]["final_loss"] if windows else 0.0,
        "windows": windows,
    }


def move_to_device(value: Any, device: torch.device) -> Any:
    """Move tensor values to device."""
    if isinstance(value, torch.Tensor):
        return value.to(device)
    return value


def build_block_optimizer(
    block: nn.Module,
    lr_step: float,
    lr_weight: float,
    train_weights: bool,
) -> torch.optim.Optimizer:
    """Build AdamW parameter groups for quantizer scales and optional weights."""
    quant_params: list[nn.Parameter] = []
    for module in block.modules():
        if isinstance(module, QuantizedLinear):
            quant_params.extend(module.weight_quantizer.learnable_params)
            if module.activation_quantizer is not None:
                quant_params.extend(module.activation_quantizer.learnable_params)
    quant_ids = {id(param) for param in quant_params}
    weight_params = [
        param for param in block.parameters() if param.requires_grad and id(param) not in quant_ids
    ]
    param_groups: list[dict[str, Any]] = []
    if quant_params:
        param_groups.append({"params": quant_params, "lr": lr_step})
    if train_weights and weight_params:
        param_groups.append({"params": weight_params, "lr": lr_weight})
    if not param_groups:
        raise RuntimeError("No trainable parameters found for quantized block")
    return torch.optim.AdamW(param_groups)


def analyze_real_curves(
    metrics: dict[str, Any],
    activation_cache: list[dict[str, Any]],
    k_sigma: float,
    local_prominence_sigma: float,
    high_loss_quantile: float,
) -> dict[str, Any]:
    """Detect and summarize jump spikes, local peaks, and high-loss points."""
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
        deltas = np.diff(np.asarray(curve, dtype=float)) if len(curve) > 1 else np.asarray([])
        spikes = [build_real_step_record(step, curve, activation_cache) for step in spike_indices]
        local_peaks = [build_real_step_record(step, curve, activation_cache) for step in local_peak_indices]
        high_loss_points = [
            build_real_step_record(step, curve, activation_cache) for step in high_loss_indices
        ]
        block_summaries.append(
            {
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
                "initial_loss": float(curve[0]) if curve else 0.0,
                "final_loss": float(curve[-1]) if curve else 0.0,
                "median_loss": float(np.median(curve)) if curve else 0.0,
                "p95_loss": float(np.percentile(curve, 95)) if curve else 0.0,
                "max_loss": float(np.max(curve)) if curve else 0.0,
                "max_jump": float(np.max(deltas)) if deltas.size else 0.0,
                "spikes": spikes,
                "jump_spikes": spikes,
                "local_peaks": local_peaks,
                "high_loss_points": high_loss_points,
            }
        )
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


def build_real_step_record(
    step: int,
    curve: list[float],
    activation_cache: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build a marker record for one real-data curve step."""
    batch = activation_cache[step % len(activation_cache)]
    return {
        "step": int(step),
        "epoch": int(step // len(activation_cache)),
        "batch_idx": int(step % len(activation_cache)),
        "data_id": batch["data_id"],
        "url": batch["urls"][0],
        "n_tokens": batch["n_tokens"],
        "loss": float(curve[step]),
        "jump_from_previous": float(curve[step] - curve[step - 1]) if step > 0 else 0.0,
    }


def summarize_cache(activation_cache: list[dict[str, Any]], max_blocks: int) -> dict[str, Any]:
    """Return a compact activation-cache summary."""
    return {
        "num_batches": len(activation_cache),
        "max_blocks": max_blocks,
        "tokens_per_batch": [batch["n_tokens"] for batch in activation_cache],
        "data_ids": [batch["data_id"] for batch in activation_cache],
        "urls": [batch["urls"][0] for batch in activation_cache],
    }


def write_loss_curves_csv(
    metrics: dict[str, Any],
    activation_cache: list[dict[str, Any]],
    analysis: dict[str, Any],
    path: Path,
) -> None:
    """Write per-step real-data loss curves with spike labels."""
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
                "url",
                "n_tokens",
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
                batch = activation_cache[step % len(activation_cache)]
                writer.writerow(
                    {
                        "block_idx": block_idx,
                        "step": step,
                        "epoch": step // len(activation_cache),
                        "batch_idx": batch["batch_idx"],
                        "data_id": batch["data_id"],
                        "url": batch["urls"][0],
                        "n_tokens": batch["n_tokens"],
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
    fig, axes = plt.subplots(num_blocks, 1, figsize=(11, max(2, 1.4 * num_blocks)), sharex=True)
    if num_blocks == 1:
        axes = [axes]
    by_block = {block["block_idx"]: block for block in analysis["blocks"]}
    for axis, window in zip(axes, metrics["windows"], strict=False):
        block_idx = int(window["block_indices"][0])
        curve = [float(value) for value in window["loss_curve"]]
        axis.plot(curve, linewidth=1.0)
        high_steps = [point["step"] for point in by_block[block_idx]["high_loss_points"]]
        if high_steps:
            axis.scatter(high_steps, [curve[step] for step in high_steps], s=22, color="#7030A0", marker="s")
        peak_steps = [peak["step"] for peak in by_block[block_idx]["local_peaks"]]
        if peak_steps:
            axis.scatter(peak_steps, [curve[step] for step in peak_steps], s=26, color="#F4A000", marker="^")
        jump_steps = [spike["step"] for spike in by_block[block_idx]["jump_spikes"]]
        if jump_steps:
            axis.scatter(jump_steps, [curve[step] for step in jump_steps], s=22, color="#C00000", marker="o")
        axis.set_ylabel(f"b{block_idx:02d}")
    axes[0].scatter([], [], s=22, color="#C00000", marker="o", label="jump spike")
    axes[0].scatter([], [], s=26, color="#F4A000", marker="^", label="local peak")
    axes[0].scatter([], [], s=22, color="#7030A0", marker="s", label="high loss")
    axes[0].legend(loc="upper right", ncol=3, fontsize=8, frameon=False)
    axes[-1].set_xlabel("training step")
    fig.suptitle("TinyLlama/C4 Block-AP reconstruction loss spikes")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def print_summary(
    output_dir: Path,
    analysis: dict[str, Any],
    cache_wall_time_sec: float,
    train_wall_time_sec: float,
) -> None:
    """Print a compact terminal summary."""
    print(f"Output directory: {output_dir}")
    print(f"Cache wall time: {cache_wall_time_sec:.2f}s")
    print(f"Train wall time: {train_wall_time_sec:.2f}s")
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
            f"max_jump={block['max_jump']:.4g} p95={block['p95_loss']:.4g}"
        )


if __name__ == "__main__":
    main()
