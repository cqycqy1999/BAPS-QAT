#!/usr/bin/env python3
"""Plot reconstruction-loss curves from a spike pilot output directory."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baps_qat.evaluation.loss_spike import classify_loss_points


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", help="Directory containing loss_curves.csv.")
    parser.add_argument("--csv-name", default="loss_curves.csv")
    parser.add_argument("--output", default=None, help="Output PNG path. Defaults to <run_dir>/loss_curves.png.")
    parser.add_argument("--dpi", type=int, default=170)
    parser.add_argument("--max-blocks", type=int, default=0, help="0 means plot all blocks.")
    parser.add_argument("--log-y", action="store_true", help="Use log scale for loss axis.")
    parser.add_argument("--jump-k-sigma", type=float, default=None)
    parser.add_argument("--local-prominence-sigma", type=float, default=0.5)
    parser.add_argument("--high-loss-quantile", type=float, default=0.90)
    parser.add_argument(
        "--recompute-jump-spikes",
        action="store_true",
        help="Recompute red jump spikes instead of using CSV labels.",
    )
    parser.add_argument("--title", default="Block reconstruction loss spikes")
    return parser.parse_args()


def main() -> None:
    """Load CSV curves and save a PNG plot."""
    args = parse_args()
    run_dir = Path(args.run_dir)
    csv_path = run_dir / args.csv_name
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing loss curve CSV: {csv_path}")
    output_path = Path(args.output) if args.output else run_dir / "loss_curves.png"

    curves = load_curves(csv_path)
    if args.max_blocks > 0:
        curves = dict(sorted(curves.items())[: args.max_blocks])
    if not curves:
        raise RuntimeError(f"No curves found in {csv_path}")
    annotate_curves(
        curves,
        jump_k_sigma=args.jump_k_sigma,
        local_prominence_sigma=args.local_prominence_sigma,
        high_loss_quantile=args.high_loss_quantile,
        recompute_jump_spikes=args.recompute_jump_spikes,
    )

    plot_curves(
        curves=curves,
        output_path=output_path,
        title=args.title,
        dpi=args.dpi,
        log_y=args.log_y,
    )
    print(f"Wrote {output_path}")


def load_curves(csv_path: Path) -> dict[int, list[dict[str, Any]]]:
    """Load loss curves grouped by block index."""
    curves: dict[int, list[dict[str, Any]]] = defaultdict(list)
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"block_idx", "step", "loss"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{csv_path} is missing columns: {sorted(missing)}")
        for row in reader:
            block_idx = int(row["block_idx"])
            curves[block_idx].append(
                {
                    "step": int(row["step"]),
                    "loss": float(row["loss"]),
                    "is_jump_spike": parse_optional_bool(row, "is_jump_spike", "is_spike"),
                    "is_local_peak": parse_optional_bool(row, "is_local_peak"),
                    "is_high_loss": parse_optional_bool(row, "is_high_loss"),
                    "data_id": row.get("data_id", ""),
                    "url": row.get("url", ""),
                    "batch_idx": int(row["batch_idx"]) if row.get("batch_idx") else None,
                }
            )
    return dict(sorted(curves.items()))


def parse_bool(value: str) -> bool:
    """Parse CSV boolean strings."""
    return value.strip().lower() in {"1", "true", "yes", "y"}


def parse_optional_bool(row: dict[str, str], *keys: str) -> bool | None:
    """Parse the first present boolean column from a CSV row."""
    for key in keys:
        value = row.get(key)
        if value not in (None, ""):
            return parse_bool(value)
    return None


def annotate_curves(
    curves: dict[int, list[dict[str, Any]]],
    jump_k_sigma: float | None,
    local_prominence_sigma: float,
    high_loss_quantile: float,
    recompute_jump_spikes: bool,
) -> None:
    """Fill missing marker labels or recompute labels from each curve."""
    for rows in curves.values():
        losses = [row["loss"] for row in rows]
        effective_jump_k_sigma = 1.0 if jump_k_sigma is None else jump_k_sigma
        labels = classify_loss_points(
            losses,
            jump_k_sigma=effective_jump_k_sigma,
            local_prominence_sigma=local_prominence_sigma,
            high_loss_quantile=high_loss_quantile,
        )
        jump_spikes = set(labels["jump_spikes"])
        local_peaks = set(labels["local_peaks"])
        high_loss_points = set(labels["high_loss_points"])
        has_csv_jump_labels = any(row["is_jump_spike"] is not None for row in rows)
        for idx, row in enumerate(rows):
            if recompute_jump_spikes or not has_csv_jump_labels:
                row["is_jump_spike"] = idx in jump_spikes
            else:
                row["is_jump_spike"] = bool(row["is_jump_spike"])
            row["is_local_peak"] = (
                bool(row["is_local_peak"])
                if row["is_local_peak"] is not None
                else idx in local_peaks
            )
            row["is_high_loss"] = (
                bool(row["is_high_loss"])
                if row["is_high_loss"] is not None
                else idx in high_loss_points
            )


def plot_curves(
    curves: dict[int, list[dict[str, Any]]],
    output_path: Path,
    title: str,
    dpi: int,
    log_y: bool,
) -> None:
    """Plot one subplot per block and mark three spike-like point classes."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("plot_spike_curves.py requires matplotlib") from exc

    num_blocks = len(curves)
    fig_height = max(3.0, min(42.0, 1.35 * num_blocks))
    fig, axes = plt.subplots(num_blocks, 1, figsize=(12, fig_height), sharex=True)
    if num_blocks == 1:
        axes = [axes]

    for axis, (block_idx, rows) in zip(axes, curves.items(), strict=False):
        steps = [row["step"] for row in rows]
        losses = [row["loss"] for row in rows]
        high_steps = [row["step"] for row in rows if row["is_high_loss"]]
        high_losses = [row["loss"] for row in rows if row["is_high_loss"]]
        peak_steps = [row["step"] for row in rows if row["is_local_peak"]]
        peak_losses = [row["loss"] for row in rows if row["is_local_peak"]]
        jump_steps = [row["step"] for row in rows if row["is_jump_spike"]]
        jump_losses = [row["loss"] for row in rows if row["is_jump_spike"]]

        axis.plot(steps, losses, linewidth=1.1, color="#2F5597")
        if high_steps:
            axis.scatter(
                high_steps,
                high_losses,
                s=26,
                color="#7030A0",
                marker="s",
                alpha=0.75,
                zorder=3,
            )
        if peak_steps:
            axis.scatter(
                peak_steps,
                peak_losses,
                s=30,
                color="#F4A000",
                marker="^",
                alpha=0.85,
                zorder=4,
            )
        if jump_steps:
            axis.scatter(
                jump_steps,
                jump_losses,
                s=24,
                color="#C00000",
                marker="o",
                edgecolors="white",
                linewidths=0.35,
                zorder=5,
            )
        if log_y:
            axis.set_yscale("log")
        axis.set_ylabel(f"b{block_idx:02d}", rotation=0, labelpad=18, va="center")
        axis.grid(True, axis="y", alpha=0.25, linewidth=0.6)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    axes[0].scatter([], [], s=24, color="#C00000", marker="o", label="jump spike")
    axes[0].scatter([], [], s=30, color="#F4A000", marker="^", label="local peak")
    axes[0].scatter([], [], s=26, color="#7030A0", marker="s", label="high loss")
    axes[0].legend(loc="upper right", ncol=3, fontsize=8, frameon=False)
    axes[-1].set_xlabel("training step")
    fig.suptitle(title, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise
