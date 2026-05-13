#!/usr/bin/env python3
"""Plot reconstruction-loss curves from a spike pilot output directory."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", help="Directory containing loss_curves.csv.")
    parser.add_argument("--csv-name", default="loss_curves.csv")
    parser.add_argument("--output", default=None, help="Output PNG path. Defaults to <run_dir>/loss_curves.png.")
    parser.add_argument("--dpi", type=int, default=170)
    parser.add_argument("--max-blocks", type=int, default=0, help="0 means plot all blocks.")
    parser.add_argument("--log-y", action="store_true", help="Use log scale for loss axis.")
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
        required = {"block_idx", "step", "loss", "is_spike"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{csv_path} is missing columns: {sorted(missing)}")
        for row in reader:
            block_idx = int(row["block_idx"])
            curves[block_idx].append(
                {
                    "step": int(row["step"]),
                    "loss": float(row["loss"]),
                    "is_spike": parse_bool(row["is_spike"]),
                    "data_id": row.get("data_id", ""),
                    "url": row.get("url", ""),
                    "batch_idx": int(row["batch_idx"]) if row.get("batch_idx") else None,
                }
            )
    return dict(sorted(curves.items()))


def parse_bool(value: str) -> bool:
    """Parse CSV boolean strings."""
    return value.strip().lower() in {"1", "true", "yes", "y"}


def plot_curves(
    curves: dict[int, list[dict[str, Any]]],
    output_path: Path,
    title: str,
    dpi: int,
    log_y: bool,
) -> None:
    """Plot one subplot per block and mark spike steps."""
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
        spike_steps = [row["step"] for row in rows if row["is_spike"]]
        spike_losses = [row["loss"] for row in rows if row["is_spike"]]

        axis.plot(steps, losses, linewidth=1.1, color="#2F5597")
        if spike_steps:
            axis.scatter(spike_steps, spike_losses, s=18, color="#C00000", zorder=3)
        if log_y:
            axis.set_yscale("log")
        axis.set_ylabel(f"b{block_idx:02d}", rotation=0, labelpad=18, va="center")
        axis.grid(True, axis="y", alpha=0.25, linewidth=0.6)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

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

