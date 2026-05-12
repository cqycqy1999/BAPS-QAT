#!/usr/bin/env bash
set -euo pipefail
PYTHON_BIN="${PYTHON:-python3}"

"${PYTHON_BIN}" -m baps_qat.cli.run_collect_losses exp=full_method
"${PYTHON_BIN}" - <<'PY'
from baps_qat.evaluation.analysis import loss_distribution_across_bits
from baps_qat.selection.loss_collector import load_loss_records

records = load_loss_records("outputs/losses.jsonl")
loss_distribution_across_bits(records, "outputs/figures/loss_distribution.json")
PY
