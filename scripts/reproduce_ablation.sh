#!/usr/bin/env bash
set -euo pipefail
PYTHON_BIN="${PYTHON:-python3}"

"${PYTHON_BIN}" -m baps_qat.cli.run_qat exp=ablation_data_only
"${PYTHON_BIN}" -m baps_qat.cli.run_qat exp=ablation_multiblock_only
