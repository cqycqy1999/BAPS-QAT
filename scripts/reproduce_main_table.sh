#!/usr/bin/env bash
set -euo pipefail
PYTHON_BIN="${PYTHON:-python3}"

"${PYTHON_BIN}" -m baps_qat.cli.run_collect_losses exp=full_method
"${PYTHON_BIN}" -m baps_qat.cli.run_train_scorer exp=full_method
"${PYTHON_BIN}" -m baps_qat.cli.run_filter_corpus exp=full_method
"${PYTHON_BIN}" -m baps_qat.cli.run_qat exp=full_method
"${PYTHON_BIN}" -m baps_qat.cli.run_eval exp=full_method
