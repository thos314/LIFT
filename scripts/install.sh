#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
PYTHON_BIN="${PYTHON_BIN:-python}"
"$PYTHON_BIN" -c 'import torch; import megatron.core; import emerging_optimizers' || {
  printf 'Install PyTorch, Megatron-LM and Emerging-Optimizers in this environment first.\n' >&2
  exit 1
}
"$PYTHON_BIN" -m pip install -r "$ROOT/requirements.txt"
"$PYTHON_BIN" -m pip install --no-deps -e "$ROOT"
"$PYTHON_BIN" -m pip check
