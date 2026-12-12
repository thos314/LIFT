#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
PYTHON_BIN="${PYTHON_BIN:-python}"
"$PYTHON_BIN" -m pip install 'setuptools==83.0.0' wheel
"$PYTHON_BIN" -m pip install 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cu128
"$PYTHON_BIN" -m pip install -r "$ROOT/requirements.txt"
"$PYTHON_BIN" -m pip install --no-build-isolation --no-deps -e "$ROOT/vendor/Megatron-LM"
"$PYTHON_BIN" -m pip install --no-build-isolation --no-deps -e "$ROOT/vendor/Emerging-Optimizers"
"$PYTHON_BIN" -m pip install --no-build-isolation --no-deps -e "$ROOT"
"$PYTHON_BIN" -m pip check
