#!/usr/bin/env bash
# Source this file inside the desired Python environment.
export PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
export MEGATRON_ROOT="$PROJECT_ROOT/vendor/Megatron-LM"
export EMERGING_OPTIMIZERS_ROOT="$PROJECT_ROOT/vendor/Emerging-Optimizers"
export PYTHONPATH="$PROJECT_ROOT:$MEGATRON_ROOT:$EMERGING_OPTIMIZERS_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/outputs}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MAX_JOBS="${MAX_JOBS:-2}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHON_BIN="$(command -v "${PYTHON_BIN:-python}")"
export PATH="$(dirname -- "$PYTHON_BIN"):$PATH"

torchrun() {
  if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' "$PYTHON_BIN" -m torch.distributed.run "$@"
    printf '\n'
  else
    "$PYTHON_BIN" -m torch.distributed.run "$@"
  fi
}
