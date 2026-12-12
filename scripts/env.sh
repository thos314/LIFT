#!/usr/bin/env bash
# Source this file inside the desired Python environment.
export RELEASE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
export MEGATRON_ROOT="$RELEASE_ROOT/vendor/Megatron-LM"
export EMERGING_OPTIMIZERS_ROOT="$RELEASE_ROOT/vendor/Emerging-Optimizers"
export DEPLOY_ROOT="$RELEASE_ROOT/training"
export BUNDLE_ROOT="$RELEASE_ROOT/training/moe1b"
export PYTHONPATH="$RELEASE_ROOT/training:$RELEASE_ROOT:$MEGATRON_ROOT:$EMERGING_OPTIMIZERS_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$RELEASE_ROOT/outputs}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MAX_JOBS="${MAX_JOBS:-2}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHON_BIN="${PYTHON_BIN:-python}"

torchrun() {
  if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' "$PYTHON_BIN" -m torch.distributed.run "$@"
    printf '\n'
  else
    "$PYTHON_BIN" -m torch.distributed.run "$@"
  fi
}
