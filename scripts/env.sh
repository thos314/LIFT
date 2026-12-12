#!/usr/bin/env bash
# Source this file inside the desired Python environment.
export PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
: "${MEGATRON_ROOT:?Set MEGATRON_ROOT to your Megatron-LM source checkout}"
export MEGATRON_ROOT
export PYTHONPATH="$PROJECT_ROOT:$MEGATRON_ROOT${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n "${EMERGING_OPTIMIZERS_ROOT:-}" ]]; then
  export PYTHONPATH="$EMERGING_OPTIMIZERS_ROOT:$PYTHONPATH"
fi
if [[ "${DRY_RUN:-0}" != 1 && ! -f "$MEGATRON_ROOT/pretrain_gpt.py" ]]; then
  printf 'MEGATRON_ROOT must contain pretrain_gpt.py: %s\n' "$MEGATRON_ROOT" >&2
  return 1
fi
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
