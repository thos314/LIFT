#!/usr/bin/env bash
set -euo pipefail
RELEASE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
CASE="${1:?Usage: bash scripts/run_qwen3.sh baseline|pullback}"
case "$CASE" in
  baseline) export ENABLE_PULLBACK=0 ;;
  pullback) export ENABLE_PULLBACK=1 ;;
  *) printf "Expected baseline or pullback\n" >&2; exit 2 ;;
esac
export MATRIX_LR="${MATRIX_LR:-0.004}" ADAM_LR="${ADAM_LR:-0.0008}"
export SEQ_LENGTH="${SEQ_LENGTH:-256}" TRAIN_ITERS="${TRAIN_ITERS:-100000}" WARMUP_ITERS="${WARMUP_ITERS:-10000}"
export MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-16}" FLASH_ATTENTION=1 FIXED_VALIDATION=1 SAVE_INTERVAL=20000
source "$RELEASE_ROOT/scripts/env.sh"
ROOT="$RELEASE_ROOT/training/qwen3_06b_baseline_6b_1013"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
: "${LOCAL_C4_ROOT:?Set the C4 shard directory}"
: "${TOKENIZER_MODEL:?Set the local Qwen3 tokenizer directory}"
export RUN_ROOT="${RUN_ROOT:-$OUTPUT_ROOT/qwen3_${CASE}}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export MATRIX_LR="${MATRIX_LR:-0.0065}" ADAM_LR="${ADAM_LR:-0.0013}"
export ENABLE_PULLBACK="${ENABLE_PULLBACK:-0}"
mkdir -p "$RUN_ROOT"
cd "$ROOT"
SAVE_ARGS=(--save "$RUN_ROOT/checkpoints" --save-interval "${SAVE_INTERVAL:-4000}" --ckpt-format torch)
SPEC_ARGS=()
if [[ "${FLASH_ATTENTION:-0}" == 1 ]]; then
  SPEC_ARGS=(--spec qwen3_flash_attention qwen3_flash_spec)
fi
if [[ "${SMOKE:-0}" == 1 ]]; then
  SAVE_ARGS=()
fi
torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-4}" "$ROOT/train_llama130_baseline.py" \
  --num-layers 28 --hidden-size 1024 --ffn-hidden-size 3072 \
  --num-attention-heads 16 --group-query-attention --num-query-groups 8 \
  --kv-channels 128 --qk-layernorm --normalization RMSNorm --norm-epsilon 1e-6 \
  --swiglu --disable-bias-linear --position-embedding-type rope --rotary-base 1000000 \
  --seq-length "${SEQ_LENGTH:-1024}" --max-position-embeddings 32768 --init-method-std 0.02 \
  --hidden-dropout 0 --attention-dropout 0 --make-vocab-size-divisible-by 1187 \
  --tokenizer-type HuggingFaceTokenizer --tokenizer-model "$TOKENIZER_MODEL" \
  --dataloader-type external --num-workers 0 \
  --micro-batch-size "${MICRO_BATCH_SIZE:-16}" --global-batch-size "${GLOBAL_BATCH_SIZE:-256}" \
  --train-iters "${TRAIN_ITERS:-22889}" --lr "$MATRIX_LR" --min-lr 0 \
  --lr-decay-style cosine --lr-warmup-iters "${WARMUP_ITERS:-2289}" \
  --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.95 --adam-eps 1e-8 \
  --optimizer muon --muon-momentum 0.95 --muon-nesterov \
  --muon-scale-mode shape_scaling --muon-coefficient-type simple \
  --muon-num-ns-steps 5 --muon-fp32-matmul-prec high \
  --transformer-impl local --no-persist-layer-norm --no-masked-softmax-fusion \
  --no-bias-gelu-fusion --no-bias-swiglu-fusion --no-bias-dropout-fusion \
  --no-rope-fusion --no-gradient-accumulation-fusion \
  --bf16 --clip-grad 1 --seed 42 --log-interval "${LOG_INTERVAL:-10}" \
  --eval-interval "${EVAL_INTERVAL:-1000}" --eval-iters "${EVAL_ITERS:-4}" \
  --eval-micro-batch-size 2 --eval-global-batch-size 256 \
  --tensorboard-dir "$RUN_ROOT/tensorboard" "${SAVE_ARGS[@]}" "${SPEC_ARGS[@]}"
