#!/usr/bin/env bash
set -euo pipefail
RELEASE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
CASE="${1:?Usage: bash scripts/run_moe1b.sh baseline|pullback}"
case "$CASE" in
  baseline) export ENABLE_PULLBACK=0 ;;
  pullback) export ENABLE_PULLBACK=1 ;;
  *) printf "Expected baseline or pullback\n" >&2; exit 2 ;;
esac
export TRAIN_ITERS="${TRAIN_ITERS:-73000}" MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-4}"
export SAVE_INTERVAL="${SAVE_INTERVAL:-1000}" SAVE_RETAIN_INTERVAL="${SAVE_RETAIN_INTERVAL:-10000}"
source "$RELEASE_ROOT/scripts/env.sh"
CASE="${1:?baseline or pullback}"
case "$CASE" in
  baseline) export ENABLE_PULLBACK=0 ;;
  pullback) export ENABLE_PULLBACK=1 ;;
  *) printf 'Expected baseline or pullback\n' >&2; exit 2 ;;
esac
PYTHON_BIN="$(command -v "${PYTHON_BIN:-python}")"
export PATH="$(dirname -- "$PYTHON_BIN"):$PATH"
export TRAIN_ITERS="${TRAIN_ITERS:-60000}"
export WARMUP_ITERS="${WARMUP_ITERS:-$((TRAIN_ITERS / 10))}"
export SEQ_LENGTH="${SEQ_LENGTH:-1024}" GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-128}"
export MATRIX_LR="${MATRIX_LR:-0.003}" ADAM_LR="${ADAM_LR:-0.0005}"
export EP_SIZE="${EP_SIZE:-4}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
export RUN_ROOT="${RUN_ROOT:-$OUTPUT_ROOT/moe1b_${CASE}}"
mkdir -p "$RUN_ROOT"
exec > >(tee -a "$RUN_ROOT/train.log") 2>&1
SHAPE=(--num-layers 24 --hidden-size 1536 --ffn-hidden-size 3840 --num-attention-heads 12 --num-query-groups 4 --kv-channels 128)
if [[ "${SMOKE:-0}" == 1 ]]; then
  SHAPE=(--num-layers 2 --hidden-size 64 --ffn-hidden-size 128 --num-attention-heads 4 --num-query-groups 2 --kv-channels 16)
fi
OPTIONAL=()
SAVE_ARGS=()
if [[ -f "$RUN_ROOT/checkpoints/latest_checkpointed_iteration.txt" ]]; then
  OPTIONAL+=(--load "$RUN_ROOT/checkpoints")
fi
if [[ -n "${EXIT_INTERVAL:-}" ]]; then OPTIONAL+=(--exit-interval "$EXIT_INTERVAL"); fi
if [[ -n "${EXIT_MINUTES:-}" ]]; then OPTIONAL+=(--exit-duration-in-mins "$EXIT_MINUTES"); fi
if [[ -n "${WANDB_PROJECT:-}" ]]; then
  export WANDB_MODE="${WANDB_MODE:-offline}"
  OPTIONAL+=(--wandb-project "$WANDB_PROJECT" --wandb-exp-name "moe1b_${CASE}_${TRAIN_ITERS}_s42" --wandb-save-dir "$RUN_ROOT/wandb")
fi
if [[ "${RECOMPUTE:-0}" == 1 ]]; then
  OPTIONAL+=(--recompute-granularity full --recompute-method uniform --recompute-num-layers 1)
fi
if [[ "${NO_SAVE:-0}" != 1 ]]; then
  SAVE_ARGS+=(--save "$RUN_ROOT/checkpoints" \
    --save-interval "${SAVE_INTERVAL:-5000}" \
    --save-retain-interval "${SAVE_RETAIN_INTERVAL:-10000}" \
    --ckpt-format torch_dist)
fi
cd "$RELEASE_ROOT/training/moe1b"
torchrun --standalone --nproc_per_node="$NPROC_PER_NODE" \
  "$RELEASE_ROOT/training/moe1b/code/train.py" "${SHAPE[@]}" \
  --group-query-attention --normalization RMSNorm --norm-epsilon 1e-6 \
  --swiglu --disable-bias-linear --untie-embeddings-and-output-weights \
  --position-embedding-type rope --rotary-base 10000 \
  --num-experts 8 --moe-layer-freq 1 --moe-router-topk 2 \
  --moe-router-score-function softmax --moe-router-dtype fp32 \
  --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 0.01 \
  --moe-token-dispatcher-type alltoall \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 \
  --expert-model-parallel-size "$EP_SIZE" --expert-tensor-parallel-size 1 \
  --seq-length "$SEQ_LENGTH" --max-position-embeddings 2048 --init-method-std 0.02 \
  --hidden-dropout 0 --attention-dropout 0 \
  --tokenizer-type HuggingFaceTokenizer --tokenizer-model "$T5_TOKENIZER" \
  --dataloader-type external --num-workers 0 \
  --micro-batch-size "${MICRO_BATCH_SIZE:-1}" --global-batch-size "$GLOBAL_BATCH_SIZE" \
  --train-iters "$TRAIN_ITERS" --lr "$MATRIX_LR" --min-lr 0 \
  --lr-decay-style cosine --lr-warmup-iters "$WARMUP_ITERS" \
  --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.95 --adam-eps 1e-8 \
  --optimizer muon --muon-momentum 0.95 --muon-nesterov \
  --muon-scale-mode shape_scaling --muon-coefficient-type simple \
  --muon-num-ns-steps 5 --muon-fp32-matmul-prec high \
  --transformer-impl local --no-persist-layer-norm --no-masked-softmax-fusion \
  --no-bias-gelu-fusion --no-bias-swiglu-fusion --no-bias-dropout-fusion \
  --no-rope-fusion --no-gradient-accumulation-fusion \
  --bf16 --clip-grad 1 --seed 42 --log-interval "${LOG_INTERVAL:-10}" \
  --eval-interval "${EVAL_INTERVAL:-1000}" --eval-iters "${EVAL_ITERS:-4}" \
  --eval-micro-batch-size 1 --eval-global-batch-size "${EVAL_GLOBAL_BATCH_SIZE:-256}" \
  --tensorboard-dir "$RUN_ROOT/tensorboard" "${SAVE_ARGS[@]}" "${OPTIONAL[@]}"
