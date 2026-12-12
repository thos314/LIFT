#!/usr/bin/env bash
set -euo pipefail
RELEASE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
CASE="${1:?Usage: bash scripts/run_llama350.sh baseline|pullback}"
case "$CASE" in
  baseline) export ENABLE_PULLBACK=0 ;;
  pullback) export ENABLE_PULLBACK=1 ;;
  *) printf "Expected baseline or pullback\n" >&2; exit 2 ;;
esac
: "${MATRIX_LR:?Set the matrix learning rate explicitly}"
: "${ADAM_LR:?Set AdamW learning rate to 0.3 times MATRIX_LR}"
source "$RELEASE_ROOT/scripts/env.sh"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
: "${LOCAL_C4_ROOT:?Set the C4 shard directory}"
: "${T5_TOKENIZER:?Set the local T5 tokenizer directory}"
export RUN_ROOT="${RUN_ROOT:-$OUTPUT_ROOT/llama350_${CASE}}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export ADAM_LR="${ADAM_LR:-0.0032}"
MUON_ARGS=(--muon-momentum 0.95 --muon-nesterov
  --muon-scale-mode shape_scaling --muon-coefficient-type simple
  --muon-num-ns-steps 5 --muon-fp32-matmul-prec high)

mkdir -p "$RUN_ROOT"
cd "$RELEASE_ROOT/training"
SAVE_ARGS=(--save "$RUN_ROOT/checkpoints" --save-interval 60000 --ckpt-format torch)
if [[ "${SMOKE:-0}" == 1 ]]; then
  SAVE_ARGS=()
fi
torchrun --standalone --nproc_per_node=4 "$RELEASE_ROOT/training/llama350/train_llama130_baseline.py" \
  --num-layers 24 --hidden-size 1024 --num-attention-heads 16 --ffn-hidden-size 2736 \
  --normalization RMSNorm --norm-epsilon 1e-6 --swiglu --disable-bias-linear \
  --untie-embeddings-and-output-weights --position-embedding-type rope --rotary-base 10000 \
  --seq-length 256 --max-position-embeddings 2048 --init-method-std 0.02 \
  --hidden-dropout 0 --attention-dropout 0 \
  --tokenizer-type HuggingFaceTokenizer --tokenizer-model "$T5_TOKENIZER" \
  --dataloader-type external --num-workers 0 \
  --micro-batch-size "${MICRO_BATCH_SIZE:-64}" --global-batch-size 256 \
  --train-iters "${TRAIN_ITERS:-60000}" --lr "${MATRIX_LR:?Set search learning rate}" --min-lr 0 \
  --lr-decay-style cosine --lr-warmup-iters "${WARMUP_ITERS:-6000}" \
  --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.95 --adam-eps 1e-8 \
  --optimizer muon "${MUON_ARGS[@]}" \
  --transformer-impl local --no-persist-layer-norm --no-masked-softmax-fusion \
  --no-bias-gelu-fusion --no-bias-swiglu-fusion --no-bias-dropout-fusion \
  --no-rope-fusion --no-gradient-accumulation-fusion \
  --bf16 --clip-grad 1.0 --seed 42 --log-interval 10 \
  --eval-interval 1000 --eval-iters "${EVAL_ITERS:-4}" \
  --eval-micro-batch-size 8 --eval-global-batch-size 256 \
  --tensorboard-dir "$RUN_ROOT/tensorboard" "${SAVE_ARGS[@]}"
