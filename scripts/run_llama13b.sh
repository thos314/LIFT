#!/usr/bin/env bash
set -euo pipefail
RELEASE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
CASE="${1:?Usage: bash scripts/run_llama13b.sh baseline|pullback}"
case "$CASE" in
  baseline) export ENABLE_PULLBACK=0 ;;
  pullback) export ENABLE_PULLBACK=1 ;;
  *) printf "Expected baseline or pullback\n" >&2; exit 2 ;;
esac
export TRAIN_ITERS="${TRAIN_ITERS:-60000}" WARMUP_ITERS="${WARMUP_ITERS:-6000}"
export SEQ_LENGTH="${SEQ_LENGTH:-1024}" GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-128}"
source "$RELEASE_ROOT/scripts/env.sh"
export DEPLOY_ROOT="$RELEASE_ROOT/training"
export PYTHONPATH="$DEPLOY_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export ENABLE_PULLBACK="${ENABLE_PULLBACK:-0}"
: "${LOCAL_C4_ROOT:?Set the C4 shard directory}"
: "${T5_TOKENIZER:?Set the local T5 tokenizer directory}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
export RUN_ROOT="${RUN_ROOT:-$OUTPUT_ROOT/llama13b_${CASE}}"
mkdir -p "$RUN_ROOT"
exec > >(tee -a "$RUN_ROOT/train.log") 2>&1
cd "$DEPLOY_ROOT"
torchrun --standalone --nproc_per_node=4 \
  "$DEPLOY_ROOT/llama13b_baseline_1027/train.py" \
  --num-layers 24 --hidden-size 2048 --num-attention-heads 32 --ffn-hidden-size 5461 \
  --normalization RMSNorm --norm-epsilon 1e-6 --swiglu --disable-bias-linear \
  --untie-embeddings-and-output-weights --position-embedding-type rope --rotary-base 10000 \
  --seq-length "${SEQ_LENGTH:-256}" --max-position-embeddings 2048 --init-method-std 0.02 \
  --hidden-dropout 0 --attention-dropout 0 \
  --tokenizer-type HuggingFaceTokenizer --tokenizer-model "$T5_TOKENIZER" \
  --dataloader-type external --num-workers 0 \
  --micro-batch-size "${MICRO_BATCH_SIZE:-4}" --global-batch-size "${GLOBAL_BATCH_SIZE:-512}" \
  --train-iters "${TRAIN_ITERS:-100000}" --lr "${MUON_LR:-0.005}" --min-lr 0 \
  --lr-decay-style cosine --lr-warmup-iters "${WARMUP_ITERS:-10000}" \
  --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.95 --adam-eps 1e-8 \
  --optimizer muon --muon-momentum 0.95 --muon-nesterov \
  --muon-scale-mode shape_scaling --muon-coefficient-type simple \
  --muon-num-ns-steps 5 --muon-fp32-matmul-prec high \
  --transformer-impl local --no-persist-layer-norm --no-masked-softmax-fusion \
  --no-bias-gelu-fusion --no-bias-swiglu-fusion --no-bias-dropout-fusion \
  --no-rope-fusion --no-gradient-accumulation-fusion \
  --bf16 --clip-grad 1 --seed 42 --log-interval 10 \
  --eval-interval 1000 --eval-iters 4 \
  --eval-micro-batch-size 1 --eval-global-batch-size 256 \
  --save "$RUN_ROOT/checkpoints" --save-interval 20000 --ckpt-format torch \
  --tensorboard-dir "$RUN_ROOT/tensorboard"
