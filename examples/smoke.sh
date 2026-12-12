#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "$PROJECT_ROOT/scripts/env.sh"
export LIFT_START_FRACTION=0 LIFT_PEAK_FRACTION=0.2
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
torchrun --standalone --nproc_per_node=1 "$PROJECT_ROOT/training/train.py" \
  --mock-data --tokenizer-type NullTokenizer --vocab-size 1024 \
  --num-layers 2 --hidden-size 128 --num-attention-heads 4 --ffn-hidden-size 512 \
  --swiglu --normalization RMSNorm --disable-bias-linear \
  --untie-embeddings-and-output-weights --position-embedding-type rope \
  --seq-length 128 --max-position-embeddings 128 \
  --micro-batch-size 1 --global-batch-size 1 --train-iters 5 \
  --lr 0.0065 --min-lr 0.00065 --lr-decay-style cosine --lr-warmup-iters 1 \
  --weight-decay 0.1 --optimizer muon --muon-momentum 0.95 --muon-nesterov \
  --muon-scale-mode shape_scaling --muon-coefficient-type simple \
  --muon-num-ns-steps 5 --muon-fp32-matmul-prec high \
  --transformer-impl local --bf16 --clip-grad 1 --seed 42 \
  --no-masked-softmax-fusion --no-bias-gelu-fusion --no-bias-swiglu-fusion \
  --no-bias-dropout-fusion --no-gradient-accumulation-fusion \
  --no-rope-fusion --no-persist-layer-norm \
  --log-interval 1 --eval-iters 0 --eval-interval 100 --num-workers 0
