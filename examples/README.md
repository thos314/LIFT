# Training Examples

Run scripts from the repository root. They enable LIFT by default; pass
`baseline` for the same training configuration without the intervention.

Install Megatron-LM and Emerging-Optimizers in your Python environment, then
set `MEGATRON_ROOT` to the Megatron source checkout containing `pretrain_gpt.py`.
Run `bash scripts/install.sh` for LIFT and the example dependencies.

| Script | GPUs | Model | Data / tokenizer |
|---|---:|---|---|
| `smoke.sh` | 1 | Tiny decoder, five steps | Synthetic / no download |
| `llama_130m.sh` | 2 | LLaMA-style 130M | Local C4 / T5 |
| `llama_350m.sh` | 4 | LLaMA-style 350M | Local C4 / T5 |
| `llama_1_3b.sh` | 4 | LLaMA-style 1.3B | Local C4 / T5 |
| `qwen3_0_6b.sh` | 4 | Qwen3-0.6B | Packed local C4 / Qwen3 |
| `moe.sh` | 4 | MoE, 3.65B total / 1.10B active | Local C4 / T5 |

Set `LOCAL_C4_ROOT`, `T5_TOKENIZER` (or `TOKENIZER_MODEL` for Qwen3), and
`OUTPUT_ROOT` before launching. A tokenizer directory must contain the full
Hugging Face tokenizer files. Data files must use the C4 shard naming convention.

```bash
CUDA_VISIBLE_DEVICES=0,1 bash examples/llama_130m.sh
CUDA_VISIBLE_DEVICES=0,1 bash examples/llama_130m.sh baseline
MATRIX_LR=0.016 ADAM_LR=0.0048 bash examples/llama_350m.sh
```

Change `MICRO_BATCH_SIZE` to fit GPU memory and keep global batch divisible by
micro batch times data-parallel size. The MoE example uses EP=4 and selects
the first 374 C4 train shards; use all eight validation shards. Dense LLaMA
uses all local shards and document padding; Qwen3 uses continuous EOS packing.

The dense LLaMA data iterator does not support resuming at a saved data
position. Qwen3 and MoE use deterministic replay and require the same data,
tokenizer, seed and data-parallel size. Always use separate `RUN_ROOT`
directories for independent runs.

Inspect a launch command without allocating a GPU:

```bash
DRY_RUN=1 bash examples/smoke.sh
```
