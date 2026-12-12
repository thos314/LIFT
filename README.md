# LIFT

## Shaping Gradient Feedback through Parameter Interventions for Language Model Pretraining

**Hanzhen Zhao, Anji Liu, Pan Zhou, Shuicheng Yan**

LIFT is an adaptive parameter intervention for language model pretraining. It
couples spectral redistribution with bounded radial compensation after a base
optimizer step, aiming to improve how the current parameters form and transmit
corrective feedback from subsequent batches.

The implementation was developed under the name **Pullback**. Existing Python
module names, configuration keys, checkpoint fields and launch arguments keep
that historical name for compatibility and reproducibility; they implement the
LIFT intervention described here. Renaming the repository does not change any
training or optimizer arithmetic.

This repository is a **source-preserving release candidate** of our Megatron
implementation of LIFT (historically, the A+B2+C+D+E Pullback variant). It contains the actual
training entry points and method modules used in the experiments, plus portable
launch scripts. The original experiment workspace is not modified.

Pullback is applied after the base optimizer update to gently reshape weight
spectra, together with adaptive norm compensation. It does not force weights
to be orthogonal and does not require an SVD. Spectrum shaping and compensation
form one auxiliary update; neither is claimed to be sufficient on its own.

## Repository Layout

```text
pullback/                 Standalone dense Megatron optimizer hooks
training/
  train_llama130_baseline.py
  train_with_pullback.py  Opt-in wrapper for upstream pretrain_gpt.py
  local_c4_nopacking.py
  llama350/              Preserved parameterized dense entry point
  llama13b_baseline_1027/ Preserved LLaMA-1.3B entry point and method copy
  qwen3_06b_baseline_6b_1013/
                         Packed C4, Qwen3 entry point, native SDPA FlashAttention
  moe1b/code/             Actual EP-aware 3.65B-total / 1.10B-active MoE sources
  small_mixtral_1028/     Earlier 0.795B-total sequential-expert implementation
scripts/                 Portable environment, installation and paired launchers
environment/             Dependency pins and original runtime freeze
docs/                    Exact method, data policy and reproduction boundaries
tests/                   CPU regression tests and previous-math reference
tools/                   Integrity checks and release validation
provenance/              Source hashes, upstream revisions and launcher diffs
vendor/Megatron-LM/      Pinned training-framework source snapshot
vendor/Emerging-Optimizers/
                         Pinned base Muon implementation
```

Project-local search queues, GPU reservation programs, alternative optimizer
experiments, datasets, model weights, logs and credentials are not included.
Upstream framework modules remain intact, including their other supported
optimizers: deleting those would change the framework rather than extract our
method. Source filenames retain historical experiment identifiers deliberately.

## Method in Brief

Let `W` be a logical matrix **after** the base optimizer step and its decoupled
weight decay, and `D` its observed base-update displacement with weight decay
removed. All following operations are performed on FP32 master weights.

1. Frobenius-normalize `W`: `X = W / ||W||_F`.
2. Apply the scheduled, depth-scaled polynomial:
   `Y = (1 + a_t d_l) X - b_t d_l X X^T X`.
3. Restore the original norm and apply adaptive compensation:
   `W_candidate = ||W||_F Y / ||Y||_F * (1 + alpha * lr * wd)`.
4. Use the base-update alignment protection to accept, reduce or skip the
   correction. A reduced correction is recomputed, not linearly interpolated.

Here `d_l = 2 * (1 - (l + 0.5) / L)` for zero-based layer `l`;
`R = ||D||_F / (lr * wd * ||W||_F + 1e-12)` and `alpha = R / (1 + R)`.
The polynomial uses the smaller Gram matrix for rectangular weights.
See [the exact algorithm](docs/ALGORITHM.md) for the protection rule and step
indexing. The implementation does not use a manual per-layer sensitivity table
or a separate Pullback-to-main-update norm budget.

Q/K/V and gate/up are separate **logical matrices**, even when Megatron stores
them in fused tensors. Embeddings, output heads, normalization parameters,
biases and MoE routers are excluded from Pullback. MoE routers use AdamW.

### Pullback Parameters

| Parameter | Default | Meaning |
|---|---:|---|
| `gamma` | 0.015 | Global spectral correction strength |
| `linear_scale` | 6.25 | Ratio `a_t / b_t` before depth scaling |
| `start_fraction` | 0.20 | Start of the linear rise |
| `peak_fraction` | 0.30 | End of the rise; start of cosine decay |
| `total_steps` | Training budget | End of cosine decay |
| `max_lr` | Peak matrix LR | Reference for current-LR matching |

The pulse rises linearly and then decays as a cosine to the final step; it is
also multiplied by `current_lr / max_lr`. There is no third contraction stage.
Thus `gamma` is not the only numerical choice: the fixed schedule fractions
and linear/cubic ratio above are also part of the released configuration.
Norm compensation and module protection are calculated online without a
manually selected module table. Ordinary weight decay is **not disabled**.

## Requirements and Installation

Reference runtime: Linux, Python 3.12, PyTorch **2.8.0 + CUDA 12.8**, NumPy 1.26.4,
Transformers 4.57.6. CUDA training requires a compatible NVIDIA driver and CUDA
toolkit/compiler for Megatron extensions. Experiments used BF16-capable GPUs.
Transformer Engine and Apex are not required by the included native-Torch
recipes. Qwen3 uses PyTorch SDPA's FlashAttention backend, not a separately
installed `flash-attn` package.

The framework snapshots are pinned to:

| Dependency | Commit |
|---|---|
| Megatron-LM | `4b4acac9a1d28ea6829c8d4f566d75698a21249d` |
| Emerging-Optimizers | `925e1bfe32b37f5e3d52afdbeb24cfaf2df85c00` |

One existing Megatron patch escapes a percent sign in CLI-help text. It is
retained and recorded in `provenance/Megatron-LM.patch`; it changes no training
arithmetic. Framework source and original licenses are included, not just
download instructions or launch scripts.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
bash scripts/install.sh
source scripts/env.sh
python tools/verify_sources.py
CUDA_VISIBLE_DEVICES='' python -m pytest -q tests
```

`scripts/install.sh` installs the pinned Torch CUDA wheel, project requirements,
and both local framework snapshots. It does not launch training or download
data. `environment/original_runtime.freeze.txt` preserves the original full
environment for auditing; its editable Git entries are historical references,
not installation commands for this release. See `requirements.txt` for the
portable runtime subset and `environment/constraints.txt` for core pins.

## Data and Tokenizers

Use the English `allenai/c4` dataset, revision
`1588ec454efa1a09f29cd18ddd04fe05fc8653a2`. Prepare local gzip JSONL shards with a
`text` field. No dataset or tokenizer files are bundled.

```text
<C4_ROOT>/c4-train.00000-of-01024.json.gz
<C4_ROOT>/c4-train.00001-of-01024.json.gz
...
<C4_ROOT>/c4-validation.00000-of-00008.json.gz
...
```

Dense LLaMA recipes use the `t5-base` tokenizer, pinned snapshot
`a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1`. Qwen3 uses the Qwen3-0.6B tokenizer
(not the T5 tokenizer); freeze and record its local revision for both arms.
All training loads tokenizers locally and disables network access.

```bash
export LOCAL_C4_ROOT=/path/to/c4/en
export T5_TOKENIZER=/path/to/local/t5-base
export TOKENIZER_MODEL=/path/to/local/Qwen3-0.6B
export OUTPUT_ROOT=/path/to/experiment_outputs
```

Dense no-packing loaders use **all shards present** in `LOCAL_C4_ROOT`; to
reproduce a particular data scope, expose exactly the same shards to both arms.
The large MoE loader selects the first 374 train shards by default; supply
all eight validation shards to match the experiment. The 1.3B runs used all 1,024 training shards.
The Qwen3 loader packs an EOS-separated continuous token stream, whereas dense
LLaMA and MoE recipes truncate/pad each document. Consequently their nominal
token-position budgets are not interchangeable effective-token counts.
More details are in [Data and Reproducibility](docs/REPRODUCIBILITY.md).

## Example Launches

Every launcher accepts `baseline` or `pullback`; the paired runs differ only in
whether the auxiliary hook is enabled when the same environment is used.
Use separate output directories for each run. Examples below are independent
commands, not a background queue, and must not compete for the same GPUs.

```bash
# LLaMA-style 130M, two GPUs, 20k steps
CUDA_VISIBLE_DEVICES=0,1 bash scripts/run_llama130.sh baseline
CUDA_VISIBLE_DEVICES=0,1 bash scripts/run_llama130.sh pullback

# LLaMA-1.3B, four GPUs, 60k steps, sequence length 1024
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_llama13b.sh baseline
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_llama13b.sh pullback

# Qwen3-0.6B, four GPUs, 100k steps, packed sequence length 256
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_qwen3.sh baseline
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_qwen3.sh pullback

# MoE: 3.65B total / 1.10B active, four GPUs with EP=4, 73k steps
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_moe1b.sh baseline
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_moe1b.sh pullback
```

| Recipe | Layers / hidden / FFN | Matrix / AdamW peak LR | Steps / warmup | Seq. / global batch | Micro / GPUs |
|---|---|---|---|---|---|
| LLaMA-style 130M | 12 / 768 / 2048 | .016 / .0032 | 20k / 2k | 256 / 256 | 64 / 2 |
| LLaMA-1.3B | 24 / 2048 / 5461 | .005 / .0008 | 60k / 6k | 1024 / 128 | 4 / 4 |
| Qwen3-0.6B | 28 / 1024 / 3072 | .004 / .0008 | 100k / 10k | 256 / 256 | 16 / 4 |
| MoE-1.10B active | 24 / 1536 / 3840 per expert | .003 / .0005 | 73k / 7.3k | 1024 / 128 | 4 / 4 |

The 350M launcher retains the original architecture (24 / 1024 / 2736) and
parameterized entry point. It requires an explicit `MATRIX_LR` and an
`ADAM_LR = 0.3 * MATRIX_LR`; it is a Megatron example, **not** a claim that it
recreates the earlier non-Megatron 350M result:

```bash
MATRIX_LR=0.016 ADAM_LR=0.0048 CUDA_VISIBLE_DEVICES=0,1,2,3 \
  bash scripts/run_llama350.sh pullback
```

All recipes use old-style Muon: momentum .95, Nesterov enabled, simple NS
coefficients, five NS steps, `shape_scaling`, BF16 forward/backward and FP32
optimizer master parameters. AdamW uses betas (.9, .95), epsilon 1e-8; WD .1,
gradient clipping 1.0, seed 42; LR uses linear warmup and cosine decay to zero.
Normalization/bias exclusions follow the pinned Megatron optimizer grouping.
Kimi/RMS-matched alternatives are deliberately not selected by these launchers.

For the large MoE, four processes with EP=4 have **DP=4** (expert DP=1).
Micro 4 and global batch 128 therefore produce **8** accumulation steps,
not 32. The original code records the actual optimizer ownership and parallel
configuration in `experiment_manifest.json`. Routers are FP32 softmax Top-2,
8 experts, auxiliary coefficient .01, no shared experts and no token dropping.

You can inspect a full command without starting training:

```bash
DRY_RUN=1 bash scripts/run_llama130.sh pullback
```

Dry runs still create the selected output directory (and a log for recipes
which originally logged through `tee`). They do not allocate GPUs. Batch-size
changes can alter routing/numerics, so match micro batch and DP between arms
when interpreting MoE results.

## Integrating With an Existing Megatron Entry Point

Attach once after constructing the normal optimizer and **before** loading its
checkpoint:

```python
from pullback import PullbackConfig, attach_pullback

handle = attach_pullback(
    optimizer, model_chunks,
    PullbackConfig(total_steps=20_000, max_lr=0.016),
)
```

The native training loop, synchronization, clipping and LR scheduler are
unchanged. Hooks run on inner optimizer steps before the master-to-BF16 copy.
Dense wrappers intentionally use the exact experimental defaults; they do
not all expose `PULLBACK_GAMMA` as an environment override. To configure the
standalone wrapper, use `training/train_with_pullback.py`, which supports
`PULLBACK_GAMMA`, `PULLBACK_START_FRACTION` and `PULLBACK_PEAK_FRACTION`, or
construct `PullbackConfig` explicitly. The large MoE entry exposes gamma.

## Reproduction Boundaries

- Dense hooks support TP=PP=1 and non-sharded optimizer wrappers with FP32
  masters. The large MoE adapter additionally supports sequential experts with
  expert parallelism; grouped GEMM and shared-expert layouts are not supported.
- The base Muon still sees the fused Megatron tensors. Only Pullback splits
  them into logical matrices. This must not be silently changed for a baseline.
- The oldest dense no-packing provider **rejects exact data-position resume**.
  Saving an optimizer counter does not implement data resume. Qwen3 and the
  large MoE provider use deterministic replay, with their documented conditions.
- Historical non-Megatron 130M/350M/Qwen2.5-0.5B training frameworks are not
  silently rewritten or advertised as reproduced by the Megatron recipes.
  The previous Qwen polynomial is included only as a regression-test reference.
- No new full training run is launched by assembling this release. See
  `provenance/VALIDATION.md` for the checks performed on this copy.

## Source Preservation and Licensing

`provenance/extracted_files.json` records the SHA-256 of every verbatim source
copy. Portable launchers are separate adaptations with explicit diffs; the
only adaptation to the original dense regression test replaces its machine-local
reference path. No project training or method Python file has been refactored,
pruned internally, or replaced by a newly derived algorithm.

Third-party sources retain their original license and notice files. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The project owner's license
choice is intentionally left for approval before public publication; this
review copy does not invent a license grant. Paper metadata is provided in
`CITATION.cff`; no publication venue, DOI or preprint identifier is asserted.
