# Data and Reproducibility

## What Was Preserved

The release copies project method and training Python modules byte for byte.
`provenance/extracted_files.json` maps release paths to original source labels
and SHA-256 hashes. Both method copies retained by the historical dense and
MoE entry points remain separate: deduplicating them could change imports or
checkpoint behavior. They currently match the primary adapter exactly.

`vendor/` contains tracked framework sources from the local experiment
checkout, including its existing CLI help fix. Git history, build products,
caches and upstream editor/agent metadata are omitted; source omissions are
recorded in `provenance/upstream.json`. Framework licenses remain intact.

Only launch/environment wrappers and documentation are newly written.
Portable launcher diffs preserve original files in `provenance/original_launchers`.
They replace host paths, use the active Python interpreter, select old-style
Muon rather than the optional Kimi branch, accept the paired case selector,
and apply the explicitly documented model presets. They are not byte-identical
copies of launchers, unlike the method and training modules.

## Dataset Scope

Use English C4 revision `1588ec454efa1a09f29cd18ddd04fe05fc8653a2`.
Keep train and validation split names unchanged; never include validation in
training. The no-packing dense loaders discover all matching local files.
The large MoE loader deliberately selects the first `C4_TRAIN_SHARDS=374`
training files; the experiment used all eight validation files. The loader
discovers whichever validation shards are present, so check that set explicitly. See its
`training/moe1b/code/data.py` for the explicit checks.

The no-packing path tokenizes each document with tokenizer defaults and
truncates/pads it to the requested length. Labels shift left, and PAD labels
are masked out. There is no additional dataset preprocessing or download
inside training. A budget of `steps * global_batch * sequence_length` therefore
counts padded positions, not measured non-padding tokens.

Qwen3 uses `LocalC4PackedBatches`, which concatenates document tokens separated
by EOS. Attention is causal across document boundaries, not document-isolated.
The sequence length in the released Qwen3 profile is 256; do not silently
substitute 1024 and interpret it as the same experiment.

The large MoE's nominal budget is `73000 * 128 * 1024 = 9,568,256,000`
token positions. Its training uses EP=4 and DP=4 on four processes; expert
parameters have expert-DP=1. Global batch is divided by ordinary DP, so
accumulation is `128 / (4 * 4) = 8`.

## Tokenizer Acquisition

Download tokenizers separately with Hugging Face tools or an authenticated
client, then point the environment variables at the local directories. For
T5 use `google-t5/t5-base` (historically `t5-base`), revision
`a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1`. For Qwen3 use the tokenizer from
`Qwen/Qwen3-0.6B`, with the same frozen tokenizer files for both paired runs.
Tokenizers and dataset downloads remain subject to their respective licenses.
No download credentials or hub tokens belong in a source release.

## Checkpoints and Resume

- `training/local_c4_nopacking.py` does not record iterator position. Its dense
  data provider explicitly rejects consumed sample counters on resume. Do not
  bypass this guard and claim continuation is identical to uninterrupted training.
- Qwen3's packed provider replays the deterministic CPU token stream to skip
  consumed samples. Keep DP, seed, shards, tokenizer and preprocessing identical.
  With `FIXED_VALIDATION=1`, each evaluation reuses the same cached batches.
- The large MoE provider also supports deterministic replay. Its launcher
  automatically supplies `--load` when the chosen output directory has a
  checkpoint marker. Consequently always use a fresh `RUN_ROOT` for a new
  baseline/Pullback pair, and do not switch the algorithm in an existing run.
- Save intervals are those in the portable launchers. Dense and Qwen3 recipes
  use Torch checkpoints; large MoE uses native `torch_dist` checkpoints and
  exposes retention options. Verify capacity before long runs; this release
  does not delete checkpoints or manage GPU ownership in the background.

## Evaluation Comparability

Match data scope, tokenizer, initialization seed, micro batch, DP/EP layout,
LR schedules and evaluation sampling between baseline and Pullback. Changing
micro batch can change MoE auxiliary-loss/routing behavior even at fixed
global batch. Old advancing-stream validation can fluctuate because it does
not reuse exactly the same examples. FP32 master weights do not imply FP32
attention or necessarily FP32 Newton-Schulz matmul; precision settings of the
pinned base optimizer must also be retained.

The package is a code review/export, not a new full multi-seed reproduction.
Historical non-Megatron results require their original framework and configs;
the 350M Megatron example is not relabeled as those historical results.

## Before Publishing

Choose and add the project-owned code license, fill in paper/citation details,
and review third-party notices. Do not publish original machine-local datasets,
model weights or runtime output directories unintentionally. The `.gitignore`
and integrity tool help prevent accidental additions but do not replace review.
