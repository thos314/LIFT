# Review-Copy Validation

Prepared on 2026-11-30. This is a source extraction and CPU validation report,
not a claim of a new complete pretraining reproduction.

| Check | Result |
|---|---|
| Verbatim source SHA-256 verification | 3,148 files passed |
| Dense regression and compatibility tests | Passed |
| QKV MHA/GQA round-trip and explicit writeback | Passed |
| Previous Qwen polynomial/schedule equivalence | Passed |
| Inactive Pullback bitwise baseline equivalence | Passed |
| Optimizer counter/state reload regression | Passed |
| Dense/MoE/1.3B math-copy identity | Passed |
| MoE router exclusion and local expert ownership | Passed |
| EP-aware bindings for EP=1/2/4 (synthetic CPU models) | Passed |
| Total CPU test cases | 19 passed |
| Portable launcher shell syntax | All seven shell files passed |
| Baseline/Pullback dry-run command comparison | All five recipe pairs passed |
| FP32/BF16, WD and old-Muon command flags | Passed |
| Training entry-point imports and CLI `--help` | All five entries passed with GPUs hidden |
| New GPU training | Not launched |
| Fresh virtual-environment dependency installation | Not performed in this export |
| New multi-GPU training/checkpoint reproduction | Not performed in this export |

The CPU tests used the existing Python 3.12 Megatron runtime with `PYTHONPATH`
pointing at **the release copies** of Megatron-LM and Emerging-Optimizers.
Native-Torch fallback and upstream deprecation warnings were emitted; these
are not suppressed by edits to upstream code.

Commands:

```bash
source scripts/env.sh
python tools/verify_sources.py
python tools/validate_release.py
CUDA_VISIBLE_DEVICES='' python -m pytest -q tests
CUDA_VISIBLE_DEVICES='' python tools/check_entrypoints.py
```

Machine-readable checks are in `static_validation.json` and
`entrypoint_validation.json`. Original experiment code was not modified.
The project owner must still choose the publication license and review final
paper metadata before public release.
