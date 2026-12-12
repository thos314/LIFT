# LIFT

**Shaping Gradient Feedback through Parameter Interventions for Language Model Pretraining**

Hanzhen Zhao · Anji Liu · Pan Zhou · Shuicheng Yan

## Idea

An optimizer changes parameters using the current gradient. Those parameters
also shape the feedback returned by the next batch: directions that are weakly
expressed can remain difficult to learn, even when the data contains useful
evidence.

LIFT intervenes on matrix weights after an ordinary optimizer step. It couples
gentle spectral redistribution with bounded, adaptive norm compensation to
support learning beyond already-dominant directions. It uses matrix products,
not SVD, and leaves the base optimizer and training loop intact.

## Install

LIFT can be used directly in Megatron by attaching it to an existing optimizer
(see [Use in Your Training](#use-in-your-training)). Install the LIFT interface
in your PyTorch environment:

```bash
git clone https://github.com/thos314/LIFT.git
cd LIFT
pip install -e .
```

The example `.sh` scripts additionally require:

- [Megatron-LM](https://github.com/NVIDIA/Megatron-LM), installed from a source
  checkout that includes `pretrain_gpt.py`.
- [Emerging-Optimizers](https://github.com/NVIDIA-NeMo/Emerging-Optimizers),
  installed in the same environment, for the Muon base optimizer.
- Linux, Python 3.12, PyTorch 2.8 with CUDA 12.8, a C++ compiler and BF16-capable
  NVIDIA GPUs. The examples target Megatron Core 0.19.2 and Emerging-Optimizers 0.4.0.

Set the path to your Megatron checkout and install the example dependencies:

```bash
export MEGATRON_ROOT=/path/to/Megatron-LM
bash scripts/install.sh
```

Install the two frameworks following their own installation guides. Their
source code is not included here; `scripts/install.sh` installs only LIFT and
the Python dependencies used by the examples.

## Try It

Run a five-step example with synthetic data on one GPU:

```bash
CUDA_VISIBLE_DEVICES=0 bash examples/smoke.sh
```

For LLaMA-130M pretraining, prepare local English C4 gzip shards and a local
`t5-base` tokenizer, then launch on two GPUs:

```bash
export LOCAL_C4_ROOT=/path/to/c4/en
export T5_TOKENIZER=/path/to/t5-base
export OUTPUT_ROOT=/path/to/outputs
CUDA_VISIBLE_DEVICES=0,1 bash examples/llama_130m.sh
```

The expected data filenames are `c4-train.00000-of-01024.json.gz` and
`c4-validation.00000-of-00008.json.gz`. Each JSON line must contain `text`.
The loader uses local files only; it does not download data during training.
Pass `baseline` to the same script to disable LIFT. More launch examples for
LLaMA-350M, LLaMA-1.3B, Qwen3-0.6B and MoE are in [`examples/`](examples/).

## LIFT Settings

The launch examples share these additional environment variables:

| Variable | Default | Meaning |
|---|---:|---|
| `LIFT_GAMMA` | `0.015` | Overall intervention strength. |
| `LIFT_START_FRACTION` | `0.2` | Training fraction at which intervention starts. |
| `LIFT_PEAK_FRACTION` | `0.3` | Training fraction at which its scheduled strength peaks. |
| `LIFT_LINEAR_SCALE` | `6.25` | Balance of linear expansion and cubic spectral redistribution. |

Strength rises linearly, then decays with a cosine, and is matched to the
current learning rate. Depth scaling, norm compensation and module protection
are computed automatically. Batch size, learning rate and other ordinary
training settings are specified in each example script.

```bash
LIFT_GAMMA=0.01 CUDA_VISIBLE_DEVICES=0,1 bash examples/llama_130m.sh
```

## Use in Your Training

Attach LIFT to a Megatron optimizer after construction, before loading its state:

```python
from lift import LIFTConfig, attach_lift

handle = attach_lift(
    optimizer, model_chunks,
    LIFTConfig(total_steps=20_000, max_lr=0.016, gamma=0.015),
)
```

LIFT operates on FP32 master weights, handles fused QKV and SwiGLU projections,
and excludes embeddings, output heads, normalization parameters and routers.
Use `attach_moe_lift` for sequential MoE experts. Tensor/pipeline parallelism
must be 1; sharded optimizer states and grouped-GEMM experts are not supported.

For development: `pip install -e '.[test]'` and `python -m pytest`.
Paper citation metadata is available in [`CITATION.cff`](CITATION.cff).
