"""Opt-in entry point; upstream training loop and optimizer code stay untouched."""
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(os.environ.get("MEGATRON_ROOT", Path(__file__).parent / "Megatron-LM"))
sys.path.insert(0, str(ROOT))

from megatron.training import get_args
from megatron.training import training
from pullback import PullbackConfig, attach_pullback


def main():
    original_factory = training.get_megatron_optimizer
    handles = []

    def factory(optimizer_config, model_chunks, *args, **kwargs):
        optimizer = original_factory(optimizer_config, model_chunks, *args, **kwargs)
        train_args = get_args()
        config = PullbackConfig(
            total_steps=train_args.train_iters, max_lr=train_args.lr,
            gamma=float(os.environ.get("PULLBACK_GAMMA", "0.015")),
            start_fraction=float(os.environ.get("PULLBACK_START_FRACTION", "0.2")),
            peak_fraction=float(os.environ.get("PULLBACK_PEAK_FRACTION", "0.3")),
        )
        handle = attach_pullback(optimizer, model_chunks, config)
        handles.append(handle)
        print(f"Pullback attached: {len(handle.bindings)} master tensors; {config}", flush=True)
        return optimizer

    training.get_megatron_optimizer = factory
    try:
        runpy.run_path(str(ROOT / "pretrain_gpt.py"), run_name="__main__")
        for handle in handles:
            print(f"Pullback completed {handle.num_corrections} logical matrix corrections", flush=True)
    finally:
        training.get_megatron_optimizer = original_factory
        for handle in handles:
            handle.remove()


if __name__ == "__main__":
    main()
