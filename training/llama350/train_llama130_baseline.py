"""Opt-in baseline entry point using public external-data/optimizer interfaces."""
import copy
import json
import os
import runpy
import sys
from pathlib import Path

import torch

ROOT = Path(os.environ["MEGATRON_ROOT"])
sys.path.insert(0, str(ROOT))

import megatron.training as public_training
from megatron.core import parallel_state
from megatron.core.optimizer.emerging_optimizers import _EMERGING_OPTIMIZERS
from megatron.training import get_args, training

from local_c4_nopacking import LocalC4Batches


def data_provider(_):
    args = get_args()
    if args.dataloader_type != "external":
        raise ValueError("Use --dataloader-type external")
    if args.tensor_model_parallel_size != 1 or args.pipeline_model_parallel_size != 1:
        raise ValueError("Initial baseline supports TP=PP=1 only")
    rank = parallel_state.get_data_parallel_rank()
    world = parallel_state.get_data_parallel_world_size()
    root = os.environ["LOCAL_C4_ROOT"]
    train = LocalC4Batches(root, args.tokenizer_model, "train", rank, world,
                           args.micro_batch_size, args.seq_length, args.seed)
    valid = LocalC4Batches(root, args.tokenizer_model, "validation", rank, world,
                           args.eval_micro_batch_size, args.seq_length, args.seed)
    if args.consumed_train_samples or args.consumed_valid_samples:
        raise ValueError("Exact data-position resume is not yet implemented for this entry point")
    if rank == 0:
        manifest = dict(train_shards=[str(p) for p in train.files],
                        validation_shards=[str(p) for p in valid.files],
                        tokenizer=args.tokenizer_model, packing=False,
                        seq_length=args.seq_length, seed=args.seed,
                        data_scope="all locally cached C4 shards", network_access=False)
        Path(os.environ["RUN_ROOT"], "data_manifest.json").write_text(json.dumps(manifest, indent=2))
        print(f"Cached no-packing C4: {len(train.files)} train / {len(valid.files)} validation shards", flush=True)
    return iter(train), iter(valid), None


data_provider.is_distributed = True


def main():
    original_pretrain = public_training.pretrain
    original_factory = training.get_megatron_optimizer
    entry = _EMERGING_OPTIMIZERS["muon"]
    previous_overrides = entry.default_param_overrides
    entry.default_param_overrides = copy.deepcopy(previous_overrides)
    adam_lr = float(os.environ.get("ADAM_LR", "0.0032"))
    for override in entry.default_param_overrides.values():
        override.update(max_lr=adam_lr, min_lr=0.0)

    def factory(*args, **kwargs):
        optimizer = original_factory(*args, **kwargs)
        config = get_args()
        expected_lr = float(os.environ["MATRIX_LR"])
        if config.lr != expected_lr or config.weight_decay != 0.1 or not config.bf16:
            raise ValueError("Search requires requested Muon lr, wd=.1, BF16/master weights")
        if abs(adam_lr - 0.3 * expected_lr) > 1e-12:
            raise ValueError("350M search requires AdamW lr = 0.3 * Muon lr")
        details = []
        for wrapper in optimizer.chained_optimizers:
            raw = wrapper.optimizer
            for group in raw.param_groups:
                details.append(dict(optimizer=type(raw).__name__, max_lr=group.get("max_lr"),
                                    weight_decay=group.get("weight_decay"),
                                    elements=sum(p.numel() for p in group["params"]),
                                    dtypes=sorted({str(p.dtype) for p in group["params"]})))
                if any(p.dtype != torch.float32 for p in group["params"]):
                    raise ValueError("Optimizer is not using FP32 master parameters")
        if config.rank == 0:
            Path(os.environ["RUN_ROOT"], "optimizer_groups.json").write_text(json.dumps(details, indent=2))
            print("Verified optimizer groups:", details, flush=True)
        if os.environ.get("ENABLE_PULLBACK", "0") == "1":
            from pullback import PullbackConfig, attach_pullback
            pullback_config = PullbackConfig(total_steps=config.train_iters, max_lr=config.lr)
            optimizer.pullback_handle = attach_pullback(optimizer, model_chunks=args[1], config=pullback_config)
            if config.rank == 0:
                print(f"Pullback enabled: {pullback_config}", flush=True)
        return optimizer

    def pretrain(config, provider, *args, **kwargs):
        return original_pretrain(config, data_provider, *args, **kwargs)

    public_training.pretrain = pretrain
    training.get_megatron_optimizer = factory
    try:
        runpy.run_path(str(ROOT / "pretrain_gpt.py"), run_name="__main__")
    finally:
        public_training.pretrain = original_pretrain
        training.get_megatron_optimizer = original_factory
        entry.default_param_overrides = previous_overrides


if __name__ == "__main__":
    main()
