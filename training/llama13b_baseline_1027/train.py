"""LLaMA-1.3B baseline using native Megatron training and optimizer interfaces."""
import copy
from dataclasses import asdict
import importlib
import json
import os
from pathlib import Path
import runpy

import torch

from train_llama130_baseline import (ROOT, _EMERGING_OPTIMIZERS, data_provider,
                                     get_args, public_training, training)


def main():
    original_pretrain = public_training.pretrain
    original_factory = training.get_megatron_optimizer
    original_jit_setup = training.set_jit_fusion_options
    entry = _EMERGING_OPTIMIZERS["muon"]
    previous_overrides = entry.default_param_overrides
    entry.default_param_overrides = copy.deepcopy(previous_overrides)
    adam_lr = float(os.environ.get("ADAM_LR", "0.0008"))
    muon_lr = float(os.environ.get("MUON_LR", "0.005"))
    for override in entry.default_param_overrides.values():
        override.update(max_lr=adam_lr, min_lr=0.0)

    def factory(*args, **kwargs):
        optimizer = original_factory(*args, **kwargs)
        config = get_args()
        required = dict(lr=muon_lr, weight_decay=0.1,
                        train_iters=int(os.environ.get("TRAIN_ITERS", "100000")),
                        lr_warmup_iters=int(os.environ.get("WARMUP_ITERS", "10000")),
                        global_batch_size=int(os.environ.get("GLOBAL_BATCH_SIZE", "512")),
                        seq_length=int(os.environ.get("SEQ_LENGTH", "256")),
                        num_layers=24, hidden_size=2048, ffn_hidden_size=5461,
                        num_attention_heads=32, bf16=True, muon_momentum=0.95,
                        muon_num_ns_steps=5, muon_nesterov=True)
        for key, value in required.items():
            if getattr(config, key) != value:
                raise ValueError(f"Unexpected {key}: {getattr(config, key)} != {value}")
        details = []
        for wrapper in optimizer.chained_optimizers:
            raw = wrapper.optimizer
            for group in raw.param_groups:
                if any(param.dtype != torch.float32 for param in group["params"]):
                    raise ValueError("FP32 master parameters are required")
                details.append(dict(optimizer=type(raw).__name__, max_lr=group.get("max_lr"),
                                    weight_decay=group.get("weight_decay"),
                                    elements=sum(p.numel() for p in group["params"]),
                                    dtypes=sorted({str(p.dtype) for p in group["params"]})))
        enabled = os.environ.get("ENABLE_PULLBACK", "0") == "1"
        pullback_config = None
        if enabled:
            from llama13b_baseline_1027.pullback_adapter import PullbackConfig, attach_pullback
            pullback_config = PullbackConfig(total_steps=config.train_iters, max_lr=config.lr)
            optimizer.pullback_handle = attach_pullback(optimizer, args[1], pullback_config)
            if config.rank == 0:
                print("Pullback enabled:", pullback_config, flush=True)
        if config.rank == 0:
            count = sum(p.numel() for model in args[1] for p in model.parameters())
            manifest = dict(settings=required, parameter_count=count, groups=details,
                            optimizer="old Muon, simple NS5, shape_scaling, momentum .95, Nesterov",
                            adam_lr=adam_lr, adam_betas=[0.9, 0.95], fp32_master=True,
                            micro_batch=config.micro_batch_size, data_parallel_size=config.data_parallel_size,
                            gradient_accumulation=config.global_batch_size // (config.micro_batch_size * config.data_parallel_size),
                            packing=False,
                            token_positions_budget=config.train_iters * config.global_batch_size * config.seq_length,
                            valid_tokens_note="No-packing budget includes padded positions; not an effective-token count",
                            pullback=enabled,
                            pullback_config=asdict(pullback_config) if pullback_config is not None else None)
            Path(os.environ["RUN_ROOT"], "experiment_manifest.json").write_text(json.dumps(manifest, indent=2))
            print("Verified LLaMA1.3B training:", json.dumps(manifest), flush=True)
        return optimizer

    def pretrain(config, provider, *args, **kwargs):
        return original_pretrain(config, data_provider, *args, **kwargs)

    def jit_setup(*args, **kwargs):
        initialization = importlib.import_module("megatron.training.initialize")
        original_warmup = initialization._warmup_jit_function
        config = get_args()
        skip = config.swiglu and not config.bias_swiglu_fusion and config.ffn_hidden_size % 2
        if skip:
            # This unused fusion warmup incorrectly halves the undoubled odd FFN width.
            initialization._warmup_jit_function = lambda **kw: None
            if config.rank == 0:
                print("Skipping unused fused-SwiGLU JIT warmup; FFN remains 5461", flush=True)
        try:
            return original_jit_setup(*args, **kwargs)
        finally:
            initialization._warmup_jit_function = original_warmup

    public_training.pretrain = pretrain
    training.get_megatron_optimizer = factory
    training.set_jit_fusion_options = jit_setup
    try:
        runpy.run_path(str(ROOT / "pretrain_gpt.py"), run_name="__main__")
    finally:
        public_training.pretrain = original_pretrain
        training.get_megatron_optimizer = original_factory
        training.set_jit_fusion_options = original_jit_setup
        entry.default_param_overrides = previous_overrides


if __name__ == "__main__":
    main()
