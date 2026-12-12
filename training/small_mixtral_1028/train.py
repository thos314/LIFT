"""Small Mixtral baseline through native Megatron MoE and optimizer APIs."""
import copy
from dataclasses import asdict
import json
import os
from pathlib import Path
import runpy

import torch

from megatron.core.optimizer.optimizer_config import ParamKey
from train_llama130_baseline import (ROOT, _EMERGING_OPTIMIZERS, data_provider,
                                     get_args, public_training, training)


ROUTER_KEY = ParamKey(name="*.mlp.router.*")


def configure_overrides(previous, adam_lr):
    overrides = copy.deepcopy(previous)
    for value in overrides.values():
        value.update(max_lr=adam_lr, min_lr=0.0)
    overrides[ROUTER_KEY] = dict(optimizer="adam", max_lr=adam_lr, min_lr=0.0)
    return overrides


def optimizer_inventory(optimizer, model_chunks):
    models = []
    for model in model_chunks:
        while hasattr(model, "module"):
            model = model.module
        models.append(model)
    names = {}
    router_names = []
    expert_count = 0
    total_count = 0
    for model in models:
        for name, param in model.named_parameters():
            is_router = ROUTER_KEY.matches(param, name)
            is_expert = ".experts.local_experts." in name
            use_adam = (is_router or param.ndim != 2
                        or getattr(param, "is_embedding_or_output_parameter", False))
            master = getattr(param, "main_param", param)
            names[id(master)] = (name, use_adam)
            total_count += param.numel()
            expert_count += param.numel() if is_expert else 0
            if is_router:
                router_names.append(name)
    groups = []
    observed = set()
    routers_in_adam = []
    for wrapper in optimizer.chained_optimizers:
        raw = wrapper.optimizer
        is_adam = isinstance(raw, torch.optim.AdamW)
        for group in raw.param_groups:
            group_names = []
            for param in group["params"]:
                name, expected_adam = names[id(param)]
                if id(param) in observed:
                    raise ValueError(f"Duplicate optimizer ownership: {name}")
                observed.add(id(param))
                if param.dtype != torch.float32:
                    raise ValueError(f"FP32 master required: {name}")
                if is_adam != expected_adam:
                    raise ValueError(f"Incorrect optimizer for {name}: {type(raw).__name__}")
                if name in router_names:
                    routers_in_adam.append(name)
                group_names.append(name)
            groups.append(dict(optimizer=type(raw).__name__, max_lr=group.get("max_lr"),
                               weight_decay=group["weight_decay"],
                               elements=sum(p.numel() for p in group["params"]),
                               parameter_names=group_names))
    if observed != set(names) or len(routers_in_adam) != 16:
        raise ValueError("Incomplete model ownership or incorrect router count")
    if total_count != 795009792 or expert_count != 717225984:
        raise ValueError(f"Unexpected model size: total={total_count}, experts={expert_count}")
    return dict(parameter_count=total_count, expert_parameter_count=expert_count,
                active_parameters_estimate=total_count - expert_count + expert_count * 2 // 8,
                routers_in_adamw=routers_in_adam, groups=groups)


def main():
    enabled = os.environ.get("ENABLE_PULLBACK", "0") == "1"
    original_pretrain = public_training.pretrain
    original_factory = training.get_megatron_optimizer
    entry = _EMERGING_OPTIMIZERS["muon"]
    previous = entry.default_param_overrides
    entry.default_param_overrides = configure_overrides(previous, 0.0008)

    def factory(*args, **kwargs):
        config = get_args()
        required = dict(num_layers=16, hidden_size=768, ffn_hidden_size=2432,
                        num_attention_heads=6, num_query_groups=3, num_experts=8,
                        moe_router_topk=2, moe_grouped_gemm=False,
                        expert_model_parallel_size=1, tensor_model_parallel_size=1,
                        pipeline_model_parallel_size=1, seq_length=1024,
                        global_batch_size=128, train_iters=60000, lr_warmup_iters=6000,
                        lr=0.005, min_lr=0.0, weight_decay=0.1, bf16=True,
                        muon_momentum=0.95, muon_nesterov=True, muon_num_ns_steps=5)
        for key, expected in required.items():
            if getattr(config, key) != expected:
                raise ValueError(f"Unexpected {key}: {getattr(config, key)} != {expected}")
        optimizer = original_factory(*args, **kwargs)
        inventory = optimizer_inventory(optimizer, args[1])
        pullback_config = None
        if enabled:
            from small_mixtral_1028.pullback import PullbackConfig, attach_moe_pullback
            pullback_config = PullbackConfig(total_steps=config.train_iters, max_lr=config.lr)
            optimizer.pullback_handle = attach_moe_pullback(optimizer, args[1], pullback_config)
            if config.rank == 0:
                print(f"MoE Pullback enabled: {pullback_config}; "
                      f"{len(optimizer.pullback_handle.bindings)} matrices; Router excluded", flush=True)
        if config.rank == 0:
            manifest = dict(settings=required, **inventory, fp32_master=True,
                            adam_lr=0.0008, adam_betas=[0.9, 0.95],
                            router_score_function=config.moe_router_score_function,
                            router_dtype=config.moe_router_dtype,
                            auxiliary_loss_coefficient=config.moe_aux_loss_coeff,
                            shared_experts=False, all_layers_moe=True,
                            optimizer="old Muon, simple NS5, shape_scaling, Nesterov",
                            micro_batch=config.micro_batch_size,
                            data_parallel_size=config.data_parallel_size,
                            gradient_accumulation=128 // (config.micro_batch_size * config.data_parallel_size),
                            token_positions_budget=60000 * 128 * 1024,
                            packing=False, pullback=enabled,
                            pullback_config=asdict(pullback_config) if enabled else None,
                            valid_tokens_note="Token-position budget includes padding, not a measured valid-token count")
            Path(os.environ["RUN_ROOT"], "experiment_manifest.json").write_text(
                json.dumps(manifest, indent=2))
            print(f"Verified small Mixtral: total={inventory['parameter_count']}, "
                  f"active={inventory['active_parameters_estimate']}, "
                  f"all {len(inventory['routers_in_adamw'])} routers use AdamW", flush=True)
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
        entry.default_param_overrides = previous


if __name__ == "__main__":
    main()
