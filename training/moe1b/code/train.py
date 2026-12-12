"""Small Mixtral baseline through native Megatron MoE and optimizer APIs."""
import copy
from dataclasses import asdict
import json
import os
from pathlib import Path
import runpy

import torch

from megatron.core.optimizer.optimizer_config import ParamKey
from common import (ROOT, _EMERGING_OPTIMIZERS, data_provider,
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
    config = models[0].config
    if observed != set(names) or len(routers_in_adam) != config.num_layers:
        raise ValueError("Incomplete model ownership or incorrect router count")
    h, layers, f = config.hidden_size, config.num_layers, config.ffn_hidden_size
    ep, experts = config.expert_model_parallel_size, config.num_moe_experts
    expected_expert = layers * 3 * h * f * (experts // ep)
    vocab = models[0].embedding.word_embeddings.weight.shape[0]
    shared = layers * (2 * h * config.num_attention_heads * config.kv_channels +
                       2 * h * config.num_query_groups * config.kv_channels + h * experts)
    shared += (2 * layers + 1) * h + 2 * vocab * h
    if total_count != expected_expert + shared or expert_count != expected_expert:
        raise ValueError(f"Unexpected model size: total={total_count}, experts={expert_count}")
    return dict(local_parameter_count=total_count, parameter_count=shared + expert_count * ep,
                expert_parameter_count=expert_count * ep,
                active_parameters_estimate=shared + expert_count * ep * config.moe_router_topk // experts,
                routers_in_adamw=routers_in_adam, groups=groups)


def main():
    enabled = os.environ.get("ENABLE_PULLBACK", "0") == "1"
    constructed = {}
    original_pretrain = public_training.pretrain
    original_factory = training.get_megatron_optimizer
    entry = _EMERGING_OPTIMIZERS["muon"]
    previous = entry.default_param_overrides
    adam_lr = float(os.environ.get('ADAM_LR', '0.0005'))
    entry.default_param_overrides = configure_overrides(previous, adam_lr)

    def factory(*args, **kwargs):
        config = get_args()
        smoke = os.environ.get('SMOKE', '0') == '1'
        required = dict(num_layers=2 if smoke else 24, hidden_size=64 if smoke else 1536,
                        ffn_hidden_size=128 if smoke else 3840,
                        num_attention_heads=4 if smoke else 12, num_query_groups=2 if smoke else 4, num_experts=8,
                        moe_router_topk=2, moe_grouped_gemm=False,
                        expert_model_parallel_size=int(os.environ.get('EP_SIZE', '4')), tensor_model_parallel_size=1,
                        pipeline_model_parallel_size=1, seq_length=int(os.environ.get('SEQ_LENGTH', '1024')),
                        global_batch_size=int(os.environ.get('GLOBAL_BATCH_SIZE', '128')),
                        train_iters=int(os.environ.get('TRAIN_ITERS', '60000')),
                        lr_warmup_iters=int(os.environ['WARMUP_ITERS']),
                        lr=float(os.environ.get('MATRIX_LR', '0.003')), min_lr=0.0, weight_decay=0.1, bf16=True,
                        muon_momentum=0.95, muon_nesterov=True, muon_num_ns_steps=5)
        for key, expected in required.items():
            if getattr(config, key) != expected:
                raise ValueError(f"Unexpected {key}: {getattr(config, key)} != {expected}")
        optimizer = original_factory(*args, **kwargs)
        constructed['optimizer'] = optimizer
        inventory = optimizer_inventory(optimizer, args[1])
        pullback_config = None
        if enabled:
            from pullback import PullbackConfig, attach_moe_pullback
            pullback_config = PullbackConfig(total_steps=config.train_iters, max_lr=config.lr,
                                            gamma=float(os.environ.get('PULLBACK_GAMMA', '0.015')))
            optimizer.pullback_handle = attach_moe_pullback(optimizer, args[1], pullback_config)
            if config.rank == 0:
                print(f"MoE Pullback enabled: {pullback_config}; "
                      f"{len(optimizer.pullback_handle.bindings)} matrices; Router excluded", flush=True)
        if config.rank == 0:
            manifest = dict(settings=required, **inventory, fp32_master=True,
                            adam_lr=adam_lr, adam_betas=[0.9, 0.95],
                            router_score_function=config.moe_router_score_function,
                            router_dtype=config.moe_router_dtype,
                            auxiliary_loss_coefficient=config.moe_aux_loss_coeff,
                            shared_experts=False, all_layers_moe=True,
                            optimizer="old Muon, simple NS5, shape_scaling, Nesterov",
                            micro_batch=config.micro_batch_size,
                            data_parallel_size=config.data_parallel_size,
                            expert_parallel_size=config.expert_model_parallel_size,
                            gradient_accumulation=config.global_batch_size // (config.micro_batch_size * config.data_parallel_size),
                            token_positions_budget=config.train_iters * config.global_batch_size * config.seq_length,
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
        optimizer = constructed.get('optimizer')
        if enabled and optimizer is not None and hasattr(optimizer, 'pullback_handle'):
            handle = optimizer.pullback_handle
            steps = [group.get('pullback_step') for wrapper in optimizer.chained_optimizers
                     for group in wrapper.optimizer.param_groups if 'pullback_step' in group]
            Path(os.environ['RUN_ROOT'], f'pullback_state_rank{get_args().rank}.json').write_text(
                json.dumps(dict(steps=steps, corrections_this_process=handle.num_corrections,
                                bound_local_matrices=len(handle.bindings)), indent=2))
        public_training.pretrain = original_pretrain
        training.get_megatron_optimizer = original_factory
        entry.default_param_overrides = previous


if __name__ == "__main__":
    main()
