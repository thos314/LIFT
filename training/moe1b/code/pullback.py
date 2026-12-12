"""Opt-in MoE bindings; reuse the unchanged dense Pullback update and hooks."""
from dataclasses import asdict
import re

import torch

from pullback_math import (
    PullbackConfig, PullbackHandle, logical_matrices,
)


def matrix_bindings(model):
    while hasattr(model, "module"):
        model = model.module
    config = model.config
    if any(getattr(config, name, 1) != 1 for name in (
            "tensor_model_parallel_size", "pipeline_model_parallel_size")):
        raise ValueError("MoE Pullback requires TP=PP=1")
    ep = config.expert_model_parallel_size
    if ep < 1 or config.num_moe_experts % ep:
        raise ValueError("Expert count must be divisible by EP")
    if not config.num_moe_experts or config.moe_grouped_gemm:
        raise ValueError("Sequential MoE experts are required")
    if config.moe_ffn_hidden_size != config.ffn_hidden_size:
        raise ValueError("This adapter requires equal configured FFN widths")
    if getattr(config, "moe_shared_expert_intermediate_size", None):
        raise ValueError("Shared experts are not part of this experiment")
    pattern = re.compile(
        r"(?:^|\.)layers\.(\d+)\."
        r"(?:self_attention\.(linear_qkv|linear_proj)|"
        r"mlp\.experts\.local_experts\.\d+\.(linear_fc1|linear_fc2))\.weight$")
    kinds = {"linear_qkv": "qkv", "linear_proj": "o", "linear_fc1": "fc1",
             "linear_fc2": "down"}
    bindings = {}
    for name, param in model.named_parameters():
        match = pattern.search(name)
        if match is None:
            continue
        kind = kinds[match[2] or match[3]]
        master = getattr(param, "main_param", param)
        if master.dtype != torch.float32 or master.ndim != 2:
            raise ValueError(f"Expected FP32 master matrix: {name}")
        logical_matrices(master, kind, config)
        bindings[master] = (name, kind, int(match[1]), config)
    expected = config.num_layers * (2 + 2 * (config.num_moe_experts // ep))
    if len(bindings) != expected:
        raise ValueError(f"Expected {expected} Attention/expert matrices, got {len(bindings)}")
    return bindings


def attach_moe_pullback(optimizer, model_chunks, config):
    if not isinstance(model_chunks, (list, tuple)):
        model_chunks = [model_chunks]
    if len(model_chunks) != 1:
        raise ValueError("A single model chunk is required")
    bindings = matrix_bindings(model_chunks[0])
    raws = []
    for wrapper in getattr(optimizer, "chained_optimizers", [optimizer]):
        wrapper_config = getattr(wrapper, "config", None)
        if wrapper_config is not None and (
                getattr(wrapper_config, "use_distributed_optimizer", False)
                or getattr(wrapper_config, "use_layer_wise_distributed_optimizer", False)):
            raise ValueError("Sharded optimizer state is not supported")
        raw = getattr(wrapper, "optimizer", wrapper)
        if not isinstance(raw, torch.optim.Optimizer):
            raise TypeError("Expected a Torch base optimizer")
        if any(p in bindings for group in raw.param_groups for p in group["params"]):
            if not isinstance(raw, torch.optim.AdamW) and getattr(raw, "weight_decay_method", None) != "decoupled":
                raise ValueError("Explicit decoupled weight decay is required")
            raws.append(raw)
    owned = {p for raw in raws for group in raw.param_groups for p in group["params"] if p in bindings}
    if owned != set(bindings):
        raise ValueError("Incomplete optimizer ownership of MoE matrices")
    if any("pullback_config" in group for raw in raws for group in raw.param_groups):
        raise ValueError("Pullback is already attached")
    handle = PullbackHandle(config, bindings)
    for raw in raws:
        for group in raw.param_groups:
            group["pullback_step"] = 0
            group["pullback_config"] = asdict(config)
        handle.hooks.extend((raw.register_step_pre_hook(handle.before_step),
                             raw.register_step_post_hook(handle.after_step)))
    return handle
