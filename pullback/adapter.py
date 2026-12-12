"""Standalone A+B2+C+D+E hooks for unsharded Megatron master parameters."""
import math
import re
from dataclasses import asdict, dataclass

import torch


@dataclass(frozen=True)
class PullbackConfig:
    total_steps: int
    max_lr: float
    gamma: float = 0.015
    start_fraction: float = 0.2
    peak_fraction: float = 0.3
    linear_scale: float = 6.25

    def __post_init__(self):
        if not (self.total_steps > 0 and self.max_lr > 0 and self.gamma >= 0):
            raise ValueError("Invalid steps, learning rate or gamma")
        if not 0 <= self.start_fraction < self.peak_fraction < 1:
            raise ValueError("Require 0 <= start < peak < 1")
        if self.linear_scale < 0:
            raise ValueError("linear_scale must be nonnegative")

    def coefficients(self, step, lr):
        start = int(self.total_steps * self.start_fraction)
        peak = int(self.total_steps * self.peak_fraction)
        if step < start:
            pulse = 0.0
        elif step < peak:
            pulse = min(1.0, (step - start + 1) / max(1, peak - start))
        else:
            u = min(1.0, max(0.0, (step - peak + 1) / (self.total_steps - peak)))
            pulse = 0.5 * (1.0 + math.cos(math.pi * u))
        pulse *= min(1.0, max(0.0, lr / self.max_lr))
        return self.gamma * self.linear_scale * pulse, self.gamma * pulse


def logical_matrices(weight, kind, model_config):
    """QKV is group-interleaved; FC1 is [gate; up] on TP=1."""
    if kind == "qkv":
        groups = model_config.num_query_groups or model_config.num_attention_heads
        head_size = model_config.kv_channels
        query_rows = model_config.num_attention_heads // groups * head_size
        sizes = (query_rows, head_size, head_size)
        if weight.shape[0] != groups * sum(sizes):
            raise ValueError("Unexpected QKV layout")
        views = weight.reshape(groups, sum(sizes), weight.shape[1]).split(sizes, dim=1)
        return [(name, view.reshape(-1, weight.shape[1]))
                for name, view in zip(("q", "k", "v"), views)]
    if kind == "fc1":
        if not model_config.gated_linear_unit:
            return [("up", weight)]
        if weight.shape[0] != 2 * model_config.ffn_hidden_size:
            raise ValueError("Unexpected gated FC1 layout")
        return list(zip(("gate", "up"), weight.chunk(2, dim=0)))
    return [(kind, weight)]


def write_matrix(weight, kind, module, value, model_config):
    if kind == "qkv":
        groups = model_config.num_query_groups or model_config.num_attention_heads
        head_size = model_config.kv_channels
        query_rows = model_config.num_attention_heads // groups * head_size
        views = weight.reshape(groups, query_rows + 2 * head_size, weight.shape[1]).split(
            (query_rows, head_size, head_size), dim=1
        )
        target = views[("q", "k", "v").index(module)]
        target.copy_(value.reshape_as(target))
    elif kind == "fc1" and model_config.gated_linear_unit:
        weight.chunk(2, dim=0)[("gate", "up").index(module)].copy_(value)
    else:
        weight.copy_(value)


def candidate(base, a, b, norm):
    cubic = base @ (base.T @ base) if base.shape[0] >= base.shape[1] else (base @ base.T) @ base
    value = base + a * base - b * cubic
    return value * (norm / value.norm().clamp_min(1e-12))


@torch.no_grad()
def correct_matrix(weight, direction, a, b, depth, wd_scale):
    norm = weight.norm().clamp_min(1e-12)
    base = weight / norm
    updated = candidate(base, a * depth, b * depth, norm)
    ratio = float(direction.norm()) / (wd_scale * float(norm) + 1e-12)
    alpha = ratio / (1.0 + ratio)
    proposed = updated * (1.0 + alpha * wd_scale)
    cost = float(torch.sum(direction * (proposed - weight)))
    slope = float(torch.sum(direction * weight))
    scale = 1.0 if cost <= 0.0 else min(1.0, wd_scale * max(0.0, -slope) / cost)
    if scale <= 0.0:
        return weight, dict(alpha=alpha, ratio=ratio, scale=scale)
    if scale < 1.0:
        updated = candidate(base, a * depth * scale, b * depth * scale, norm)
    return updated * (1.0 + alpha * wd_scale), dict(alpha=alpha, ratio=ratio, scale=scale)


class PullbackHandle:
    """Hooks execute inside the base optimizer step, before master-to-model copy."""
    def __init__(self, config, bindings):
        self.config = config
        self.bindings = bindings
        self.hooks = []
        self.snapshots = {}
        self.last_metrics = {}
        self.num_corrections = 0

    @torch.no_grad()
    def before_step(self, optimizer, args, kwargs):
        snapshots = {}
        for group in optimizer.param_groups:
            if group.get("pullback_config") != asdict(self.config):
                raise ValueError("Pullback checkpoint configuration mismatch")
            step = group.get("pullback_step", 0)
            lr, wd = float(group["lr"]), float(group.get("weight_decay", 0.0))
            a, b = self.config.coefficients(step, lr)
            if a == b == 0.0:
                continue
            if lr * wd < 0 or lr * wd >= 1:
                raise ValueError("Require 0 <= lr * weight_decay < 1")
            for param in group["params"]:
                if param in self.bindings and param.grad is not None:
                    snapshots[param] = (param.detach().clone(), lr, wd, a, b)
        self.snapshots[id(optimizer)] = snapshots

    @torch.no_grad()
    def after_step(self, optimizer, args, kwargs):
        metrics = {}
        for param, (before, lr, wd, a, b) in self.snapshots.pop(id(optimizer), {}).items():
            name, kind, layer, model_config = self.bindings[param]
            direction = before.mul_(1.0 - lr * wd).sub_(param)
            directions = dict(logical_matrices(direction, kind, model_config))
            depth = 2.0 * (1.0 - (layer + 0.5) / model_config.num_layers)
            # Split copies must be written back explicitly, not updated as if views.
            for module, weight in logical_matrices(param, kind, model_config):
                value, stats = correct_matrix(weight, directions[module], a, b, depth, lr * wd)
                write_matrix(param, kind, module, value, model_config)
                metrics[f"{name}/{module}"] = dict(stats, a=a, b=b, depth=depth)
                self.num_corrections += 1
        self.last_metrics[id(optimizer)] = metrics
        for group in optimizer.param_groups:
            group["pullback_step"] = group.get("pullback_step", 0) + 1

    def remove(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
        self.snapshots.clear()


def attach_pullback(optimizer, model_chunks, config):
    """Attach once after constructing a normal Megatron optimizer.

    Supports DP with TP=PP=1, non-sharded FP32/FP16 master wrappers only.
    Counter/config live in optimizer param groups and follow normal checkpoints.
    """
    if not isinstance(model_chunks, (list, tuple)):
        model_chunks = [model_chunks]
    if len(model_chunks) != 1:
        raise ValueError("Virtual pipeline/multiple model chunks are not supported")
    bindings = {}
    kinds = {"linear_qkv": "qkv", "linear_proj": "o", "linear_fc1": "fc1", "linear_fc2": "down"}
    for model in model_chunks:
        while hasattr(model, "module"):
            model = model.module
        mc = model.config
        if mc.tensor_model_parallel_size != 1 or mc.pipeline_model_parallel_size != 1:
            raise ValueError("Pullback currently requires TP=PP=1")
        if getattr(mc, "num_moe_experts", None) or getattr(mc, "attention_output_gate", False):
            raise ValueError("MoE and gated attention layouts are not supported")
        for name, param in model.named_parameters():
            match = re.search(r"(?:^|\.)layers\.(\d+)\..*\.(linear_qkv|linear_proj|linear_fc1|linear_fc2)\.weight$", name)
            if match is None:
                continue
            layer, kind = int(match[1]), kinds[match[2]]
            master = getattr(param, "main_param", param)
            if master.dtype != torch.float32 or master.ndim != 2:
                raise ValueError(f"Pullback requires FP32 master matrix: {name}")
            logical_matrices(master, kind, mc)
            bindings[master] = (name, kind, layer, mc)
    if not bindings:
        raise ValueError("No supported transformer matrices found")
    wrappers = getattr(optimizer, "chained_optimizers", [optimizer])
    raws = []
    for wrapper in wrappers:
        wc = getattr(wrapper, "config", None)
        if wc is not None and (getattr(wc, "use_distributed_optimizer", False)
                               or getattr(wc, "use_layer_wise_distributed_optimizer", False)):
            raise ValueError("Sharded/layer-wise optimizers are not supported")
        raw = getattr(wrapper, "optimizer", wrapper)
        if not isinstance(raw, torch.optim.Optimizer):
            raise TypeError("Expected a torch base optimizer inside Megatron wrapper")
        if any(p in bindings for g in raw.param_groups for p in g["params"]):
            if not isinstance(raw, torch.optim.AdamW) and getattr(raw, "weight_decay_method", None) != "decoupled":
                raise ValueError("Pullback requires Torch AdamW or an explicitly decoupled optimizer")
            raws.append(raw)
    owned = {p for raw in raws for g in raw.param_groups for p in g["params"] if p in bindings}
    if owned != set(bindings):
        raise ValueError("Model master parameters do not match optimizer ownership")
    if any("pullback_config" in g for raw in raws for g in raw.param_groups):
        raise ValueError("Pullback is already attached or checkpoint loaded; attach before loading")
    handle = PullbackHandle(config, bindings)
    for raw in raws:
        for group in raw.param_groups:
            group["pullback_step"] = 0
            group["pullback_config"] = asdict(config)
        handle.hooks.extend((raw.register_step_pre_hook(handle.before_step),
                             raw.register_step_post_hook(handle.after_step)))
    return handle
