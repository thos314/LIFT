"""A+B2+C+D+E, applied to optimizer weights after Muon."""
import math
import torch


def coefficients(args, step, lr):
    start = args.pullback_start_step
    peak = start + args.pullback_rise_steps
    end = args.num_training_steps
    if step < start:
        pulse = 0.0
    elif step < peak:
        pulse = min(1.0, (step - start + 1) / args.pullback_rise_steps)
    else:
        u = min(1.0, max(0.0, (step - peak + 1) / max(1, end - peak)))
        pulse = 0.5 * (1.0 + math.cos(math.pi * u))
    pulse *= min(1.0, max(0.0, lr / args.lr))
    return args.pullback_gamma * 6.25 * pulse, args.pullback_gamma * pulse


def candidate(base, a, b, norm):
    if base.shape[0] >= base.shape[1]:
        cubic = base @ (base.T @ base)
    else:
        cubic = (base @ base.T) @ base
    value = base + a * base - b * cubic
    return value * (norm / value.norm().clamp_min(1e-12))


@torch.no_grad()
def capture(model, optimizer, args, step):
    if not args.pullback:
        return None
    if args.optimizer != "muon":
        raise ValueError("Qwen pullback requires standard Muon")
    groups = [g for g in optimizer.param_groups if g.get("use_muon", False)]
    lr = float(groups[0]["lr"])
    a, b = coefficients(args, step, lr)
    if a == 0.0 and b == 0.0:
        return None
    module = getattr(model, "module", model)
    names = {id(p): n for n, p in module.named_parameters()}
    bases = {}
    for group in groups:
        if float(group["lr"]) != lr:
            raise ValueError("This adapter requires one shared Muon learning rate")
        decay = 1.0 - lr * float(group.get("weight_decay", 0.0))
        for p in group["params"]:
            name = names[id(p)]
            if ".layers." in name and p.ndim == 2:
                bases[name] = (p.detach().float().clone(), decay)
    return a, b, lr, bases


@torch.no_grad()
def apply(model, args, state):
    if state is None:
        return {}
    a, b, lr, bases = state
    module = getattr(model, "module", model)
    layers = module.config.num_hidden_layers
    wd_scale = max(0.0, lr) * max(0.0, args.weight_decay)
    alpha_values, ratios, scales, effective, rounding = [], [], [], [], []
    for name, p in module.named_parameters():
        if name not in bases:
            continue
        before, decay = bases.pop(name)
        # Same post-synchronization displacement estimator as the LLaMA runs.
        direction = before.mul_(decay).sub_(p.detach())
        layer = int(name.split(".layers.", 1)[1].split(".", 1)[0])
        depth = 2.0 * (1.0 - (layer + 0.5) / layers)
        weight = p.detach().float()
        norm = weight.norm().clamp_min(1e-12)
        base = weight / norm
        updated = candidate(base, a * depth, b * depth, norm)
        ratio = float(direction.norm()) / (wd_scale * float(norm) + 1e-12)
        alpha = ratio / (1.0 + ratio)
        proposed = updated * (1.0 + alpha * wd_scale)
        cost = float(torch.sum(direction * (proposed - weight)))
        slope = float(torch.sum(direction * weight))
        scale = 1.0 if cost <= 0.0 else min(1.0, wd_scale * max(0.0, -slope) / cost)
        scales.append(scale)
        if scale <= 0.0:
            continue
        if scale < 1.0:
            updated = candidate(base, a * depth * scale, b * depth * scale, norm)
        updated = updated * (1.0 + alpha * wd_scale)
        intended = float((updated - weight).norm())
        p.copy_(updated.to(dtype=p.dtype))
        committed = float((p.float() - weight).norm()) if p.dtype != torch.float32 else intended
        effective.append(committed / max(float(norm), 1e-12))
        rounding.append(committed / max(intended, 1e-12))
        alpha_values.append(alpha)
        ratios.append(ratio)
    def mean(xs):
        return sum(xs) / len(xs) if xs else 0.0
    return {
        "orthogonal_pullback/three_phase_a": a,
        "orthogonal_pullback/three_phase_b": b,
        "orthogonal_pullback/compensation_alpha_mean": mean(alpha_values),
        "orthogonal_pullback/task_to_wd_ratio_mean": mean(ratios),
        "orthogonal_pullback/module_scale_mean": mean(scales),
        "orthogonal_pullback/committed_relative_delta_mean": mean(effective),
        "orthogonal_pullback/committed_to_intended_norm_mean": mean(rounding),
    }
