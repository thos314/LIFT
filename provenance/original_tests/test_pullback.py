import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from pullback.adapter import (PullbackConfig, attach_pullback, correct_matrix,
                              logical_matrices, write_matrix)


def model_config(groups=2):
    return SimpleNamespace(num_query_groups=groups, num_attention_heads=4,
                           kv_channels=2, ffn_hidden_size=6, gated_linear_unit=True,
                           num_layers=2, tensor_model_parallel_size=1,
                           pipeline_model_parallel_size=1)


class Model(torch.nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.config = model_config()
        layer = torch.nn.Module()
        layer.self_attention = torch.nn.Module()
        layer.self_attention.linear_qkv = torch.nn.Linear(8, 16, bias=False)
        self.decoder = torch.nn.Module()
        self.decoder.layers = torch.nn.ModuleList([layer])
        layer.self_attention.linear_qkv.weight.data.copy_(weights)


@pytest.mark.parametrize("groups", [1, 2, 4])
def test_qkv_roundtrip(groups):
    config = model_config(groups)
    rows = 8 + 4 * groups
    weight = torch.arange(rows * 8).reshape(rows, 8).float()
    original = weight.clone()
    matrices = logical_matrices(weight, "qkv", config)
    for module, matrix in matrices:
        write_matrix(weight, "qkv", module, matrix.clone() + 1, config)
    torch.testing.assert_close(weight, original + 1)
    assert [m.shape[0] for _, m in matrices] == [8, groups * 2, groups * 2]


def test_fused_matches_independent_reference():
    torch.manual_seed(42)
    config = model_config()
    for kind, rows in (("qkv", 16), ("fc1", 12), ("o", 8), ("down", 8)):
        weights, direction = torch.randn(rows, 8), torch.randn(rows, 8) * 0.01
        result = weights.clone()
        directions = dict(logical_matrices(direction, kind, config))
        expected = {}
        for module, weight in logical_matrices(weights, kind, config):
            value, _ = correct_matrix(weight, directions[module], 0.08, 0.02, 1.5, 0.0016)
            expected[module] = value.clone()
            with torch.no_grad():
                write_matrix(result, kind, module, value, config)
        for module, actual in logical_matrices(result, kind, config):
            torch.testing.assert_close(actual, expected[module])


def test_matches_previous_qwen_math():
    path = Path('/home/zhaohanzhen/qwen25_pullback_20261007/qwen25_0p5b_training_bundle_20261007/original_project/code/mem_eff_pt')
    source = next(path.glob('*pullback*.py'))
    spec = importlib.util.spec_from_file_location("previous_pullback", source)
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    cfg = PullbackConfig(20000, 0.016)
    args = SimpleNamespace(pullback_start_step=4000, pullback_rise_steps=2000,
                           num_training_steps=20000, pullback_gamma=0.015, lr=0.016)
    for step in (0, 3999, 4000, 5999, 6000, 12000, 19999):
        assert cfg.coefficients(step, 0.008) == previous.coefficients(args, step, 0.008)
    for shape in ((6, 8), (8, 6)):
        weight = torch.randn(*shape)
        direction = torch.randn(*shape) * 0.01
        norm, depth, wd = weight.norm(), 1.5, 0.0016
        base = weight / norm
        ratio = float(direction.norm()) / (wd * float(norm) + 1e-12)
        alpha = ratio / (1 + ratio)
        candidate = previous.candidate(base, 0.08 * depth, 0.02 * depth, norm)
        cost = float((direction * (candidate * (1 + alpha * wd) - weight)).sum())
        slope = float((direction * weight).sum())
        scale = 1 if cost <= 0 else min(1, wd * max(0, -slope) / cost)
        expected = weight if scale <= 0 else previous.candidate(
            base, 0.08 * depth * scale, 0.02 * depth * scale, norm) * (1 + alpha * wd)
        actual, _ = correct_matrix(weight, direction, 0.08, 0.02, depth, wd)
        torch.testing.assert_close(actual, expected)


def test_inactive_is_identical():
    torch.manual_seed(3)
    model = Model(torch.randn(16, 8))
    control = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.1)
    baseline = torch.optim.AdamW(control.parameters(), lr=0.01, weight_decay=0.1)
    handle = attach_pullback(opt, model, PullbackConfig(100, 0.01))
    for _ in range(3):
        grad = torch.randn(16, 8)
        next(model.parameters()).grad = grad.clone()
        next(control.parameters()).grad = grad.clone()
        opt.step()
        baseline.step()
    assert torch.equal(next(model.parameters()), next(control.parameters()))
    assert handle.num_corrections == 0
    handle.remove()


def test_checkpoint_counter_and_parameters():
    torch.manual_seed(8)
    weights = torch.randn(16, 8)
    cfg = PullbackConfig(100, 0.01, start_fraction=0, peak_fraction=0.1)
    model = Model(weights)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.1)
    handle = attach_pullback(opt, model, cfg)
    for _ in range(3):
        next(model.parameters()).grad = torch.randn(16, 8)
        opt.step()
    saved = copy.deepcopy(opt.state_dict())
    restored = Model(next(model.parameters()).detach())
    restored_opt = torch.optim.AdamW(restored.parameters(), lr=0.01, weight_decay=0.1)
    restored_handle = attach_pullback(restored_opt, restored, cfg)
    restored_opt.load_state_dict(saved)
    assert restored_opt.param_groups[0]["pullback_step"] == 3
    grad = torch.randn(16, 8)
    next(model.parameters()).grad = grad.clone()
    next(restored.parameters()).grad = grad.clone()
    opt.step()
    restored_opt.step()
    torch.testing.assert_close(next(model.parameters()), next(restored.parameters()), rtol=0, atol=0)
    assert handle.num_corrections > 0 and restored_handle.num_corrections > 0


def test_reject_tensor_parallel():
    model = Model(torch.randn(16, 8))
    model.config.tensor_model_parallel_size = 2
    with pytest.raises(ValueError, match="TP=PP"):
        attach_pullback(torch.optim.AdamW(model.parameters()), model, PullbackConfig(100, 0.01))
