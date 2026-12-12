import copy
from types import SimpleNamespace

import torch
import pytest

from lift.adapter import correct_matrix, logical_matrices, write_matrix
from lift.moe import LIFTConfig, attach_moe_lift, matrix_bindings


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(num_layers=1, num_moe_experts=2,
                                      num_attention_heads=2, num_query_groups=2,
                                      kv_channels=2, ffn_hidden_size=6,
                                      moe_ffn_hidden_size=6, gated_linear_unit=True,
                                      moe_grouped_gemm=False, expert_model_parallel_size=1,
                                      tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
        self.embedding = torch.nn.Embedding(16, 4)
        layer = torch.nn.Module()
        layer.self_attention = torch.nn.Module()
        layer.self_attention.linear_qkv = torch.nn.Linear(4, 12, bias=False)
        layer.self_attention.linear_proj = torch.nn.Linear(4, 4, bias=False)
        layer.mlp = torch.nn.Module()
        layer.mlp.router = torch.nn.Linear(4, 2, bias=False)
        layer.mlp.experts = torch.nn.Module()
        layer.mlp.experts.local_experts = torch.nn.ModuleList()
        for _ in range(2):
            expert = torch.nn.Module()
            expert.linear_fc1 = torch.nn.Linear(4, 12, bias=False)
            expert.linear_fc2 = torch.nn.Linear(6, 4, bias=False)
            layer.mlp.experts.local_experts.append(expert)
        self.decoder = torch.nn.Module()
        self.decoder.layers = torch.nn.ModuleList([layer])


def test_bindings_exclude_router_and_split_each_expert():
    bindings = matrix_bindings(Model())
    assert len(bindings) == 6
    assert sum(len(logical_matrices(p, kind, mc)) for p, (_, kind, _, mc) in bindings.items()) == 10
    assert all("router" not in name and "embedding" not in name for name, *_ in bindings.values())


@pytest.mark.parametrize('ep', [1, 2, 4])
def test_expert_parallel_bindings(ep):
    model = Model()
    model.config.expert_model_parallel_size = ep
    model.config.num_moe_experts = 2 * ep
    assert len(matrix_bindings(model)) == 6


def test_inactive_matches_baseline_bitwise():
    torch.manual_seed(42)
    model = Model()
    control = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.1)
    ref = torch.optim.AdamW(control.parameters(), lr=0.01, weight_decay=0.1)
    handle = attach_moe_lift(opt, model, LIFTConfig(100, 0.01))
    for p, q in zip(model.parameters(), control.parameters()):
        p.grad = torch.randn_like(p)
        q.grad = p.grad.clone()
    opt.step()
    ref.step()
    assert handle.num_corrections == 0
    assert all(torch.equal(p, q) for p, q in zip(model.parameters(), control.parameters()))


def test_active_matches_independent_matrix_updates_and_preserves_router():
    torch.manual_seed(42)
    model = Model()
    control = copy.deepcopy(model)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    config = LIFTConfig(100, 0.01, start_fraction=0, peak_fraction=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.1)
    ref = torch.optim.AdamW(control.parameters(), lr=0.01, weight_decay=0.1)
    handle = attach_moe_lift(opt, model, config)
    for p, q in zip(model.parameters(), control.parameters()):
        p.grad = torch.randn_like(p)
        q.grad = p.grad.clone()
    ref.step()
    opt.step()
    expected = dict(control.named_parameters())
    a, b = config.coefficients(0, 0.01)
    for actual, (name, kind, _, mc) in handle.bindings.items():
        weight = expected[name].detach().clone()
        direction = before[name] * 0.999 - weight
        parts = dict(logical_matrices(direction, kind, mc))
        for module, matrix in logical_matrices(weight, kind, mc):
            updated, _ = correct_matrix(matrix, parts[module], a, b, 1.0, 0.001)
            write_matrix(weight, kind, module, updated, mc)
        torch.testing.assert_close(actual, weight)
    assert handle.num_corrections == 10
    torch.testing.assert_close(model.embedding.weight, control.embedding.weight, rtol=0, atol=0)
    torch.testing.assert_close(model.decoder.layers[0].mlp.router.weight,
                               control.decoder.layers[0].mlp.router.weight, rtol=0, atol=0)
