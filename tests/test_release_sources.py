import importlib.util
from pathlib import Path
import sys

import pytest
import torch

from pullback.adapter import PullbackConfig, correct_matrix

ROOT = Path(__file__).resolve().parents[1]


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_math_copies_are_identical():
    reference = (ROOT / 'pullback/adapter.py').read_bytes()
    assert reference == (ROOT / 'training/llama13b_baseline_1027/pullback_adapter.py').read_bytes()
    assert reference == (ROOT / 'training/moe1b/code/pullback_math.py').read_bytes()


def test_moe_math_matches_dense_rectangular_cases():
    module = load_file('release_moe_math_test', ROOT / 'training/moe1b/code/pullback_math.py')
    torch.manual_seed(42)
    for shape in ((8, 6), (6, 8), (8, 8)):
        weight = torch.randn(*shape)
        direction = torch.randn(*shape) * .01
        expected, stats = correct_matrix(weight, direction, .08, .02, 1.5, .0016)
        actual, moe_stats = module.correct_matrix(weight, direction, .08, .02, 1.5, .0016)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert stats == moe_stats


def test_schedule_stops_and_tracks_lr():
    config = PullbackConfig(20000, .016)
    assert config.coefficients(3999, .016) == (0, 0)
    assert config.coefficients(4000, .016)[1] > 0
    assert config.coefficients(5999, .016) == (.09375, .015)
    assert config.coefficients(5999, .008) == (.046875, .0075)
    assert config.coefficients(19999, .016) == (0, 0)


@pytest.mark.parametrize('ep', [1, 2, 4])
def test_large_moe_bindings_keep_local_experts_and_exclude_router(ep):
    from test_small_moe_pullback import Model

    math_module = load_file('pullback_math', ROOT / 'training/moe1b/code/pullback_math.py')
    module = load_file('release_moe_binding_test', ROOT / 'training/moe1b/code/pullback.py')
    model = Model()
    model.config.tensor_model_parallel_size = 1
    model.config.pipeline_model_parallel_size = 1
    model.config.expert_model_parallel_size = ep
    model.config.num_moe_experts = 2 * ep
    bindings = module.matrix_bindings(model)
    assert len(bindings) == 6
    assert all('router' not in name and 'embedding' not in name
               for name, *_ in bindings.values())
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01, weight_decay=.1)
    handle = module.attach_moe_pullback(optimizer, model,
        math_module.PullbackConfig(100, .01, start_fraction=0, peak_fraction=.1))
    for parameter in model.parameters():
        parameter.grad = torch.randn_like(parameter)
    optimizer.step()
    assert handle.num_corrections == 10
    handle.remove()
