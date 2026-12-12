"""CPU checks for optimizer overrides, independent of GPU training."""
import torch
import os
from pathlib import Path

import pytest

pytest.importorskip("megatron.core.optimizer.optimizer_config")
import megatron.core

os.environ.setdefault("MEGATRON_ROOT", str(Path(megatron.core.__file__).resolve().parents[2]))

from megatron.core.optimizer.optimizer_config import ParamKey
from training.moe.train import ROUTER_KEY, configure_overrides


def test_router_only_override():
    parameter = torch.nn.Parameter(torch.zeros(8, 768))
    for prefix in ("decoder", "module.decoder"):
        assert ROUTER_KEY.matches(parameter, f"{prefix}.layers.3.mlp.router.weight")
        assert not ROUTER_KEY.matches(parameter, f"{prefix}.layers.3.mlp.experts.local_experts.0.linear_fc1.weight")
        assert not ROUTER_KEY.matches(parameter, f"{prefix}.layers.3.self_attention.linear_qkv.weight")


def test_overrides_preserve_registry_defaults():
    key = ParamKey(name="*.embedding.*")
    original = {key: {"optimizer": "adam"}}
    configured = configure_overrides(original, 0.0008)
    assert original == {key: {"optimizer": "adam"}}
    assert configured[key]["max_lr"] == 0.0008
    assert configured[ROUTER_KEY] == dict(optimizer="adam", max_lr=0.0008, min_lr=0.0)
