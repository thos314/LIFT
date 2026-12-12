from dataclasses import asdict

import pytest

from lift import LIFTConfig, config_from_env


def test_environment_defaults(monkeypatch):
    for name in ('GAMMA', 'START_FRACTION', 'PEAK_FRACTION', 'LINEAR_SCALE'):
        monkeypatch.delenv('LIFT_' + name, raising=False)
    assert asdict(config_from_env(20000, .016)) == asdict(LIFTConfig(20000, .016))


def test_environment_overrides(monkeypatch):
    monkeypatch.setenv('LIFT_GAMMA', '0.01')
    monkeypatch.setenv('LIFT_START_FRACTION', '0.1')
    monkeypatch.setenv('LIFT_PEAK_FRACTION', '0.4')
    monkeypatch.setenv('LIFT_LINEAR_SCALE', '5')
    config = config_from_env(20000, .016)
    assert (config.gamma, config.start_fraction, config.peak_fraction, config.linear_scale) == (.01, .1, .4, 5)


def test_schedule_boundaries_and_lr_matching():
    config = LIFTConfig(20000, .016)
    assert config.coefficients(3999, .016) == (0, 0)
    assert config.coefficients(4000, .016)[1] > 0
    assert config.coefficients(5999, .016) == (.09375, .015)
    assert config.coefficients(5999, .008) == (.046875, .0075)
    assert config.coefficients(19999, .016) == (0, 0)


@pytest.mark.parametrize('kwargs', [dict(total_steps=0), dict(max_lr=0), dict(gamma=-1),
    dict(start_fraction=.5, peak_fraction=.4)])
def test_invalid_config(kwargs):
    settings = dict(total_steps=100, max_lr=.01)
    settings.update(kwargs)
    with pytest.raises(ValueError):
        LIFTConfig(**settings)
