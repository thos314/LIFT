"""Shared launch configuration for LIFT interventions."""
import os

from .adapter import LIFTConfig


def config_from_env(total_steps, max_lr):
    return LIFTConfig(
        total_steps=total_steps,
        max_lr=max_lr,
        gamma=float(os.environ.get("LIFT_GAMMA", "0.015")),
        start_fraction=float(os.environ.get("LIFT_START_FRACTION", "0.2")),
        peak_fraction=float(os.environ.get("LIFT_PEAK_FRACTION", "0.3")),
        linear_scale=float(os.environ.get("LIFT_LINEAR_SCALE", "6.25")),
    )
