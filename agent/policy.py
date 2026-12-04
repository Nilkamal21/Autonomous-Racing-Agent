"""CPU-friendly Actor-Critic MLP policy specification for PPO."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch.nn as nn


@dataclass(frozen=True)
class PolicySpec:
    """Neural network architecture specification for PPO Actor (pi) and Critic (vf)."""

    net_arch: tuple[int, ...] = (64, 64)
    activation: str = "tanh"
    device: str = "cpu"


_ACTIVATION_MAP: dict[str, type[nn.Module]] = {
    "tanh": nn.Tanh,
    "relu": nn.ReLU,
}


def build_policy_kwargs(spec: PolicySpec | None = None) -> dict[str, Any]:
    """Build Stable-Baselines3 ``policy_kwargs`` with separate Actor/Critic MLPs."""
    cfg = spec or PolicySpec()
    key = cfg.activation.lower().strip()
    if key not in _ACTIVATION_MAP:
        raise ValueError(
            f"Unsupported activation '{cfg.activation}'. Expected one of {sorted(_ACTIVATION_MAP)}."
        )

    layers = list(cfg.net_arch)
    return {
        "net_arch": {"pi": layers, "vf": layers},
        "activation_fn": _ACTIVATION_MAP[key],
    }
