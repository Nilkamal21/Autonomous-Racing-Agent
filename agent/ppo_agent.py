"""Stable-Baselines3 PPO agent construction and loading helpers (CPU-only)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from stable_baselines3 import PPO

from agent.policy import PolicySpec, build_policy_kwargs
from training.config import PPOConfig


def create_ppo_agent(
    env: Any,
    ppo_config: PPOConfig | None = None,
    policy_spec: PolicySpec | None = None,
    *,
    seed: int = 42,
) -> PPO:
    """Create a CPU-only Stable-Baselines3 PPO agent with small MLP networks."""
    cfg = ppo_config or PPOConfig()
    spec = policy_spec or PolicySpec(net_arch=cfg.net_arch, device="cpu")
    policy_kwargs = build_policy_kwargs(spec)

    return PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=cfg.learning_rate,
        n_steps=cfg.n_steps,
        batch_size=cfg.batch_size,
        n_epochs=cfg.n_epochs,
        gamma=cfg.gamma,
        gae_lambda=cfg.gae_lambda,
        clip_range=cfg.clip_range,
        ent_coef=cfg.ent_coef,
        vf_coef=cfg.vf_coef,
        max_grad_norm=cfg.max_grad_norm,
        policy_kwargs=policy_kwargs,
        seed=seed,
        device="cpu",
        verbose=0,
    )


def load_ppo_agent(
    checkpoint_path: Path | str,
    env: Any = None,
    *,
    device: str = "cpu",
) -> PPO:
    """Load a saved PPO ``.zip`` checkpoint onto CPU (optionally binding ``env`` to resume)."""
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"PPO checkpoint not found: {path}")
    return PPO.load(str(path), env=env, device=device)
