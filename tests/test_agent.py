"""Tests for Phase 5 PPO agent, CPU policy, checkpoint manager, and training."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from agent.model_manager import ModelManager
from agent.policy import PolicySpec, build_policy_kwargs
from agent.ppo_agent import create_ppo_agent, load_ppo_agent
from environment.racing_env import EnvConfig, RacingEnv
from training.config import PPOConfig, load_config, setup_logging
from training.train import train_ppo


def test_policy_kwargs_builds_cpu_mlp_and_validates_activation() -> None:
    """PolicySpec should build separate Actor/Critic MLPs and reject bad activations."""
    kwargs = build_policy_kwargs(PolicySpec(net_arch=(64, 32), activation="relu"))
    assert kwargs["net_arch"] == {"pi": [64, 32], "vf": [64, 32]}
    assert kwargs["activation_fn"] is torch.nn.ReLU

    with pytest.raises(ValueError, match="Unsupported activation"):
        build_policy_kwargs(PolicySpec(activation="sigmoid"))


def test_ppo_agent_trains_on_cpu_and_updates_policy_weights() -> None:
    """PPO should initialize on CPU, collect a rollout, and update network parameters."""
    env = RacingEnv(config=EnvConfig(max_episode_steps=120))
    try:
        ppo_cfg = PPOConfig(
            total_timesteps=128,
            n_steps=64,
            batch_size=32,
            n_epochs=2,
            net_arch=(32, 32),
        )
        model = create_ppo_agent(env, ppo_config=ppo_cfg, seed=42)
        assert model.device.type == "cpu"

        before_params = [p.detach().clone() for p in model.policy.parameters()]
        model.learn(total_timesteps=128, progress_bar=False)
        after_params = list(model.policy.parameters())

        assert any(
            not torch.equal(b, a) for b, a in zip(before_params, after_params)
        )

        obs, _ = env.reset(seed=42)
        action, _ = model.predict(obs, deterministic=True)
        assert action.shape == (3,)
        assert action.dtype == np.float32
    finally:
        env.close()


def test_model_manager_save_load_and_resume_training(tmp_path: Path) -> None:
    """Saved checkpoints should reload cleanly and accumulate timesteps when resumed."""
    env = RacingEnv(config=EnvConfig(max_episode_steps=100))
    try:
        ppo_cfg = PPOConfig(n_steps=64, batch_size=32, n_epochs=2, net_arch=(32, 32))
        model = create_ppo_agent(env, ppo_config=ppo_cfg, seed=7)
        model.learn(total_timesteps=64, progress_bar=False)

        manager = ModelManager(tmp_path / "checkpoints")
        saved_path = manager.save_latest(model)
        assert saved_path.is_file()
        assert manager.resolve_checkpoint("latest") == saved_path

        reloaded = load_ppo_agent(saved_path, env=env, device="cpu")
        assert reloaded.num_timesteps == model.num_timesteps
        reloaded.learn(total_timesteps=64, reset_num_timesteps=False, progress_bar=False)
        assert reloaded.num_timesteps >= 128
    finally:
        env.close()


def test_train_ppo_pipeline_creates_checkpoints_and_evaluates(tmp_path: Path) -> None:
    """train_ppo should produce latest/best checkpoints and an EvaluationSummary."""
    base_cfg = load_config()
    test_cfg = replace(
        base_cfg,
        paths=replace(
            base_cfg.paths,
            logs_dir=tmp_path / "logs",
            checkpoints_dir=tmp_path / "checkpoints",
        ),
        ppo=replace(
            base_cfg.ppo,
            total_timesteps=128,
            n_steps=64,
            batch_size=32,
            n_epochs=2,
            net_arch=(32, 32),
            eval_freq=64,
            checkpoint_freq=64,
        ),
    )
    logger = setup_logging(test_cfg, logger_name="racing_ai_ppo_test")
    try:
        result = train_ppo(
            test_cfg,
            track_name="oval",
            total_timesteps=128,
            eval_episodes=1,
            env_config=EnvConfig(max_episode_steps=80),
            logger=logger,
        )
        assert result.latest_model_path.is_file()
        assert result.best_model_path.is_file()
        assert result.timesteps_trained >= 128
        assert result.final_summary.num_episodes == 1
        assert len(result.eval_history) >= 1

        resumed = train_ppo(
            test_cfg,
            track_name="oval",
            total_timesteps=64,
            resume_from="latest",
            eval_episodes=1,
            env_config=EnvConfig(max_episode_steps=80),
            logger=logger,
        )
        assert resumed.timesteps_trained > result.timesteps_trained
    finally:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()
