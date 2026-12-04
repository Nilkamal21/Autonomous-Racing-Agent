"""Custom Stable-Baselines3 callbacks for PPO progress monitoring and checkpointing."""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from agent.model_manager import ModelManager
from environment.racing_env import RacingEnv
from evaluation.metrics import EvaluationSummary, evaluate_policy


@dataclass(frozen=True)
class EvalRecord:
    """Snapshot of periodic policy evaluation metrics during training."""

    timesteps: int
    mean_reward: float
    lap_completion_rate: float
    mean_lap_time_s: float | None
    mean_avg_speed_mps: float
    mean_off_track_rate: float


class RacingTrainingCallback(BaseCallback):
    """Logs training episode statistics, saves checkpoints, and tracks best model."""

    def __init__(
        self,
        *,
        eval_env: RacingEnv,
        model_manager: ModelManager,
        logger: logging.Logger,
        eval_freq: int = 5_000,
        checkpoint_freq: int = 10_000,
        eval_episodes: int = 3,
        base_seed: int = 42,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose=verbose)
        self.eval_env = eval_env
        self.model_manager = model_manager
        self.app_logger = logger
        self.eval_freq = max(1, int(eval_freq))
        self.checkpoint_freq = max(1, int(checkpoint_freq))
        self.eval_episodes = max(1, int(eval_episodes))
        self.base_seed = int(base_seed)

        self._recent_rewards: deque[float] = deque(maxlen=20)
        self._recent_lengths: deque[int] = deque(maxlen=20)
        self._last_eval_step: int = 0
        self._last_ckpt_step: int = 0
        self.best_mean_reward: float = -float("inf")
        self.eval_history: list[EvalRecord] = []

    def _on_step(self) -> bool:
        """Called by SB3 after every environment step."""
        for info in self.locals.get("infos", []):
            ep_info = info.get("episode")
            if ep_info is not None:
                self._recent_rewards.append(float(ep_info["r"]))
                self._recent_lengths.append(int(ep_info["l"]))

        if self.num_timesteps - self._last_ckpt_step >= self.checkpoint_freq:
            self._last_ckpt_step = self.num_timesteps
            ckpt_path = self.model_manager.save(
                self.model, f"ppo_step_{self.num_timesteps}.zip"
            )
            self.app_logger.info("Saved periodic checkpoint: %s", ckpt_path.name)

        if self.num_timesteps - self._last_eval_step >= self.eval_freq:
            self._last_eval_step = self.num_timesteps
            self._run_evaluation()

        return True

    def _run_evaluation(self) -> EvaluationSummary:
        """Evaluate current policy deterministically without updating weights."""
        summary = evaluate_policy(
            self.eval_env,
            self.model,
            num_episodes=self.eval_episodes,
            base_seed=self.base_seed + 1000,
            deterministic=True,
        )
        record = EvalRecord(
            timesteps=int(self.num_timesteps),
            mean_reward=summary.mean_reward,
            lap_completion_rate=summary.lap_completion_rate,
            mean_lap_time_s=summary.mean_lap_time_s,
            mean_avg_speed_mps=summary.mean_avg_speed_mps,
            mean_off_track_rate=summary.mean_off_track_rate,
        )
        self.eval_history.append(record)

        rollout_mean = float(np.mean(self._recent_rewards)) if self._recent_rewards else float("nan")
        lap_str = f"{summary.mean_lap_time_s:.2f}s" if summary.mean_lap_time_s is not None else "N/A"
        self.app_logger.info(
            "[Step %6d] train_ep_rew=%.1f | eval_rew=%.1f | completion=%.0f%% | "
            "lap_time=%s | avg_speed=%.2f m/s | off_track=%.1f%%",
            self.num_timesteps,
            rollout_mean,
            summary.mean_reward,
            summary.lap_completion_rate * 100.0,
            lap_str,
            summary.mean_avg_speed_mps,
            summary.mean_off_track_rate * 100.0,
        )

        if summary.mean_reward > self.best_mean_reward:
            self.best_mean_reward = summary.mean_reward
            best_path = self.model_manager.save_best(self.model)
            self.app_logger.info(
                "New best PPO model (eval_rew=%.2f) saved to %s",
                self.best_mean_reward,
                best_path.name,
            )

        return summary
