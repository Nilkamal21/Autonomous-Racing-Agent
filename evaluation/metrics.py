"""Reproducible episode rollout and performance metrics shared across controllers and PPO."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from environment.racing_env import RacingEnv


class PolicyProtocol(Protocol):
    """Minimal policy interface shared by BaselineController and Stable-Baselines3 models."""

    def predict(
        self, observation: np.ndarray, deterministic: bool = True
    ) -> tuple[np.ndarray, Any]: ...


@dataclass(frozen=True)
class EpisodeMetrics:
    """Measured telemetry summary for a single evaluation episode."""

    episode_index: int
    completed_lap: bool
    laps_completed: int
    crashed: bool
    stalled: bool
    truncated: bool
    steps: int
    episode_time_s: float
    lap_time_s: float | None
    total_reward: float
    avg_speed_mps: float
    max_speed_mps: float
    off_track_steps: int
    off_track_rate: float
    mean_abs_steer_delta: float
    distance_m: float


@dataclass(frozen=True)
class EvaluationSummary:
    """Aggregated evaluation metrics across multiple independent episodes."""

    num_episodes: int
    lap_completion_rate: float
    crash_rate: float
    stall_rate: float
    mean_reward: float
    std_reward: float
    mean_lap_time_s: float | None
    best_lap_time_s: float | None
    mean_avg_speed_mps: float
    mean_max_speed_mps: float
    mean_off_track_rate: float
    mean_abs_steer_delta: float
    episodes: tuple[EpisodeMetrics, ...]

    def to_dict(self) -> dict[str, Any]:
        """Convert summary fields to a flat dictionary for logging or tables."""
        return {
            "num_episodes": self.num_episodes,
            "lap_completion_rate": self.lap_completion_rate,
            "crash_rate": self.crash_rate,
            "stall_rate": self.stall_rate,
            "mean_reward": self.mean_reward,
            "std_reward": self.std_reward,
            "mean_lap_time_s": self.mean_lap_time_s,
            "best_lap_time_s": self.best_lap_time_s,
            "mean_avg_speed_mps": self.mean_avg_speed_mps,
            "mean_max_speed_mps": self.mean_max_speed_mps,
            "mean_off_track_rate": self.mean_off_track_rate,
            "mean_abs_steer_delta": self.mean_abs_steer_delta,
        }


def run_episode(
    env: RacingEnv,
    policy: PolicyProtocol,
    *,
    episode_index: int = 0,
    seed: int | None = None,
    reset_options: dict[str, Any] | None = None,
    deterministic: bool = True,
) -> EpisodeMetrics:
    """Run one complete evaluation episode without modifying the policy."""
    obs, _ = env.reset(seed=seed, options=reset_options)

    total_reward = 0.0
    speeds: list[float] = []
    steer_deltas: list[float] = []
    off_track_steps = 0
    prev_steer: float | None = None

    terminated = False
    truncated = False
    info: dict[str, Any] = {}

    while not (terminated or truncated):
        action, _ = policy.predict(obs, deterministic=deterministic)
        steer = float(np.clip(action[0], -1.0, 1.0))
        if prev_steer is not None:
            steer_deltas.append(abs(steer - prev_steer))
        prev_steer = steer

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        speeds.append(float(info["speed"]))
        if not info["is_on_track"]:
            off_track_steps += 1

    steps = int(info.get("step_count", len(speeds)))
    elapsed_time = float(info.get("elapsed_time", steps * env.config.dt))
    laps_completed = int(info.get("laps_completed", 0))
    completed_lap = laps_completed >= env.config.target_laps
    crashed = bool(info.get("is_crashed", False))
    stalled = bool(info.get("is_stalled", False))

    avg_speed = float(np.mean(speeds)) if speeds else 0.0
    max_speed = float(np.max(speeds)) if speeds else 0.0
    off_track_rate = float(off_track_steps / steps) if steps > 0 else 0.0
    smoothness = float(np.mean(steer_deltas)) if steer_deltas else 0.0
    distance_m = float(info.get("accumulated_distance", 0.0))

    return EpisodeMetrics(
        episode_index=episode_index,
        completed_lap=completed_lap,
        laps_completed=laps_completed,
        crashed=crashed,
        stalled=stalled,
        truncated=truncated,
        steps=steps,
        episode_time_s=elapsed_time,
        lap_time_s=elapsed_time if completed_lap else None,
        total_reward=total_reward,
        avg_speed_mps=avg_speed,
        max_speed_mps=max_speed,
        off_track_steps=off_track_steps,
        off_track_rate=off_track_rate,
        mean_abs_steer_delta=smoothness,
        distance_m=distance_m,
    )


def summarize_episodes(episodes: list[EpisodeMetrics]) -> EvaluationSummary:
    """Aggregate per-episode metrics into an overall EvaluationSummary."""
    if not episodes:
        raise ValueError("Cannot summarize an empty list of episodes.")

    n = len(episodes)
    rewards = [ep.total_reward for ep in episodes]
    lap_times = [ep.lap_time_s for ep in episodes if ep.lap_time_s is not None]

    return EvaluationSummary(
        num_episodes=n,
        lap_completion_rate=float(sum(1 for ep in episodes if ep.completed_lap) / n),
        crash_rate=float(sum(1 for ep in episodes if ep.crashed) / n),
        stall_rate=float(sum(1 for ep in episodes if ep.stalled) / n),
        mean_reward=float(np.mean(rewards)),
        std_reward=float(np.std(rewards)),
        mean_lap_time_s=float(np.mean(lap_times)) if lap_times else None,
        best_lap_time_s=float(min(lap_times)) if lap_times else None,
        mean_avg_speed_mps=float(np.mean([ep.avg_speed_mps for ep in episodes])),
        mean_max_speed_mps=float(np.mean([ep.max_speed_mps for ep in episodes])),
        mean_off_track_rate=float(np.mean([ep.off_track_rate for ep in episodes])),
        mean_abs_steer_delta=float(np.mean([ep.mean_abs_steer_delta for ep in episodes])),
        episodes=tuple(episodes),
    )


def evaluate_policy(
    env: RacingEnv,
    policy: PolicyProtocol,
    *,
    num_episodes: int = 5,
    base_seed: int = 42,
    reset_options: dict[str, Any] | None = None,
    deterministic: bool = True,
) -> EvaluationSummary:
    """Evaluate a policy over ``num_episodes`` independent seeds and return metrics."""
    if num_episodes < 1:
        raise ValueError(f"num_episodes must be at least 1, got {num_episodes}.")

    episodes = [
        run_episode(
            env,
            policy,
            episode_index=i,
            seed=base_seed + i,
            reset_options=reset_options,
            deterministic=deterministic,
        )
        for i in range(num_episodes)
    ]
    return summarize_episodes(episodes)
