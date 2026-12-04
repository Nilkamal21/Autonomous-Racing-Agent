"""Tests for Phase 3 Gymnasium integration: RacingEnv API, rewards, and check_env."""

from __future__ import annotations

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from environment.racing_env import EnvConfig, RacingEnv
from environment.track import Track


def test_gymnasium_check_env_passes_without_errors() -> None:
    """RacingEnv should pass Gymnasium's official environment checker."""
    env = RacingEnv()
    try:
        check_env(env, skip_render_check=True)
    finally:
        env.close()


def test_reset_and_step_return_valid_shapes_and_dtypes() -> None:
    """Observations and actions should match declared Box spaces and float32 dtypes."""
    env = RacingEnv()
    try:
        obs, info = env.reset(seed=42)
        assert obs.shape == (9,)
        assert obs.dtype == np.float32
        assert env.observation_space.contains(obs)
        assert info["step_count"] == 0
        assert info["is_on_track"] is True

        next_obs, reward, terminated, truncated, step_info = env.step(
            np.array([0.0, 1.0, 0.0], dtype=np.float32)
        )
        assert next_obs.shape == (9,)
        assert next_obs.dtype == np.float32
        assert env.observation_space.contains(next_obs)
        assert isinstance(reward, float)
        assert terminated is False
        assert truncated is False
        assert step_info["step_count"] == 1
    finally:
        env.close()


def test_forward_driving_earns_positive_progress_reward() -> None:
    """Driving straight down the track should yield positive progress and distance."""
    env = RacingEnv()
    try:
        env.reset(seed=42)
        total_progress_reward = 0.0
        for _ in range(30):
            _, _, terminated, truncated, info = env.step(
                np.array([0.0, 1.0, 0.0], dtype=np.float32)
            )
            assert not terminated and not truncated
            total_progress_reward += info["reward_components"]["progress"]

        assert info["accumulated_distance"] > 0.0
        assert total_progress_reward > 0.0
        assert info["is_on_track"] is True
    finally:
        env.close()


def test_off_track_penalty_and_barrier_crash_termination() -> None:
    """Steering off the road should trigger off-track penalties and then barrier crash."""
    env = RacingEnv()
    try:
        env.reset(seed=42)
        saw_off_track = False
        crashed = False

        for _ in range(250):
            _, _, terminated, _, info = env.step(
                np.array([1.0, 1.0, 0.0], dtype=np.float32)
            )
            if not info["is_on_track"]:
                saw_off_track = True
                assert info["reward_components"]["off_track"] < 0.0
                assert info["reward_components"]["progress"] <= 0.0
            if terminated:
                crashed = info["is_crashed"]
                assert info["reward_components"]["event"] == pytest.approx(
                    -env.config.crash_penalty
                )
                break

        assert saw_off_track is True
        assert crashed is True
    finally:
        env.close()


def test_stall_termination_prevents_standing_still() -> None:
    """Remaining stationary past grace + max_stall_steps should terminate the episode."""
    cfg = EnvConfig(stall_grace_steps=5, max_stall_steps=10)
    env = RacingEnv(config=cfg)
    try:
        env.reset(seed=42)
        terminated = False
        info = {}
        for _ in range(30):
            _, _, terminated, _, info = env.step(
                np.array([0.0, 0.0, 0.0], dtype=np.float32)
            )
            if terminated:
                break

        assert terminated is True
        assert info["is_stalled"] is True
        assert info["reward_components"]["event"] == pytest.approx(-cfg.stall_penalty)
    finally:
        env.close()


def test_truncation_at_max_episode_steps() -> None:
    """Reaching max_episode_steps without crashing or finishing should truncate."""
    cfg = EnvConfig(max_episode_steps=10)
    env = RacingEnv(config=cfg)
    try:
        env.reset(seed=42)
        for step_idx in range(10):
            _, _, terminated, truncated, _ = env.step(
                np.array([0.0, 1.0, 0.0], dtype=np.float32)
            )
            if step_idx < 9:
                assert not terminated and not truncated

        assert terminated is False
        assert truncated is True
    finally:
        env.close()


def test_completing_lap_terminates_with_lap_bonus() -> None:
    """Completing target_laps cleanly should terminate with the lap completion bonus."""
    short_oval = Track.create_oval(straight_length=20.0, radius=18.0, width=12.0)
    cfg = EnvConfig(target_laps=1, max_episode_steps=1500)
    env = RacingEnv(track=short_oval, config=cfg)
    try:
        obs, _ = env.reset(seed=42)
        terminated = False
        info = {}
        for _ in range(cfg.max_episode_steps):
            # Simple proportional guidance just to drive a clean test lap.
            lat_err = float(obs[0])
            head_err = float(obs[1])
            lookahead = float(obs[6])
            steer = float(np.clip(-0.8 * lat_err - 2.0 * head_err + 1.5 * lookahead, -1.0, 1.0))
            throttle = 0.55 if float(obs[2]) < 0.45 else 0.1
            obs, _, terminated, truncated, info = env.step(
                np.array([steer, throttle, 0.0], dtype=np.float32)
            )
            assert not truncated
            if terminated:
                break

        assert terminated is True
        assert info["laps_completed"] == 1
        assert info["reward_components"]["event"] == pytest.approx(cfg.lap_completion_bonus)
    finally:
        env.close()


def test_rgb_array_render_returns_valid_frame() -> None:
    """RacingEnv(render_mode='rgb_array') should render RGB uint8 frames."""
    env = RacingEnv(render_mode="rgb_array")
    try:
        env.reset(seed=42)
        frame = env.render()
        assert isinstance(frame, np.ndarray)
        assert frame.shape == (720, 1000, 3)
        assert frame.dtype == np.uint8
    finally:
        env.close()
