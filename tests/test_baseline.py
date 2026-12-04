"""Tests for Phase 4 baseline controller and shared evaluation metrics."""

from __future__ import annotations

import numpy as np
import pytest

from controllers.baseline_controller import BaselineController
from environment.racing_env import RacingEnv
from environment.track import Track
from evaluation.metrics import evaluate_policy


def test_baseline_action_bounds_and_steering_direction() -> None:
    """BaselineController should steer back toward centerline and respect action bounds."""
    controller = BaselineController()

    # Drifted left (+0.8) and pointed left (+0.2) -> must steer right (< 0).
    obs_left = np.array([0.8, 0.2, 0.4, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0], dtype=np.float32)
    act_left, _ = controller.predict(obs_left)
    assert act_left.shape == (3,)
    assert act_left[0] < 0.0
    assert 0.0 <= act_left[1] <= 1.0
    assert 0.0 <= act_left[2] <= 1.0

    # Straight aligned at low speed -> near-zero steering and positive throttle.
    obs_straight = np.array([0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    act_straight, _ = controller.predict(obs_straight)
    assert act_straight[0] == pytest.approx(0.0, abs=1e-6)
    assert act_straight[1] > 0.5
    assert act_straight[2] == 0.0


def test_baseline_brakes_when_approaching_sharp_corner_at_high_speed() -> None:
    """Approaching a sharp upcoming corner at top speed should trigger braking."""
    controller = BaselineController()
    obs_corner = np.array([0.0, 0.0, 0.95, 0.0, 0.0, 0.2, 0.35, 0.4, 0.3], dtype=np.float32)
    action = controller.act(obs_corner)

    assert action[1] == 0.0
    assert action[2] > 0.0


def test_baseline_completes_laps_on_default_circuit_and_oval() -> None:
    """BaselineController should complete laps cleanly on both track layouts."""
    controller = BaselineController()

    for track in (Track.create_default_circuit(), Track.create_oval()):
        env = RacingEnv(track=track)
        try:
            summary = evaluate_policy(
                env,
                controller,
                num_episodes=3,
                base_seed=42,
                reset_options={"lateral_jitter": 1.5, "heading_jitter": 0.1},
            )
        finally:
            env.close()

        assert summary.lap_completion_rate == pytest.approx(1.0)
        assert summary.crash_rate == pytest.approx(0.0)
        assert summary.mean_lap_time_s is not None
        assert summary.mean_lap_time_s > 0.0
        assert summary.mean_off_track_rate < 0.05
        assert summary.mean_reward > 0.0


def test_evaluate_policy_rejects_invalid_episode_count() -> None:
    """evaluate_policy should validate num_episodes >= 1."""
    env = RacingEnv()
    try:
        with pytest.raises(ValueError, match="num_episodes"):
            evaluate_policy(env, BaselineController(), num_episodes=0)
    finally:
        env.close()
