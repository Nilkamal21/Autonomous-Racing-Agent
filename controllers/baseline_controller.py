"""Rule-based baseline racing controller using RacingEnv observations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class BaselineConfig:
    """Tunable gains for the rule-based steering and corner-speed controller."""

    # Steering feedback gains on normalized observation features
    k_lateral: float = 0.85
    k_heading: float = 1.80
    k_lookahead_near: float = 1.25
    k_lookahead_mid: float = 0.45

    # Speed regulation in normalized speed units (fraction of max_speed)
    max_cruise_speed_norm: float = 0.72
    min_corner_speed_norm: float = 0.28
    corner_slowdown_gain: float = 1.65
    throttle_gain: float = 3.0
    brake_gain: float = 2.5
    speed_deadband: float = 0.03


class BaselineController:
    """Deterministic PD + lookahead rule-based driver for RacingEnv.

    Uses only the 9-element observation vector from ``RacingEnv`` so it has the
    exact same perceptual information as the PPO agent. Exposes both ``act(obs)``
    and an SB3-compatible ``predict(obs, deterministic=True)`` method.
    """

    def __init__(self, config: BaselineConfig | None = None) -> None:
        self.config: BaselineConfig = config or BaselineConfig()

    def act(self, observation: np.ndarray) -> np.ndarray:
        """Compute continuous [steering, throttle, brake] action from an observation."""
        obs = np.asarray(observation, dtype=np.float32)
        if obs.shape != (9,):
            raise ValueError(f"Expected observation shape (9,), got {obs.shape}.")

        cfg = self.config
        lateral_norm = float(obs[0])
        heading_err_norm = float(obs[1])
        speed_norm = float(obs[2])
        lookahead_near = float(obs[6])
        lookahead_mid = float(obs[7])
        lookahead_far = float(obs[8])

        # Steer back toward centerline, align heading, and turn into upcoming bends.
        raw_steer = (
            -cfg.k_lateral * lateral_norm
            - cfg.k_heading * heading_err_norm
            + cfg.k_lookahead_near * lookahead_near
            + cfg.k_lookahead_mid * lookahead_mid
        )
        steering = float(np.clip(raw_steer, -1.0, 1.0))

        # Reduce target speed proportionally to upcoming road curvature and alignment error.
        corner_severity = max(
            abs(lookahead_near),
            0.85 * abs(lookahead_mid),
            0.70 * abs(lookahead_far),
            abs(heading_err_norm),
        )
        target_speed_norm = float(
            np.clip(
                cfg.max_cruise_speed_norm - cfg.corner_slowdown_gain * corner_severity,
                cfg.min_corner_speed_norm,
                cfg.max_cruise_speed_norm,
            )
        )

        speed_error = target_speed_norm - speed_norm
        if speed_error > 0.0:
            throttle = float(np.clip(cfg.throttle_gain * speed_error, 0.0, 1.0))
            brake = 0.0
        elif speed_error < -cfg.speed_deadband:
            throttle = 0.0
            brake = float(np.clip(cfg.brake_gain * (-speed_error), 0.0, 1.0))
        else:
            throttle = 0.0
            brake = 0.0

        return np.array([steering, throttle, brake], dtype=np.float32)

    def predict(
        self,
        observation: np.ndarray,
        state: Any = None,
        episode_start: np.ndarray | None = None,
        deterministic: bool = True,
    ) -> tuple[np.ndarray, Any]:
        """SB3-compatible prediction interface returning ``(action, state)``."""
        del state, episode_start, deterministic
        return self.act(observation), None


class HybridVisionController:
    """Closed-loop controller driven strictly by onboard telemetry + OpenCV vision.

    Consumes the 8-element vector from ``HybridObservationBuilder``:
        [speed_norm, steer_norm, yaw_rate_norm,
         vis_lateral_offset, vis_heading_error,
         vis_lookahead_mid, vis_lookahead_far, vis_confidence]
    Zero ground-truth track coordinates are used.
    """

    def __init__(
        self,
        *,
        k_lateral: float = 0.85,
        k_heading: float = 0.85,
        k_lookahead_mid: float = 0.75,
        k_lookahead_far: float = 0.35,
        max_cruise_speed_norm: float = 0.62,
        min_corner_speed_norm: float = 0.25,
        corner_slowdown_gain: float = 0.90,
    ) -> None:
        self.k_lateral = k_lateral
        self.k_heading = k_heading
        self.k_lookahead_mid = k_lookahead_mid
        self.k_lookahead_far = k_lookahead_far
        self.max_cruise_speed_norm = max_cruise_speed_norm
        self.min_corner_speed_norm = min_corner_speed_norm
        self.corner_slowdown_gain = corner_slowdown_gain

    def act(self, hybrid_vector: np.ndarray) -> np.ndarray:
        """Compute [steering, throttle, brake] from 8-D hybrid telemetry + vision."""
        vec = np.asarray(hybrid_vector, dtype=np.float32)
        if vec.shape != (8,):
            raise ValueError(f"Expected hybrid vector shape (8,), got {vec.shape}.")

        speed_norm = float(vec[0])
        vis_lat = float(vec[3])
        vis_head = float(vec[4])
        vis_mid = float(vec[5])
        vis_far = float(vec[6])
        vis_conf = float(vec[7])

        raw_steer = (
            -self.k_lateral * vis_lat
            - self.k_heading * vis_head
            + self.k_lookahead_mid * vis_mid
            + self.k_lookahead_far * vis_far
        )
        steering = float(np.clip(raw_steer, -1.0, 1.0))

        corner_severity = max(abs(vis_mid), 0.85 * abs(vis_far), abs(vis_head))
        conf_scale = 1.0 if vis_conf >= 0.34 else 0.5
        target_speed = float(
            np.clip(
                (self.max_cruise_speed_norm - self.corner_slowdown_gain * corner_severity)
                * conf_scale,
                self.min_corner_speed_norm,
                self.max_cruise_speed_norm,
            )
        )

        speed_err = target_speed - speed_norm
        if speed_err > 0.0:
            throttle = float(np.clip(3.0 * speed_err, 0.0, 1.0))
            brake = 0.0
        elif speed_err < -0.03:
            throttle = 0.0
            brake = float(np.clip(2.5 * (-speed_err), 0.0, 1.0))
        else:
            throttle = 0.0
            brake = 0.0

        return np.array([steering, throttle, brake], dtype=np.float32)

    def predict(
        self,
        hybrid_vector: np.ndarray,
        state: Any = None,
        episode_start: np.ndarray | None = None,
        deterministic: bool = True,
    ) -> tuple[np.ndarray, Any]:
        """SB3-compatible prediction interface returning ``(action, state)``."""
        del state, episode_start, deterministic
        return self.act(hybrid_vector), None
