"""Gymnasium environment wrapper for the 2D Autonomous Racing simulator."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from environment.physics import KinematicBicyclePhysics
from environment.track import Track, TrackProjection
from environment.vehicle import ControlInput, Vehicle, VehicleParams


@dataclass(frozen=True)
class EnvConfig:
    """Configuration for RacingEnv episode rules, observations, and reward shaping."""

    dt: float = 0.02
    max_episode_steps: int = 2500         # 50 seconds at 50 Hz
    target_laps: int = 1
    runoff_margin: float = 2.0            # Meters past track edge before barrier crash
    lookahead_distances: tuple[float, float, float] = (10.0, 25.0, 50.0)
    yaw_rate_norm_scale: float = 2.5

    # Stall detection (prevents sitting still forever)
    stall_grace_steps: int = 50
    min_moving_speed: float = 0.5
    max_stall_steps: int = 100

    # Reward weights
    progress_weight: float = 1.0          # +1.0 per meter moved forward along centerline
    lateral_penalty_weight: float = 0.05  # Small centerline alignment incentive
    off_track_penalty: float = 1.0        # Per-step penalty while on grass runoff
    steer_smoothness_weight: float = 0.1  # Penalizes rapid steering oscillations
    pedal_conflict_weight: float = 0.2    # Penalizes pressing throttle and brake together
    step_time_penalty: float = 0.05       # Small living cost discouraging creeping slowly
    crash_penalty: float = 15.0           # Terminal penalty for hitting track barrier
    stall_penalty: float = 5.0            # Terminal penalty for stalling
    lap_completion_bonus: float = 50.0    # Terminal bonus for completing target_laps


class RacingEnv(gym.Env):
    """Gymnasium environment wrapping Track, Vehicle, and KinematicBicyclePhysics.

    Action space (Box, shape=(3,), float32):
        - ``action[0]``: steering in ``[-1.0, +1.0]`` (-1 full right, +1 full left)
        - ``action[1]``: throttle in ``[0.0, 1.0]``
        - ``action[2]``: brake in ``[0.0, 1.0]``

    Observation space (Box, shape=(9,), float32):
        0. ``lateral_offset_norm``: ``lateral_offset / half_width`` clipped to ``[-1.5, 1.5]``
        1. ``heading_error_norm``: ``heading_error / pi`` in ``[-1.0, 1.0]``
        2. ``speed_norm``: ``speed / max_speed`` in ``[0.0, 1.0]``
        3. ``steer_norm``: ``steer_angle / max_steer_angle`` in ``[-1.0, 1.0]``
        4. ``yaw_rate_norm``: ``yaw_rate / yaw_rate_norm_scale`` clipped to ``[-1.0, 1.0]``
        5. ``progress``: lap progress ``s / total_length`` in ``[0.0, 1.0]``
        6. ``lookahead_near``: road heading error 10 m ahead / pi in ``[-1.0, 1.0]``
        7. ``lookahead_mid``: road heading error 25 m ahead / pi in ``[-1.0, 1.0]``
        8. ``lookahead_far``: road heading error 50 m ahead / pi in ``[-1.0, 1.0]``
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    OBSERVATION_LABELS: tuple[str, ...] = (
        "lateral_offset_norm",
        "heading_error_norm",
        "speed_norm",
        "steer_norm",
        "yaw_rate_norm",
        "progress",
        "lookahead_near",
        "lookahead_mid",
        "lookahead_far",
    )

    def __init__(
        self,
        track: Track | None = None,
        vehicle_params: VehicleParams | None = None,
        config: EnvConfig | None = None,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"Unsupported render_mode '{render_mode}'. "
                f"Expected one of {self.metadata['render_modes']} or None."
            )

        self.track: Track = track or Track.create_default_circuit()
        self.config: EnvConfig = config or EnvConfig()
        self.vehicle: Vehicle = Vehicle(params=vehicle_params or VehicleParams())
        self.physics: KinematicBicyclePhysics = KinematicBicyclePhysics(dt=self.config.dt)
        self.render_mode: str | None = render_mode
        self._renderer: Any = None

        self.action_space = spaces.Box(
            low=np.array([-1.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        obs_low = np.array([-1.5, -1.0, 0.0, -1.0, -1.0, 0.0, -1.0, -1.0, -1.0], dtype=np.float32)
        obs_high = np.array([1.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        self.observation_space = spaces.Box(low=obs_low, high=obs_high, dtype=np.float32)

        # Episode tracking state (initialized properly in reset()).
        self._step_count: int = 0
        self._laps_completed: int = 0
        self._accumulated_s: float = 0.0
        self._prev_s: float = 0.0
        self._prev_steering: float = 0.0
        self._stall_steps: int = 0
        self._last_projection: TrackProjection = self.track.project_point(*self.track.start_pose())

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset the vehicle and episode counters, returning (observation, info)."""
        super().reset(seed=seed)

        x0, y0, h0 = self.track.start_pose()
        start_speed = 0.0

        # Optional controlled start-pose perturbations for robustness evaluation.
        if options:
            lat_jitter = float(options.get("lateral_jitter", 0.0))
            heading_jitter = float(options.get("heading_jitter", 0.0))
            if lat_jitter > 0.0:
                offset = float(self.np_random.uniform(-lat_jitter, lat_jitter))
                # Left normal of start heading h0 is (-sin(h0), cos(h0)).
                x0 += -math.sin(h0) * offset
                y0 += math.cos(h0) * offset
            if heading_jitter > 0.0:
                h0 += float(self.np_random.uniform(-heading_jitter, heading_jitter))
            start_speed = float(options.get("start_speed", 0.0))

        self.vehicle.reset(x=x0, y=y0, heading=h0, speed=start_speed)
        self._last_projection = self.track.project_point(
            self.vehicle.state.x, self.vehicle.state.y, self.vehicle.state.heading
        )

        self._step_count = 0
        self._laps_completed = 0
        self._accumulated_s = 0.0
        self._prev_s = self._last_projection.s
        self._prev_steering = 0.0
        self._stall_steps = 0

        if self.render_mode == "human":
            self.render()

        obs = self._build_observation(self._last_projection)
        info = self._build_info(
            projection=self._last_projection,
            delta_s=0.0,
            is_crashed=False,
            is_stalled=False,
            reward_components={},
        )
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Apply one control action, advance physics, and compute reward & status."""
        clipped_action = np.clip(
            np.asarray(action, dtype=np.float32),
            self.action_space.low,
            self.action_space.high,
        )
        steering = float(clipped_action[0])
        throttle = float(clipped_action[1])
        brake = float(clipped_action[2])

        self.physics.step(
            self.vehicle,
            ControlInput(steering=steering, throttle=throttle, brake=brake),
        )
        self._step_count += 1

        proj = self.track.project_point(
            self.vehicle.state.x, self.vehicle.state.y, self.vehicle.state.heading
        )
        self._last_projection = proj

        delta_s = self.track.progress_delta(self._prev_s, proj.s)
        self._accumulated_s += delta_s
        self._prev_s = proj.s

        # Count completed laps strictly by cumulative forward distance traveled.
        while self._accumulated_s >= (self._laps_completed + 1) * self.track.total_length:
            self._laps_completed += 1

        # Track stall counter after initial launch grace period.
        if (
            self._step_count > self.config.stall_grace_steps
            and self.vehicle.state.speed < self.config.min_moving_speed
        ):
            self._stall_steps += 1
        else:
            self._stall_steps = 0

        reward, terminated, truncated, is_crashed, is_stalled, reward_components = (
            self._compute_reward_and_done(
                proj=proj,
                delta_s=delta_s,
                steering=steering,
                throttle=throttle,
                brake=brake,
            )
        )
        self._prev_steering = steering

        if self.render_mode == "human":
            self.render()

        obs = self._build_observation(proj)
        info = self._build_info(
            projection=proj,
            delta_s=delta_s,
            is_crashed=is_crashed,
            is_stalled=is_stalled,
            reward_components=reward_components,
        )
        return obs, reward, terminated, truncated, info

    def _compute_reward_and_done(
        self,
        *,
        proj: TrackProjection,
        delta_s: float,
        steering: float,
        throttle: float,
        brake: float,
    ) -> tuple[float, bool, bool, bool, bool, dict[str, float]]:
        """Compute shaped reward components and episode termination/truncation flags."""
        cfg = self.config

        # Do not reward forward progress if the car is cutting off-track.
        effective_delta_s = delta_s if proj.is_on_track else min(0.0, delta_s)
        progress_rew = cfg.progress_weight * effective_delta_s

        lat_ratio = abs(proj.lateral_offset) / self.track.half_width
        lateral_pen = -cfg.lateral_penalty_weight * min(lat_ratio, 1.5)
        off_track_pen = -cfg.off_track_penalty if not proj.is_on_track else 0.0

        steer_diff = steering - self._prev_steering
        smoothness_pen = (
            -cfg.steer_smoothness_weight * (steer_diff * steer_diff)
            - cfg.pedal_conflict_weight * (throttle * brake)
        )
        time_pen = -cfg.step_time_penalty

        is_crashed = abs(proj.lateral_offset) > (self.track.half_width + cfg.runoff_margin)
        is_stalled = self._stall_steps >= cfg.max_stall_steps
        finished_laps = self._laps_completed >= cfg.target_laps

        event_rew = 0.0
        terminated = False
        if is_crashed:
            event_rew = -cfg.crash_penalty
            terminated = True
        elif is_stalled:
            event_rew = -cfg.stall_penalty
            terminated = True
        elif finished_laps:
            event_rew = cfg.lap_completion_bonus
            terminated = True

        truncated = (not terminated) and (self._step_count >= cfg.max_episode_steps)

        total_reward = (
            progress_rew
            + lateral_pen
            + off_track_pen
            + smoothness_pen
            + time_pen
            + event_rew
        )
        components = {
            "progress": float(progress_rew),
            "lateral": float(lateral_pen),
            "off_track": float(off_track_pen),
            "smoothness": float(smoothness_pen),
            "time": float(time_pen),
            "event": float(event_rew),
        }
        return float(total_reward), terminated, truncated, is_crashed, is_stalled, components

    def _build_observation(self, proj: TrackProjection) -> np.ndarray:
        """Assemble the 9-element normalized float32 observation vector."""
        state = self.vehicle.state
        params = self.vehicle.params
        cfg = self.config

        lateral_norm = float(np.clip(proj.lateral_offset / self.track.half_width, -1.5, 1.5))
        heading_err_norm = float(proj.heading_error / math.pi)
        speed_norm = float(np.clip(state.speed / params.max_speed, 0.0, 1.0))
        steer_norm = float(np.clip(state.steer_angle / params.max_steer_angle, -1.0, 1.0))
        yaw_rate_norm = float(np.clip(state.yaw_rate / cfg.yaw_rate_norm_scale, -1.0, 1.0))
        progress = float(np.clip(proj.progress, 0.0, 1.0))

        lookahead_errs = self.track.lookahead_heading_errors(
            s=proj.s,
            vehicle_heading=state.heading,
            distances=cfg.lookahead_distances,
        )
        lookahead_norms = [float(np.clip(err / math.pi, -1.0, 1.0)) for err in lookahead_errs]

        obs = np.array(
            [
                lateral_norm,
                heading_err_norm,
                speed_norm,
                steer_norm,
                yaw_rate_norm,
                progress,
                *lookahead_norms,
            ],
            dtype=np.float32,
        )
        return obs

    def _build_info(
        self,
        *,
        projection: TrackProjection,
        delta_s: float,
        is_crashed: bool,
        is_stalled: bool,
        reward_components: dict[str, float],
    ) -> dict[str, Any]:
        """Return rich step telemetry for logging, baseline logic, and evaluation."""
        return {
            "step_count": self._step_count,
            "elapsed_time": self._step_count * self.config.dt,
            "speed": self.vehicle.state.speed,
            "steer_angle": self.vehicle.state.steer_angle,
            "yaw_rate": self.vehicle.state.yaw_rate,
            "s": projection.s,
            "progress": projection.progress,
            "accumulated_distance": self._accumulated_s,
            "delta_s": delta_s,
            "lateral_offset": projection.lateral_offset,
            "heading_error": projection.heading_error,
            "is_on_track": projection.is_on_track,
            "is_crashed": is_crashed,
            "is_stalled": is_stalled,
            "laps_completed": self._laps_completed,
            "reward_components": reward_components,
        }

    def render(self) -> np.ndarray | None:
        """Render the current environment state according to ``self.render_mode``."""
        if self.render_mode is None:
            return None

        if self._renderer is None:
            from visualization.renderer import PygameRenderer

            self._renderer = PygameRenderer(
                track=self.track,
                headless=(self.render_mode == "rgb_array"),
            )

        self._renderer.render(
            state=self.vehicle.state,
            params=self.vehicle.params,
            projection=self._last_projection,
            lap=self._laps_completed + 1,
        )
        if self.render_mode == "rgb_array":
            return self._renderer.get_frame_rgb()
        return None

    def close(self) -> None:
        """Release rendering resources if initialized."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
