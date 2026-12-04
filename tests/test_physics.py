"""Unit tests for kinematic bicycle physics, track boundaries, and rendering."""

from __future__ import annotations

import math

import numpy as np
import pytest

from environment.physics import KinematicBicyclePhysics, wrap_angle
from environment.track import Track
from environment.vehicle import ControlInput, Vehicle
from visualization.renderer import PygameRenderer, RenderConfig


def test_straight_line_acceleration_moves_along_heading() -> None:
    """Full throttle with zero steering should accelerate purely along +X when heading=0."""
    vehicle = Vehicle()
    vehicle.reset(x=0.0, y=0.0, heading=0.0, speed=0.0)
    physics = KinematicBicyclePhysics(dt=0.02)

    speeds = []
    for _ in range(50):  # 1.0 second
        state = physics.step(vehicle, ControlInput(steering=0.0, throttle=1.0, brake=0.0))
        speeds.append(state.speed)

    assert speeds[-1] > speeds[0] > 0.0
    assert vehicle.state.x > 0.0
    assert vehicle.state.y == pytest.approx(0.0, abs=1e-9)
    assert vehicle.state.heading == pytest.approx(0.0, abs=1e-9)
    assert vehicle.state.yaw_rate == pytest.approx(0.0, abs=1e-9)


def test_braking_slows_vehicle_and_stops_at_zero() -> None:
    """Applying full brake should reduce speed monotonically without reversing."""
    vehicle = Vehicle()
    vehicle.reset(x=0.0, y=0.0, heading=0.0, speed=20.0)
    physics = KinematicBicyclePhysics(dt=0.02)

    prev_speed = vehicle.state.speed
    for _ in range(150):  # 3.0 seconds
        state = physics.step(vehicle, ControlInput(steering=0.0, throttle=0.0, brake=1.0))
        assert state.speed <= prev_speed
        prev_speed = state.speed

    assert vehicle.state.speed == pytest.approx(0.0, abs=1e-9)
    assert vehicle.state.x > 0.0


def test_coasting_loses_speed_from_drag() -> None:
    """With zero throttle and zero brake, passive drag should slow the vehicle."""
    vehicle = Vehicle()
    vehicle.reset(x=0.0, y=0.0, heading=0.0, speed=25.0)
    physics = KinematicBicyclePhysics(dt=0.02)

    for _ in range(50):
        physics.step(vehicle, ControlInput(steering=0.0, throttle=0.0, brake=0.0))

    assert 0.0 < vehicle.state.speed < 25.0


def test_zero_speed_steering_does_not_rotate_vehicle() -> None:
    """A stationary car cannot turn in place even at full steering lock."""
    vehicle = Vehicle()
    vehicle.reset(x=5.0, y=5.0, heading=0.3, speed=0.0)
    physics = KinematicBicyclePhysics(dt=0.02)

    state = physics.step(vehicle, ControlInput(steering=1.0, throttle=0.0, brake=0.0))

    assert state.yaw_rate == pytest.approx(0.0, abs=1e-9)
    assert state.heading == pytest.approx(0.3, abs=1e-9)
    assert state.x == pytest.approx(5.0, abs=1e-9)
    assert state.y == pytest.approx(5.0, abs=1e-9)


def test_left_and_right_steering_produce_opposite_turns() -> None:
    """Positive steering turns left (+heading, +y); negative turns right (-heading, -y)."""
    physics = KinematicBicyclePhysics(dt=0.02)

    left_car = Vehicle()
    left_car.reset(x=0.0, y=0.0, heading=0.0, speed=15.0)
    right_car = Vehicle()
    right_car.reset(x=0.0, y=0.0, heading=0.0, speed=15.0)

    for _ in range(25):  # 0.5 s
        physics.step(left_car, ControlInput(steering=1.0, throttle=0.2, brake=0.0))
        physics.step(right_car, ControlInput(steering=-1.0, throttle=0.2, brake=0.0))

    assert left_car.state.yaw_rate > 0.0
    assert left_car.state.heading > 0.0
    assert left_car.state.y > 0.0

    assert right_car.state.yaw_rate < 0.0
    assert right_car.state.heading < 0.0
    assert right_car.state.y < 0.0
    assert left_car.state.heading == pytest.approx(-right_car.state.heading, abs=1e-9)


def test_turning_yaw_rate_matches_bicycle_kinematics() -> None:
    """Yaw rate at constant speed should match (v / lr) * sin(atan((lr / L) * tan(delta)))."""
    vehicle = Vehicle()
    vehicle.reset(x=0.0, y=0.0, heading=0.0, speed=10.0)
    physics = KinematicBicyclePhysics(dt=0.02)

    steering = 0.5
    state = physics.step(vehicle, ControlInput(steering=steering, throttle=0.0, brake=0.0))

    p = vehicle.params
    delta = steering * p.max_steer_angle
    expected_beta = math.atan((p.lr / p.wheelbase) * math.tan(delta))
    avg_speed = 0.5 * (10.0 + state.speed)
    expected_yaw_rate = (avg_speed / p.lr) * math.sin(expected_beta)

    assert state.steer_angle == pytest.approx(delta)
    assert state.yaw_rate == pytest.approx(expected_yaw_rate, rel=1e-6)


def test_track_projection_lateral_offset_and_boundaries() -> None:
    """Track projection should accurately measure centerline offset, heading error, and off-track."""
    track = Track.create_default_circuit(width=12.0)
    x0, y0, h0 = track.start_pose()

    # On the main straight around (0, 0) heading East (+X): +Y is left of centerline.
    on_left = track.project_point(x0 + 5.0, y0 + 3.0, heading=h0 + 0.25)
    assert on_left.lateral_offset == pytest.approx(3.0, abs=0.05)
    assert on_left.heading_error == pytest.approx(0.25, abs=0.02)
    assert on_left.is_on_track is True

    # 7.0 m to the right exceeds half_width = 6.0 m -> off track.
    off_right = track.project_point(x0 + 5.0, y0 - 7.0, heading=h0)
    assert off_right.lateral_offset == pytest.approx(-7.0, abs=0.05)
    assert off_right.is_on_track is False


def test_track_progress_delta_wraps_cleanly_at_start_finish() -> None:
    """Crossing s = total_length -> 0 forward should yield a positive delta."""
    track = Track.create_oval()
    total = track.total_length

    forward_delta = track.progress_delta(prev_s=total - 2.0, curr_s=3.5)
    backward_delta = track.progress_delta(prev_s=3.5, curr_s=total - 2.0)

    assert forward_delta == pytest.approx(5.5, abs=1e-6)
    assert backward_delta == pytest.approx(-5.5, abs=1e-6)
    assert wrap_angle(3.0 * math.pi) == pytest.approx(math.pi, abs=1e-6)


def test_headless_pygame_renderer_outputs_rgb_frame() -> None:
    """PygameRenderer should render frames offscreen without touching physics."""
    track = Track.create_default_circuit()
    vehicle = Vehicle()
    x0, y0, h0 = track.start_pose()
    vehicle.reset(x=x0, y=y0, heading=h0, speed=12.0)
    proj = track.project_point(x0, y0, h0)

    cfg = RenderConfig(width=640, height=480)
    renderer = PygameRenderer(track=track, config=cfg, headless=True)
    try:
        renderer.render(state=vehicle.state, params=vehicle.params, projection=proj, lap=1)
        frame = renderer.get_frame_rgb()
        assert frame.shape == (480, 640, 3)
        assert frame.dtype == np.uint8
        assert int(frame.max()) > 0
    finally:
        renderer.close()
