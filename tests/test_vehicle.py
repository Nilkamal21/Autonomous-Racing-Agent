"""Unit tests for vehicle parameters, state reset, and control clamping."""

from __future__ import annotations

import pytest

from environment.vehicle import ControlInput, Vehicle, VehicleParams


def test_vehicle_params_reject_invalid_geometry_or_limits() -> None:
    """VehicleParams should validate physical constraints at construction time."""
    with pytest.raises(ValueError, match="wheelbase"):
        VehicleParams(wheelbase=0.0)

    with pytest.raises(ValueError, match="lr"):
        VehicleParams(wheelbase=2.6, lr=2.6)

    with pytest.raises(ValueError, match="max_steer_angle"):
        VehicleParams(max_steer_angle=-0.1)

    with pytest.raises(ValueError, match="max_speed"):
        VehicleParams(max_speed=0.0, min_speed=0.0)


def test_control_input_clamps_to_actuator_bounds() -> None:
    """Out-of-range driver commands should clamp cleanly into valid ranges."""
    raw = ControlInput(steering=2.5, throttle=-0.4, brake=1.8)
    clamped = raw.clamped()

    assert clamped.steering == 1.0
    assert clamped.throttle == 0.0
    assert clamped.brake == 1.0

    raw_neg = ControlInput(steering=-3.0, throttle=0.6, brake=0.2)
    clamped_neg = raw_neg.clamped()

    assert clamped_neg.steering == -1.0
    assert clamped_neg.throttle == pytest.approx(0.6)
    assert clamped_neg.brake == pytest.approx(0.2)


def test_vehicle_reset_sets_pose_clamps_speed_and_clears_steering() -> None:
    """Resetting a vehicle should set pose/speed and zero steering & yaw rate."""
    vehicle = Vehicle()
    vehicle.state.steer_angle = 0.4
    vehicle.state.yaw_rate = 1.2

    state = vehicle.reset(x=10.0, y=-5.0, heading=0.5, speed=100.0)

    assert state.x == pytest.approx(10.0)
    assert state.y == pytest.approx(-5.0)
    assert state.heading == pytest.approx(0.5)
    assert state.speed == pytest.approx(vehicle.params.max_speed)
    assert state.steer_angle == 0.0
    assert state.yaw_rate == 0.0
