"""Vehicle parameters, state representation, and normalized control inputs."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class VehicleParams:
    """Physical and control limits for the simulated 2D race car."""

    wheelbase: float = 2.6        # Distance between front and rear axles (m)
    lr: float = 1.3               # Distance from rear axle to center of gravity (m)
    length: float = 4.2           # Body length for rendering / geometry (m)
    width: float = 2.0            # Body width for rendering / geometry (m)
    max_steer_angle: float = 0.55 # Maximum front-wheel steering angle (rad, ~31.5 deg)
    max_speed: float = 35.0       # Top speed (m/s, 126 km/h)
    min_speed: float = 0.0        # Forward-only minimum speed (m/s)
    max_accel: float = 8.0        # Peak throttle acceleration (m/s^2)
    max_brake_decel: float = 12.0 # Peak braking deceleration (m/s^2)
    rolling_drag: float = 0.03    # Linear rolling resistance coefficient (1/s)
    aero_drag: float = 0.0025     # Quadratic aerodynamic drag coefficient (1/m)

    def __post_init__(self) -> None:
        if self.wheelbase <= 0.0:
            raise ValueError("wheelbase must be positive.")
        if not (0.0 < self.lr < self.wheelbase):
            raise ValueError("lr must lie strictly between 0 and wheelbase.")
        if self.max_steer_angle <= 0.0:
            raise ValueError("max_steer_angle must be positive.")
        if self.max_speed <= self.min_speed:
            raise ValueError("max_speed must exceed min_speed.")


@dataclass
class VehicleState:
    """Instantaneous kinematic state of the vehicle in world coordinates."""

    x: float = 0.0
    y: float = 0.0
    heading: float = 0.0     # Yaw angle psi in radians, [-pi, pi]
    speed: float = 0.0       # Forward speed along body velocity direction (m/s)
    steer_angle: float = 0.0 # Current front wheel angle delta (rad)
    yaw_rate: float = 0.0    # Angular velocity d(psi)/dt (rad/s)


@dataclass(frozen=True)
class ControlInput:
    """Normalized driver commands clamped to valid actuator ranges."""

    steering: float = 0.0 # [-1.0, +1.0]: -1 full right, +1 full left
    throttle: float = 0.0 # [0.0, 1.0]
    brake: float = 0.0    # [0.0, 1.0]

    def clamped(self) -> "ControlInput":
        """Return a copy with all inputs clamped to their valid intervals."""
        return ControlInput(
            steering=max(-1.0, min(1.0, float(self.steering))),
            throttle=max(0.0, min(1.0, float(self.throttle))),
            brake=max(0.0, min(1.0, float(self.brake))),
        )


@dataclass
class Vehicle:
    """Mutable vehicle entity pairing fixed physical parameters with current state."""

    params: VehicleParams = field(default_factory=VehicleParams)
    state: VehicleState = field(default_factory=VehicleState)

    def reset(
        self,
        x: float = 0.0,
        y: float = 0.0,
        heading: float = 0.0,
        speed: float = 0.0,
    ) -> VehicleState:
        """Reset the vehicle to a clean pose and zero steering/yaw rate."""
        self.state = VehicleState(
            x=float(x),
            y=float(y),
            heading=float(heading),
            speed=max(self.params.min_speed, min(self.params.max_speed, float(speed))),
            steer_angle=0.0,
            yaw_rate=0.0,
        )
        return self.state
