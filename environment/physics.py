"""Fixed-timestep kinematic bicycle physics model."""

from __future__ import annotations

import math

from environment.vehicle import ControlInput, Vehicle, VehicleState


def wrap_angle(angle: float) -> float:
    """Wrap any angle in radians into the principal range [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


class KinematicBicyclePhysics:
    """Advances a Vehicle using the 2D kinematic bicycle model.

    With wheelbase L, rear-to-CG distance lr, speed v, heading psi, and
    front steering angle delta:
        beta     = atan((lr / L) * tan(delta))      (body slip angle)
        dx / dt  = v * cos(psi + beta)
        dy / dt  = v * sin(psi + beta)
        dpsi/dt  = (v / lr) * sin(beta)
        dv / dt  = throttle * a_max - brake * d_max - c_roll * v - c_aero * v^2
    """

    def __init__(self, dt: float = 0.02) -> None:
        if dt <= 0.0 or dt > 1.0:
            raise ValueError(f"Simulation timestep dt must be in (0, 1.0], got {dt}.")
        self.dt: float = float(dt)

    def step(self, vehicle: Vehicle, control: ControlInput) -> VehicleState:
        """Advance ``vehicle.state`` forward by one fixed timestep ``self.dt``."""
        cmd = control.clamped()
        p = vehicle.params
        s = vehicle.state

        # Map normalized steering [-1, 1] -> physical front wheel angle [-delta_max, +delta_max].
        steer_angle = cmd.steering * p.max_steer_angle

        # Longitudinal acceleration from throttle, braking, and passive drag.
        drive_accel = cmd.throttle * p.max_accel
        brake_decel = cmd.brake * p.max_brake_decel
        drag_decel = p.rolling_drag * s.speed + p.aero_drag * (s.speed * s.speed)
        net_accel = drive_accel - brake_decel - drag_decel

        next_speed = s.speed + net_accel * self.dt
        next_speed = max(p.min_speed, min(p.max_speed, next_speed))

        # Use trapezoidal average speed over the step for smoother position integration.
        avg_speed = 0.5 * (s.speed + next_speed)

        # Kinematic bicycle slip angle and yaw rate.
        beta = math.atan((p.lr / p.wheelbase) * math.tan(steer_angle))
        yaw_rate = (avg_speed / p.lr) * math.sin(beta)

        # Midpoint heading over the timestep improves cornering accuracy.
        mid_heading = s.heading + 0.5 * yaw_rate * self.dt
        dx = avg_speed * math.cos(mid_heading + beta) * self.dt
        dy = avg_speed * math.sin(mid_heading + beta) * self.dt
        next_heading = wrap_angle(s.heading + yaw_rate * self.dt)

        vehicle.state = VehicleState(
            x=s.x + dx,
            y=s.y + dy,
            heading=next_heading,
            speed=next_speed,
            steer_angle=steer_angle,
            yaw_rate=yaw_rate,
        )
        return vehicle.state
