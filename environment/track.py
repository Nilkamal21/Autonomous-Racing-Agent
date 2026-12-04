"""Closed racing circuit geometry, boundaries, projection, and lap progress."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


def _wrap_angle(angle: float) -> float:
    """Wrap an angle in radians to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


@dataclass(frozen=True)
class TrackProjection:
    """Track-relative coordinates of a vehicle pose projected onto the centerline."""

    s: float
    progress: float
    lateral_offset: float
    heading_error: float
    track_heading: float
    closest_x: float
    closest_y: float
    is_on_track: bool


class Track:
    """Closed 2D racing track defined by a centerline polyline and constant width.

    Conventions:
    - World coordinates are in meters (+X right/east, +Y up/north).
    - Positive ``lateral_offset`` means to the left of the track direction.
    - ``heading_error = wrap_angle(vehicle_heading - track_heading)``.
    """

    def __init__(
        self,
        centerline_points: Sequence[tuple[float, float]] | np.ndarray,
        width: float = 12.0,
        name: str = "circuit",
    ) -> None:
        if width <= 0.0:
            raise ValueError(f"Track width must be positive, got {width}.")

        pts = np.asarray(centerline_points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 3:
            raise ValueError("Track requires at least 3 (x, y) centerline points.")

        # Remove consecutive duplicate points (including closing duplicate if supplied).
        if np.allclose(pts[0], pts[-1]):
            pts = pts[:-1]
        if pts.shape[0] < 3:
            raise ValueError("Track requires at least 3 distinct centerline points.")

        self.name: str = name
        self.width: float = float(width)
        self.half_width: float = 0.5 * self.width
        self.centerline: np.ndarray = pts  # shape (N, 2)
        self.num_points: int = pts.shape[0]

        # Segment vectors from vertex i to vertex (i + 1) % N.
        next_pts = np.roll(pts, shift=-1, axis=0)
        self._seg_starts: np.ndarray = pts
        self._seg_vecs: np.ndarray = next_pts - pts
        self._seg_lengths: np.ndarray = np.linalg.norm(self._seg_vecs, axis=1)

        if np.any(self._seg_lengths <= 1e-9):
            raise ValueError("Track centerline contains zero-length segments.")

        self._seg_tangents: np.ndarray = self._seg_vecs / self._seg_lengths[:, np.newaxis]
        # Left-hand normal (-ty, tx).
        self._seg_normals: np.ndarray = np.column_stack(
            (-self._seg_tangents[:, 1], self._seg_tangents[:, 0])
        )
        self._seg_headings: np.ndarray = np.arctan2(
            self._seg_tangents[:, 1], self._seg_tangents[:, 0]
        )

        # Cumulative arc length at each segment start; total_length closes the loop.
        self._cum_lengths: np.ndarray = np.concatenate(
            ([0.0], np.cumsum(self._seg_lengths[:-1]))
        )
        self.total_length: float = float(np.sum(self._seg_lengths))

        # Precompute left and right boundary polygons for rendering and spatial checks.
        vertex_normals = self._compute_vertex_normals()
        self.left_boundary: np.ndarray = self.centerline + self.half_width * vertex_normals
        self.right_boundary: np.ndarray = self.centerline - self.half_width * vertex_normals

    def _compute_vertex_normals(self) -> np.ndarray:
        """Average adjacent segment normals at each vertex for smooth boundary offsets."""
        prev_normals = np.roll(self._seg_normals, shift=1, axis=0)
        avg = prev_normals + self._seg_normals
        norms = np.linalg.norm(avg, axis=1, keepdims=True)
        norms = np.where(norms > 1e-9, norms, 1.0)
        return avg / norms

    @classmethod
    def from_catmull_rom(
        cls,
        control_points: Sequence[tuple[float, float]],
        samples_per_segment: int = 24,
        width: float = 12.0,
        name: str = "circuit",
    ) -> "Track":
        """Build a C1-smooth closed circuit using closed Catmull-Rom interpolation."""
        if len(control_points) < 4:
            raise ValueError("Catmull-Rom track requires at least 4 control points.")
        if samples_per_segment < 2:
            raise ValueError("samples_per_segment must be at least 2.")

        ctrl = np.asarray(control_points, dtype=np.float64)
        n = len(ctrl)
        t_vals = np.linspace(0.0, 1.0, samples_per_segment, endpoint=False)[:, np.newaxis]
        t2 = t_vals * t_vals
        t3 = t2 * t_vals

        sampled: list[np.ndarray] = []
        for i in range(n):
            p0 = ctrl[(i - 1) % n]
            p1 = ctrl[i]
            p2 = ctrl[(i + 1) % n]
            p3 = ctrl[(i + 2) % n]
            seg_pts = 0.5 * (
                2.0 * p1
                + (-p0 + p2) * t_vals
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            sampled.append(seg_pts)

        centerline = np.vstack(sampled)
        return cls(centerline_points=centerline, width=width, name=name)

    @classmethod
    def create_default_circuit(cls, width: float = 12.0) -> "Track":
        """Create the default asymmetric closed racing circuit (in meters).

        Starts at (0, 0) heading East (+X) along a main straight, followed by a
        sweeping corner, a chicane, a wide hairpin, and a final bend back home.
        """
        control_points = [
            (0.0, 0.0),
            (35.0, 0.0),
            (70.0, 0.0),
            (110.0, 18.0),
            (122.0, 62.0),
            (90.0, 102.0),
            (45.0, 92.0),
            (12.0, 118.0),
            (-40.0, 106.0),
            (-72.0, 66.0),
            (-62.0, 18.0),
            (-35.0, 0.0),
        ]
        return cls.from_catmull_rom(
            control_points=control_points,
            samples_per_segment=24,
            width=width,
            name="default_circuit",
        )

    @classmethod
    def create_oval(
        cls,
        straight_length: float = 80.0,
        radius: float = 40.0,
        width: float = 12.0,
        arc_points: int = 40,
    ) -> "Track":
        """Create a stadium-style oval track centered around y = radius."""
        pts: list[tuple[float, float]] = []
        half_s = 0.5 * straight_length

        # Bottom straight (left -> right) along y = 0.
        for x in np.linspace(-half_s, half_s, 20, endpoint=False):
            pts.append((float(x), 0.0))

        # Right semicircle (-pi/2 -> +pi/2).
        for theta in np.linspace(-0.5 * math.pi, 0.5 * math.pi, arc_points, endpoint=False):
            pts.append((half_s + radius * math.cos(theta), radius + radius * math.sin(theta)))

        # Top straight (right -> left) along y = 2 * radius.
        for x in np.linspace(half_s, -half_s, 20, endpoint=False):
            pts.append((float(x), 2.0 * radius))

        # Left semicircle (+pi/2 -> 3*pi/2).
        for theta in np.linspace(0.5 * math.pi, 1.5 * math.pi, arc_points, endpoint=False):
            pts.append((-half_s + radius * math.cos(theta), radius + radius * math.sin(theta)))

        return cls(centerline_points=pts, width=width, name="oval")

    def start_pose(self) -> tuple[float, float, float]:
        """Return the starting (x, y, heading) pose at s = 0."""
        x0, y0 = self.centerline[0]
        h0 = float(self._seg_headings[0])
        return float(x0), float(y0), h0

    def point_at_s(self, s: float) -> tuple[float, float, float]:
        """Return (x, y, track_heading) at arc-length ``s`` wrapped around the lap."""
        wrapped_s = float(s) % self.total_length
        seg_idx = int(np.searchsorted(self._cum_lengths, wrapped_s, side="right") - 1)
        seg_idx = max(0, min(seg_idx, self.num_points - 1))
        local_dist = wrapped_s - self._cum_lengths[seg_idx]
        t = local_dist / self._seg_lengths[seg_idx]
        pt = self._seg_starts[seg_idx] + t * self._seg_vecs[seg_idx]
        return float(pt[0]), float(pt[1]), float(self._seg_headings[seg_idx])

    def project_point(self, x: float, y: float, heading: float = 0.0) -> TrackProjection:
        """Project world pose (x, y, heading) onto the closest centerline point."""
        pos = np.array([x, y], dtype=np.float64)
        rel = pos - self._seg_starts  # (N, 2)

        # Scalar projection u along each segment, clamped to [0, seg_len].
        proj_len = np.sum(rel * self._seg_tangents, axis=1)
        proj_clamped = np.clip(proj_len, 0.0, self._seg_lengths)

        closest_pts = (
            self._seg_starts + proj_clamped[:, np.newaxis] * self._seg_tangents
        )
        diffs = pos - closest_pts
        dist_sq = np.sum(diffs * diffs, axis=1)
        best_idx = int(np.argmin(dist_sq))

        best_closest = closest_pts[best_idx]
        best_tangent = self._seg_tangents[best_idx]
        best_normal = self._seg_normals[best_idx]
        best_diff = pos - best_closest

        # Signed lateral offset: positive when left of centerline.
        lateral_offset = float(np.dot(best_diff, best_normal))
        s = float(self._cum_lengths[best_idx] + proj_clamped[best_idx]) % self.total_length
        progress = s / self.total_length

        track_heading = float(math.atan2(best_tangent[1], best_tangent[0]))
        heading_error = _wrap_angle(heading - track_heading)
        is_on_track = abs(lateral_offset) <= self.half_width

        return TrackProjection(
            s=s,
            progress=progress,
            lateral_offset=lateral_offset,
            heading_error=heading_error,
            track_heading=track_heading,
            closest_x=float(best_closest[0]),
            closest_y=float(best_closest[1]),
            is_on_track=is_on_track,
        )

    def progress_delta(self, prev_s: float, curr_s: float) -> float:
        """Compute signed forward distance moved along the track across wrap-around."""
        delta = (curr_s - prev_s) % self.total_length
        if delta > 0.5 * self.total_length:
            delta -= self.total_length
        return float(delta)

    def lookahead_heading_errors(
        self, s: float, vehicle_heading: float, distances: Iterable[float]
    ) -> list[float]:
        """Return track heading relative to ``vehicle_heading`` at future distances."""
        errors: list[float] = []
        for dist in distances:
            _, _, future_heading = self.point_at_s(s + float(dist))
            errors.append(_wrap_angle(future_heading - vehicle_heading))
        return errors
