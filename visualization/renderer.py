"""Pygame 2D renderer for visualizing the racing track, vehicle, and telemetry."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pygame

from environment.track import Track, TrackProjection
from environment.vehicle import VehicleParams, VehicleState


@dataclass(frozen=True)
class RenderConfig:
    """Display and styling settings for the 2D simulator window."""

    width: int = 1000
    height: int = 720
    margin_px: int = 50
    fps: int = 50
    title: str = "Autonomous Racing AI — 2D Simulator"


class PygameRenderer:
    """Pure presentation layer that draws Track and VehicleState using Pygame.

    Physics and track geometry live strictly inside ``environment/``; this class
    only reads state snapshots and renders them to a display window or offscreen
    surface.
    """

    GRASS_COLOR = (34, 92, 46)
    ASPHALT_COLOR = (52, 56, 64)
    BOUNDARY_COLOR = (235, 235, 235)
    CENTERLINE_COLOR = (170, 170, 140)
    START_LINE_COLOR = (255, 215, 0)
    CAR_ON_TRACK_COLOR = (220, 55, 55)
    CAR_OFF_TRACK_COLOR = (240, 145, 40)
    WHEEL_COLOR = (20, 20, 22)
    WINDSHIELD_COLOR = (175, 220, 245)
    HUD_BG_COLOR = (18, 22, 28)
    HUD_TEXT_COLOR = (238, 242, 246)

    def __init__(
        self,
        track: Track,
        config: RenderConfig | None = None,
        headless: bool = False,
    ) -> None:
        self.track = track
        self.config = config or RenderConfig()
        self.headless = headless

        pygame.init()
        if headless:
            self.surface = pygame.Surface((self.config.width, self.config.height))
            self.screen = None
        else:
            self.screen = pygame.display.set_mode((self.config.width, self.config.height))
            pygame.display.set_caption(self.config.title)
            self.surface = self.screen

        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas", 16)

        self._scale, self._min_x, self._max_y, self._offset_x, self._offset_y = (
            self._compute_world_transform()
        )
        self._static_track_surface = self._build_static_track_surface()

    def _compute_world_transform(self) -> tuple[float, float, float, float, float]:
        """Compute uniform meters-to-pixels transform fitting the whole track."""
        all_pts = np.vstack((self.track.left_boundary, self.track.right_boundary))
        min_x, min_y = np.min(all_pts, axis=0)
        max_x, max_y = np.max(all_pts, axis=0)

        world_w = max(float(max_x - min_x), 1.0)
        world_h = max(float(max_y - min_y), 1.0)

        avail_w = max(self.config.width - 2 * self.config.margin_px, 100)
        avail_h = max(self.config.height - 2 * self.config.margin_px, 100)
        scale = min(avail_w / world_w, avail_h / world_h)

        drawn_w = world_w * scale
        drawn_h = world_h * scale
        offset_x = 0.5 * (self.config.width - drawn_w)
        offset_y = 0.5 * (self.config.height - drawn_h)
        return scale, float(min_x), float(max_y), offset_x, offset_y

    def world_to_screen(self, x: float, y: float) -> tuple[int, int]:
        """Convert world coordinates (meters, +Y up) into screen pixels (+Y down)."""
        sx = int(round(self._offset_x + (x - self._min_x) * self._scale))
        sy = int(round(self._offset_y + (self._max_y - y) * self._scale))
        return sx, sy

    def _build_static_track_surface(self) -> pygame.Surface:
        """Pre-render the static track geometry once for fast CPU frame rates."""
        bg = pygame.Surface((self.config.width, self.config.height))
        bg.fill(self.GRASS_COLOR)

        n = self.track.num_points
        left_px = [self.world_to_screen(float(p[0]), float(p[1])) for p in self.track.left_boundary]
        right_px = [self.world_to_screen(float(p[0]), float(p[1])) for p in self.track.right_boundary]
        center_px = [self.world_to_screen(float(p[0]), float(p[1])) for p in self.track.centerline]

        # Fill asphalt segment by segment using quads so any closed shape renders cleanly.
        for i in range(n):
            j = (i + 1) % n
            quad = [left_px[i], right_px[i], right_px[j], left_px[j]]
            pygame.draw.polygon(bg, self.ASPHALT_COLOR, quad)

        # Draw crisp track borders.
        pygame.draw.lines(bg, self.BOUNDARY_COLOR, True, left_px, width=2)
        pygame.draw.lines(bg, self.BOUNDARY_COLOR, True, right_px, width=2)

        # Draw dashed centerline.
        for i in range(0, n, 2):
            j = (i + 1) % n
            pygame.draw.line(bg, self.CENTERLINE_COLOR, center_px[i], center_px[j], width=1)

        # Draw start/finish line across index 0.
        pygame.draw.line(bg, self.START_LINE_COLOR, left_px[0], right_px[0], width=4)
        return bg

    def _draw_oriented_box(
        self,
        cx: float,
        cy: float,
        heading: float,
        length: float,
        width: float,
        color: tuple[int, int, int],
    ) -> None:
        """Draw a rectangle centered at world (cx, cy) oriented by ``heading``."""
        half_l = 0.5 * length
        half_w = 0.5 * width
        local_corners = [
            (half_l, half_w),
            (half_l, -half_w),
            (-half_l, -half_w),
            (-half_l, half_w),
        ]
        cos_h = math.cos(heading)
        sin_h = math.sin(heading)
        screen_corners = []
        for lx, ly in local_corners:
            wx = cx + lx * cos_h - ly * sin_h
            wy = cy + lx * sin_h + ly * cos_h
            screen_corners.append(self.world_to_screen(wx, wy))
        pygame.draw.polygon(self.surface, color, screen_corners)

    def _draw_vehicle(
        self,
        state: VehicleState,
        params: VehicleParams,
        is_on_track: bool,
    ) -> None:
        """Render the car chassis, windshield, and steerable front wheels."""
        cos_h = math.cos(state.heading)
        sin_h = math.sin(state.heading)

        # Draw four wheels first (front wheels rotate by steering angle).
        axle_offset = 0.32 * params.length
        track_offset = 0.48 * params.width
        wheel_len = 0.75
        wheel_wid = 0.32
        wheel_specs = [
            (axle_offset, track_offset, state.heading + state.steer_angle),
            (axle_offset, -track_offset, state.heading + state.steer_angle),
            (-axle_offset, track_offset, state.heading),
            (-axle_offset, -track_offset, state.heading),
        ]
        for lx, ly, w_heading in wheel_specs:
            wx = state.x + lx * cos_h - ly * sin_h
            wy = state.y + lx * sin_h + ly * cos_h
            self._draw_oriented_box(wx, wy, w_heading, wheel_len, wheel_wid, self.WHEEL_COLOR)

        # Car body.
        body_color = self.CAR_ON_TRACK_COLOR if is_on_track else self.CAR_OFF_TRACK_COLOR
        self._draw_oriented_box(
            state.x, state.y, state.heading, params.length, params.width, body_color
        )

        # Front windshield indicator so heading direction is visually unmistakable.
        ws_x = state.x + (0.18 * params.length) * cos_h
        ws_y = state.y + (0.18 * params.length) * sin_h
        self._draw_oriented_box(
            ws_x, ws_y, state.heading, 0.24 * params.length, 0.72 * params.width, self.WINDSHIELD_COLOR
        )

    def _draw_hud(
        self,
        state: VehicleState,
        projection: TrackProjection,
        lap: int,
        hint: str | None = None,
        action: Sequence[float] | np.ndarray | None = None,
    ) -> None:
        """Render live vehicle, control gauges, and track-relative telemetry."""
        speed_kmh = state.speed * 3.6
        status = "ON TRACK" if projection.is_on_track else "OFF TRACK"
        lines = [
            f"Lap: {lap}  |  Progress: {projection.progress * 100:5.1f}%",
            f"Speed: {state.speed:5.2f} m/s ({speed_kmh:5.1f} km/h)",
            f"Steer: {math.degrees(state.steer_angle):+5.1f} deg  |  YawRate: {state.yaw_rate:+.2f} rad/s",
            f"Lateral Offset: {projection.lateral_offset:+5.2f} m  |  Heading Err: {math.degrees(projection.heading_error):+5.1f} deg",
            f"Status: {status}",
        ]
        if hint:
            lines.append(hint)

        panel_w = 500
        extra_gauge_h = 58 if action is not None else 0
        panel_h = 16 + 22 * len(lines) + extra_gauge_h
        hud_rect = pygame.Rect(12, 12, panel_w, panel_h)
        pygame.draw.rect(self.surface, self.HUD_BG_COLOR, hud_rect, border_radius=6)

        for idx, line in enumerate(lines):
            color = (120, 235, 140) if (idx == 4 and projection.is_on_track) else self.HUD_TEXT_COLOR
            if idx == 4 and not projection.is_on_track:
                color = (255, 110, 110)
            text_surf = self.font.render(line, True, color)
            self.surface.blit(text_surf, (22, 20 + idx * 22))

        if action is not None:
            steer_cmd = float(np.clip(action[0], -1.0, 1.0))
            throttle_cmd = float(np.clip(action[1], 0.0, 1.0))
            brake_cmd = float(np.clip(action[2], 0.0, 1.0))
            gy = 24 + len(lines) * 22

            # Steering centered bar
            steer_lbl = self.font.render(f"Steer {steer_cmd:+.2f}", True, self.HUD_TEXT_COLOR)
            self.surface.blit(steer_lbl, (22, gy))
            bar_x, bar_w, bar_h = 138, 120, 12
            pygame.draw.rect(self.surface, (60, 65, 75), (bar_x, gy + 3, bar_w, bar_h), border_radius=3)
            mid_x = bar_x + bar_w // 2
            fill_w = int(abs(steer_cmd) * (bar_w // 2))
            fill_x = mid_x - fill_w if steer_cmd > 0 else mid_x
            pygame.draw.rect(self.surface, (90, 180, 250), (fill_x, gy + 3, max(2, fill_w), bar_h), border_radius=2)

            # Throttle and Brake bars
            thr_lbl = self.font.render(f"Thr {throttle_cmd:.2f}", True, self.HUD_TEXT_COLOR)
            self.surface.blit(thr_lbl, (22, gy + 24))
            pygame.draw.rect(self.surface, (60, 65, 75), (112, gy + 27, 110, bar_h), border_radius=3)
            pygame.draw.rect(self.surface, (80, 215, 110), (112, gy + 27, int(throttle_cmd * 110), bar_h), border_radius=3)

            brk_lbl = self.font.render(f"Brk {brake_cmd:.2f}", True, self.HUD_TEXT_COLOR)
            self.surface.blit(brk_lbl, (242, gy + 24))
            pygame.draw.rect(self.surface, (60, 65, 75), (330, gy + 27, 110, bar_h), border_radius=3)
            pygame.draw.rect(self.surface, (235, 85, 85), (330, gy + 27, int(brake_cmd * 110), bar_h), border_radius=3)

    def _draw_perception_inset(
        self,
        ego_rgb: np.ndarray,
        roi_edges: np.ndarray | None = None,
        visual_info: tuple[float, float] | None = None,
    ) -> None:
        """Draw a top-right Picture-in-Picture OpenCV camera & ROI edge inset."""
        inset_w, inset_h = 140, 105
        has_edges = roi_edges is not None
        panel_w = (inset_w * 2 + 24) if has_edges else (inset_w + 16)
        panel_h = inset_h + 44
        x0 = self.config.width - panel_w - 12
        y0 = 12

        pygame.draw.rect(
            self.surface, self.HUD_BG_COLOR, pygame.Rect(x0, y0, panel_w, panel_h), border_radius=6
        )
        title = "OpenCV Perception"
        if visual_info is not None:
            title = f"CV lat={visual_info[0]:+.2f} conf={visual_info[1]:.2f}"
        self.surface.blit(self.font.render(title, True, self.HUD_TEXT_COLOR), (x0 + 10, y0 + 8))

        # pygame.surfarray expects (W, H, 3); our numpy arrays are (H, W, 3).
        cam_surf = pygame.surfarray.make_surface(np.transpose(ego_rgb, (1, 0, 2)))
        cam_scaled = pygame.transform.smoothscale(cam_surf, (inset_w, inset_h))
        self.surface.blit(cam_scaled, (x0 + 8, y0 + 32))

        if roi_edges is not None:
            edges_rgb = np.stack((roi_edges, roi_edges, roi_edges), axis=-1)
            edge_surf = pygame.surfarray.make_surface(np.transpose(edges_rgb, (1, 0, 2)))
            edge_scaled = pygame.transform.scale(edge_surf, (inset_w, inset_h))
            self.surface.blit(edge_scaled, (x0 + inset_w + 16, y0 + 32))

    def render(
        self,
        state: VehicleState,
        params: VehicleParams,
        projection: TrackProjection,
        lap: int = 1,
        hint: str | None = None,
        *,
        action: Sequence[float] | np.ndarray | None = None,
        ego_rgb: np.ndarray | None = None,
        roi_edges: np.ndarray | None = None,
        visual_info: tuple[float, float] | None = None,
    ) -> None:
        """Draw one frame of the track, vehicle, HUD, and optional CV inset."""
        self.surface.blit(self._static_track_surface, (0, 0))
        self._draw_vehicle(state, params, projection.is_on_track)
        self._draw_hud(state, projection, lap=lap, hint=hint, action=action)
        if ego_rgb is not None:
            self._draw_perception_inset(ego_rgb, roi_edges=roi_edges, visual_info=visual_info)

        if self.screen is not None:
            pygame.display.flip()
            self.clock.tick(self.config.fps)

    def get_frame_rgb(self) -> np.ndarray:
        """Return the current rendered frame as an RGB uint8 array (H, W, 3)."""
        arr = pygame.surfarray.array3d(self.surface)
        return np.transpose(arr, (1, 0, 2)).copy()

    def render_ego_camera(
        self,
        state: VehicleState,
        *,
        cam_width: int = 160,
        cam_height: int = 120,
        view_ahead_m: float = 42.0,
        view_width_m: float = 36.0,
    ) -> np.ndarray:
        """Render a car-mounted forward bird's-eye camera view as RGB (H, W, 3).

        The car sits near the bottom-center looking straight up (+Y in camera frame
        maps to car forward heading; left of image is left of car). HUD and dashed
        centerline markers are omitted so vision detects true road boundaries.
        """
        cam_surf = pygame.Surface((cam_width, cam_height))
        cam_surf.fill(self.GRASS_COLOR)

        scale_x = cam_width / view_width_m
        scale_y = (cam_height - 10) / view_ahead_m
        car_px_x = 0.5 * cam_width
        car_px_y = cam_height - 10.0

        cos_h = math.cos(state.heading)
        sin_h = math.sin(state.heading)

        def to_cam_px(pts: np.ndarray) -> np.ndarray:
            dx = pts[:, 0] - state.x
            dy = pts[:, 1] - state.y
            forward_m = dx * cos_h + dy * sin_h
            left_m = -dx * sin_h + dy * cos_h
            px_x = car_px_x - left_m * scale_x
            px_y = car_px_y - forward_m * scale_y
            return np.column_stack((px_x, px_y))

        left_px = to_cam_px(self.track.left_boundary)
        right_px = to_cam_px(self.track.right_boundary)
        n = self.track.num_points

        for i in range(n):
            j = (i + 1) % n
            quad = [
                (float(left_px[i, 0]), float(left_px[i, 1])),
                (float(right_px[i, 0]), float(right_px[i, 1])),
                (float(right_px[j, 0]), float(right_px[j, 1])),
                (float(left_px[j, 0]), float(left_px[j, 1])),
            ]
            # Quick bounding reject so off-screen segments don't stall rasterization.
            xs = (quad[0][0], quad[1][0], quad[2][0], quad[3][0])
            ys = (quad[0][1], quad[1][1], quad[2][1], quad[3][1])
            if max(xs) < -40 or min(xs) > cam_width + 40 or max(ys) < -40 or min(ys) > cam_height + 40:
                continue
            pygame.draw.polygon(cam_surf, self.ASPHALT_COLOR, quad)
            pygame.draw.line(cam_surf, self.BOUNDARY_COLOR, quad[0], quad[3], width=2)
            pygame.draw.line(cam_surf, self.BOUNDARY_COLOR, quad[1], quad[2], width=2)

        arr = pygame.surfarray.array3d(cam_surf)
        return np.transpose(arr, (1, 0, 2)).copy()

    def close(self) -> None:
        """Shut down Pygame cleanly."""
        pygame.quit()
