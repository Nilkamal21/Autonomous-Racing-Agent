"""OpenCV road boundary and upcoming road geometry estimation from ROI edges."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from perception.image_processor import ProcessedFrame


@dataclass(frozen=True)
class RoadDetectorConfig:
    """Scanline band ratios and geometric thresholds for road edge detection."""

    near_row_ratio: float = 0.78
    mid_row_ratio: float = 0.52
    far_row_ratio: float = 0.28
    band_half_height_px: int = 3
    cluster_gap_px: int = 6
    min_road_width_px: int = 16
    max_road_width_px: int = 140
    default_half_width_px: float = 24.0


@dataclass(frozen=True)
class RoadDetectionResult:
    """Estimated road geometry extracted purely from visual edge/contour cues."""

    near_center_x: float | None
    mid_center_x: float | None
    far_center_x: float | None
    road_width_px: float
    contour_count: int
    lateral_offset_norm: float
    heading_error_norm: float
    lookahead_mid_norm: float
    lookahead_far_norm: float
    confidence: float


class RoadDetector:
    """Detects left/right road boundaries across near/mid/far ROI scanlines."""

    def __init__(self, config: RoadDetectorConfig | None = None) -> None:
        self.config: RoadDetectorConfig = config or RoadDetectorConfig()

    def _cluster_edge_columns(self, row_slice: np.ndarray) -> list[float]:
        """Collapse multi-pixel border edges into distinct x-coordinate peaks."""
        cols = np.flatnonzero(np.max(row_slice, axis=0) > 0)
        if cols.size == 0:
            return []

        clusters: list[list[int]] = [[int(cols[0])]]
        for col in cols[1:]:
            if int(col) - clusters[-1][-1] <= self.config.cluster_gap_px:
                clusters[-1].append(int(col))
            else:
                clusters.append([int(col)])
        return [float(np.mean(cluster)) for cluster in clusters]

    def _select_road_pair(
        self, peaks: list[float], ref_center_x: float
    ) -> tuple[float, float, float] | None:
        """Pick the (left_x, right_x, center_x) pair matching plausible road width."""
        if len(peaks) < 2:
            return None

        best_score = float("inf")
        best_pair: tuple[float, float, float] | None = None

        for i in range(len(peaks)):
            for j in range(i + 1, len(peaks)):
                width = peaks[j] - peaks[i]
                if not (self.config.min_road_width_px <= width <= self.config.max_road_width_px):
                    continue
                center = 0.5 * (peaks[i] + peaks[j])
                # Prefer pairs near reference center with realistic width.
                score = abs(center - ref_center_x) + 0.15 * abs(
                    width - 2.0 * self.config.default_half_width_px
                )
                if score < best_score:
                    best_score = score
                    best_pair = (peaks[i], peaks[j], center)

        return best_pair

    def _scan_band(
        self, roi_edges: np.ndarray, row_ratio: float, ref_center_x: float
    ) -> tuple[float, float, float] | None:
        """Scan a thin horizontal band around ``row_ratio * height`` for road boundaries."""
        h = roi_edges.shape[0]
        cy = int(round(row_ratio * h))
        half_h = self.config.band_half_height_px
        y0 = max(0, cy - half_h)
        y1 = min(h, cy + half_h + 1)
        peaks = self._cluster_edge_columns(roi_edges[y0:y1, :])
        return self._select_road_pair(peaks, ref_center_x=ref_center_x)

    def detect(self, processed: ProcessedFrame) -> RoadDetectionResult:
        """Estimate road position, heading, and upcoming curvature from ``processed``."""
        roi_edges = processed.roi_edges
        h, w = roi_edges.shape
        img_center_x = 0.5 * w

        contours, _ = cv2.findContours(
            roi_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        near_pair = self._scan_band(roi_edges, self.config.near_row_ratio, img_center_x)
        near_ref = near_pair[2] if near_pair is not None else img_center_x

        mid_pair = self._scan_band(roi_edges, self.config.mid_row_ratio, near_ref)
        mid_ref = mid_pair[2] if mid_pair is not None else near_ref

        far_pair = self._scan_band(roi_edges, self.config.far_row_ratio, mid_ref)

        detected_bands = sum(p is not None for p in (near_pair, mid_pair, far_pair))
        confidence = float(detected_bands / 3.0)

        near_x = near_pair[2] if near_pair is not None else None
        mid_x = mid_pair[2] if mid_pair is not None else None
        far_x = far_pair[2] if far_pair is not None else None

        if near_pair is not None:
            road_width = near_pair[1] - near_pair[0]
        elif mid_pair is not None:
            road_width = mid_pair[1] - mid_pair[0]
        else:
            road_width = 2.0 * self.config.default_half_width_px

        half_road_px = max(0.5 * road_width, 8.0)

        # Positive lateral_offset_norm means road center sits right in image -> car is left of road.
        if near_x is not None:
            lateral_offset_norm = float(
                np.clip((near_x - img_center_x) / half_road_px, -1.5, 1.5)
            )
        else:
            lateral_offset_norm = 0.0

        dy_near_mid = max((self.config.near_row_ratio - self.config.mid_row_ratio) * h, 1.0)
        dy_near_far = max((self.config.near_row_ratio - self.config.far_row_ratio) * h, 1.0)

        # Positive heading_error_norm: road tilts right ahead -> car nose points left of road.
        if near_x is not None and mid_x is not None:
            heading_rad = math.atan2(mid_x - near_x, dy_near_mid)
            heading_error_norm = float(np.clip(heading_rad / (0.5 * math.pi), -1.0, 1.0))
        else:
            heading_error_norm = 0.0

        # Upcoming curvature: road curving left shifts mid/far centers left -> near_x - future_x > 0.
        if near_x is not None and mid_x is not None:
            mid_curve = math.atan2(near_x - mid_x, dy_near_mid)
            lookahead_mid_norm = float(np.clip(mid_curve / (0.5 * math.pi), -1.0, 1.0))
        else:
            lookahead_mid_norm = 0.0

        if near_x is not None and far_x is not None:
            far_curve = math.atan2(near_x - far_x, dy_near_far)
            lookahead_far_norm = float(np.clip(far_curve / (0.5 * math.pi), -1.0, 1.0))
        else:
            lookahead_far_norm = lookahead_mid_norm

        return RoadDetectionResult(
            near_center_x=near_x,
            mid_center_x=mid_x,
            far_center_x=far_x,
            road_width_px=float(road_width),
            contour_count=len(contours),
            lateral_offset_norm=lateral_offset_norm,
            heading_error_norm=heading_error_norm,
            lookahead_mid_norm=lookahead_mid_norm,
            lookahead_far_norm=lookahead_far_norm,
            confidence=confidence,
        )
