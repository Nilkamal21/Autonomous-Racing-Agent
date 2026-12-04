"""Hybrid observation system separating Ground Truth, Telemetry, and Visual Estimates."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from environment.track import TrackProjection
from environment.vehicle import VehicleParams, VehicleState
from perception.image_processor import ImageProcessor, ProcessedFrame
from perception.road_detector import RoadDetectionResult, RoadDetector


@dataclass(frozen=True)
class GroundTruthState:
    """Exact simulator ground truth (never exposed to vision-only observations)."""

    x: float
    y: float
    heading: float
    lateral_offset_norm: float
    heading_error_norm: float
    is_on_track: bool
    progress: float

    @classmethod
    def from_simulator(
        cls, state: VehicleState, projection: TrackProjection, half_width: float
    ) -> "GroundTruthState":
        """Capture exact simulator pose and track projection for verification."""
        return cls(
            x=state.x,
            y=state.y,
            heading=state.heading,
            lateral_offset_norm=float(
                np.clip(projection.lateral_offset / half_width, -1.5, 1.5)
            ),
            heading_error_norm=float(projection.heading_error / math.pi),
            is_on_track=projection.is_on_track,
            progress=projection.progress,
        )


@dataclass(frozen=True)
class TelemetryReading:
    """Onboard vehicle telemetry available without external map/track knowledge."""

    speed_norm: float
    steer_norm: float
    yaw_rate_norm: float

    @classmethod
    def from_vehicle(
        cls,
        state: VehicleState,
        params: VehicleParams,
        yaw_rate_scale: float = 2.5,
    ) -> "TelemetryReading":
        """Extract normalized onboard speed, steering angle, and yaw rate."""
        return cls(
            speed_norm=float(np.clip(state.speed / params.max_speed, 0.0, 1.0)),
            steer_norm=float(np.clip(state.steer_angle / params.max_steer_angle, -1.0, 1.0)),
            yaw_rate_norm=float(np.clip(state.yaw_rate / yaw_rate_scale, -1.0, 1.0)),
        )


@dataclass(frozen=True)
class VisualEstimate:
    """Road geometry estimated solely from OpenCV camera frames."""

    lateral_offset_norm: float
    heading_error_norm: float
    lookahead_mid_norm: float
    lookahead_far_norm: float
    confidence: float

    @classmethod
    def from_detection(cls, result: RoadDetectionResult) -> "VisualEstimate":
        """Convert a ``RoadDetectionResult`` into normalized visual features."""
        return cls(
            lateral_offset_norm=result.lateral_offset_norm,
            heading_error_norm=result.heading_error_norm,
            lookahead_mid_norm=result.lookahead_mid_norm,
            lookahead_far_norm=result.lookahead_far_norm,
            confidence=result.confidence,
        )


@dataclass(frozen=True)
class HybridObservation:
    """Combined onboard telemetry + OpenCV visual observation alongside diagnostics."""

    vector: np.ndarray
    telemetry: TelemetryReading
    visual: VisualEstimate
    ground_truth: GroundTruthState | None
    processed_frame: ProcessedFrame
    detection: RoadDetectionResult


class HybridObservationBuilder:
    """Fuses onboard vehicle telemetry with OpenCV road estimates into an 8-D vector.

    Hybrid vector layout (shape=(8,), dtype=float32):
        0. ``speed_norm``          (telemetry)
        1. ``steer_norm``          (telemetry)
        2. ``yaw_rate_norm``       (telemetry)
        3. ``vis_lateral_offset``  (OpenCV estimate)
        4. ``vis_heading_error``   (OpenCV estimate)
        5. ``vis_lookahead_mid``   (OpenCV estimate)
        6. ``vis_lookahead_far``   (OpenCV estimate)
        7. ``vis_confidence``      (OpenCV estimate)
    """

    FEATURE_LABELS: tuple[str, ...] = (
        "speed_norm",
        "steer_norm",
        "yaw_rate_norm",
        "vis_lateral_offset",
        "vis_heading_error",
        "vis_lookahead_mid",
        "vis_lookahead_far",
        "vis_confidence",
    )

    def __init__(
        self,
        image_processor: ImageProcessor | None = None,
        road_detector: RoadDetector | None = None,
    ) -> None:
        self.image_processor: ImageProcessor = image_processor or ImageProcessor()
        self.road_detector: RoadDetector = road_detector or RoadDetector()

    def build(
        self,
        *,
        rgb_image: np.ndarray,
        vehicle_state: VehicleState,
        vehicle_params: VehicleParams,
        ground_truth: GroundTruthState | None = None,
    ) -> HybridObservation:
        """Process ``rgb_image`` with OpenCV and fuse with onboard telemetry."""
        processed = self.image_processor.process(rgb_image)
        detection = self.road_detector.detect(processed)

        telemetry = TelemetryReading.from_vehicle(vehicle_state, vehicle_params)
        visual = VisualEstimate.from_detection(detection)

        vector = np.array(
            [
                telemetry.speed_norm,
                telemetry.steer_norm,
                telemetry.yaw_rate_norm,
                visual.lateral_offset_norm,
                visual.heading_error_norm,
                visual.lookahead_mid_norm,
                visual.lookahead_far_norm,
                visual.confidence,
            ],
            dtype=np.float32,
        )
        return HybridObservation(
            vector=vector,
            telemetry=telemetry,
            visual=visual,
            ground_truth=ground_truth,
            processed_frame=processed,
            detection=detection,
        )
