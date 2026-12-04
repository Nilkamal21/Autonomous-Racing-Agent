"""Tests for Phase 7 OpenCV image processing, road detection, and hybrid observations."""

from __future__ import annotations

import numpy as np
import pytest

from controllers.baseline_controller import BaselineController
from environment.racing_env import RacingEnv
from environment.track import Track
from environment.vehicle import Vehicle
from perception.image_processor import ImageProcessor, PreprocessConfig
from perception.road_detector import RoadDetector
from perception.visual_observation import (
    GroundTruthState,
    HybridObservationBuilder,
    TelemetryReading,
    VisualEstimate,
)
from visualization.renderer import PygameRenderer


def test_image_processor_resizes_grayscale_edges_and_applies_roi() -> None:
    """ImageProcessor should resize input RGB frames and zero out edges outside the ROI."""
    cfg = PreprocessConfig(target_width=160, target_height=120, roi_top_ratio=0.1, roi_bottom_ratio=0.9)
    processor = ImageProcessor(cfg)

    # Create a 240x320 synthetic frame with bright bars inside and outside the ROI.
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    img[0:10, :, :] = 255       # Above ROI
    img[225:240, :, :] = 255    # Below ROI
    img[:, 100:220, :] = 180    # Road-like corridor

    processed = processor.process(img)
    assert processed.rgb.shape == (120, 160, 3)
    assert processed.grayscale.shape == (120, 160)
    assert processed.blurred.shape == (120, 160)
    assert processed.edges.shape == (120, 160)
    assert processed.roi_edges.shape == (120, 160)

    # Top 10% and bottom 10% must be strictly masked to zero in roi_edges.
    assert int(processed.roi_edges[:12, :].max()) == 0
    assert int(processed.roi_edges[108:, :].max()) == 0
    assert int(processed.roi_edges[20:100, :].max()) > 0


def test_road_detector_identifies_centered_shifted_and_angled_poses() -> None:
    """OpenCV road detector should match lateral offset, heading, and turn signs."""
    track = Track.create_default_circuit(width=12.0)
    renderer = PygameRenderer(track=track, headless=True)
    processor = ImageProcessor()
    detector = RoadDetector()
    vehicle = Vehicle()

    try:
        x0, y0, h0 = track.start_pose()

        # 1. Centered straight pose
        vehicle.reset(x=x0 + 10.0, y=y0, heading=h0, speed=15.0)
        res_center = detector.detect(processor.process(renderer.render_ego_camera(vehicle.state)))
        assert res_center.confidence == pytest.approx(1.0)
        assert abs(res_center.lateral_offset_norm) < 0.15

        # 2. Car shifted left (+3.0 m) -> positive lateral_offset_norm
        vehicle.reset(x=x0 + 10.0, y=y0 + 3.0, heading=h0, speed=15.0)
        res_left = detector.detect(processor.process(renderer.render_ego_camera(vehicle.state)))
        assert res_left.confidence >= 0.66
        assert res_left.lateral_offset_norm > 0.3

        # 3. Car shifted right (-3.0 m) -> negative lateral_offset_norm
        vehicle.reset(x=x0 + 10.0, y=y0 - 3.0, heading=h0, speed=15.0)
        res_right = detector.detect(processor.process(renderer.render_ego_camera(vehicle.state)))
        assert res_right.confidence >= 0.66
        assert res_right.lateral_offset_norm < -0.3

        # 4. Car angled left (+0.25 rad) -> positive heading_error_norm
        vehicle.reset(x=x0 + 10.0, y=y0, heading=h0 + 0.25, speed=15.0)
        res_angled = detector.detect(processor.process(renderer.render_ego_camera(vehicle.state)))
        assert res_angled.heading_error_norm > 0.05

        # 5. Approaching Turn 1 (curves left ahead) -> positive lookahead_far_norm
        tx, ty, th = track.point_at_s(62.0)
        vehicle.reset(x=tx, y=ty, heading=th, speed=15.0)
        res_turn = detector.detect(processor.process(renderer.render_ego_camera(vehicle.state)))
        assert res_turn.lookahead_far_norm > 0.05
    finally:
        renderer.close()


def test_hybrid_observation_separates_sources_and_tracks_ground_truth() -> None:
    """HybridObservationBuilder should fuse telemetry + vision without requiring ground truth."""
    track = Track.create_default_circuit()
    env = RacingEnv(track=track)
    renderer = PygameRenderer(track=track, headless=True)
    builder = HybridObservationBuilder()
    controller = BaselineController()

    lat_errors = []
    confidences = []

    try:
        obs, _ = env.reset(seed=42)
        for step_idx in range(100):
            action, _ = controller.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)
            ego_rgb = renderer.render_ego_camera(env.vehicle.state)

            # Build hybrid vector WITHOUT passing ground truth (strictly telemetry + OpenCV).
            hybrid_no_gt = builder.build(
                rgb_image=ego_rgb,
                vehicle_state=env.vehicle.state,
                vehicle_params=env.vehicle.params,
                ground_truth=None,
            )
            assert hybrid_no_gt.ground_truth is None
            assert isinstance(hybrid_no_gt.telemetry, TelemetryReading)
            assert isinstance(hybrid_no_gt.visual, VisualEstimate)
            assert hybrid_no_gt.vector.shape == (8,)
            assert hybrid_no_gt.vector.dtype == np.float32

            proj = track.project_point(
                env.vehicle.state.x, env.vehicle.state.y, env.vehicle.state.heading
            )
            gt = GroundTruthState.from_simulator(env.vehicle.state, proj, track.half_width)
            lat_errors.append(abs(hybrid_no_gt.visual.lateral_offset_norm - gt.lateral_offset_norm))
            confidences.append(hybrid_no_gt.visual.confidence)

            if terminated or truncated:
                break

        assert float(np.mean(confidences)) > 0.85
        assert float(np.mean(lat_errors)) < 0.20
    finally:
        renderer.close()
        env.close()
