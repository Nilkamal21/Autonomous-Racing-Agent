"""End-to-end Phase 8 integration tests across simulator, PPO, OpenCV, and renderer."""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

import numpy as np

import main as app_main
from agent.ppo_agent import create_ppo_agent
from environment.racing_env import EnvConfig, RacingEnv
from environment.track import Track
from environment.vehicle import Vehicle
from perception.image_processor import ImageProcessor
from perception.road_detector import RoadDetector
from training.config import PPOConfig, load_config
from visualization.renderer import PygameRenderer


def test_hybrid_vision_driver_completes_laps_on_circuit_and_oval() -> None:
    """Closed-loop OpenCV + telemetry driver should complete laps without ground truth."""
    cfg = load_config()
    for track_name in ("circuit", "oval"):
        metrics = app_main.run_integrated_demo(
            cfg,
            track_name=track_name,
            driver="hybrid",
            render=False,
        )
        assert metrics.completed_lap is True
        assert metrics.crashed is False
        assert metrics.off_track_rate < 0.05
        assert metrics.lap_time_s is not None and metrics.lap_time_s > 0.0


def test_integrated_demo_loads_ppo_checkpoint_and_completes_lap(tmp_path: Path) -> None:
    """Demo mode should load a PPO checkpoint from disk and run an episode cleanly."""
    # Use trained ppo_best.zip if available, otherwise verify checkpoint loading on a temp model.
    base_cfg = load_config()
    best_ckpt = base_cfg.paths.checkpoints_dir / "ppo_best.zip"

    if best_ckpt.exists():
        metrics = app_main.run_integrated_demo(
            base_cfg,
            track_name="circuit",
            driver="ppo",
            checkpoint="best",
            render=False,
        )
        assert metrics.completed_lap is True
        assert metrics.crashed is False
        assert metrics.lap_time_s is not None
    else:
        env = RacingEnv(config=EnvConfig(max_episode_steps=40))
        try:
            model = create_ppo_agent(
                env, ppo_config=PPOConfig(n_steps=32, batch_size=16, n_epochs=1, net_arch=(16, 16))
            )
            ckpt_dir = tmp_path / "checkpoints"
            ckpt_dir.mkdir(parents=True)
            model.save(str(ckpt_dir / "ppo_best.zip"))
        finally:
            env.close()

        tmp_cfg = replace(
            base_cfg,
            paths=replace(
                base_cfg.paths,
                logs_dir=tmp_path / "logs",
                checkpoints_dir=ckpt_dir,
            ),
        )
        metrics = app_main.run_integrated_demo(
            tmp_cfg,
            track_name="circuit",
            driver="ppo",
            checkpoint="best",
            render=False,
        )
        assert metrics.steps > 0


def test_renderer_hud_gauges_and_opencv_inset_render_cleanly() -> None:
    """PygameRenderer should draw steering/throttle/brake gauges and CV inset offscreen."""
    track = Track.create_default_circuit()
    vehicle = Vehicle()
    x0, y0, h0 = track.start_pose()
    vehicle.reset(x=x0, y=y0, heading=h0, speed=18.0)
    proj = track.project_point(x0, y0, h0)

    renderer = PygameRenderer(track=track, headless=True)
    processor = ImageProcessor()
    detector = RoadDetector()
    try:
        ego_rgb = renderer.render_ego_camera(vehicle.state)
        processed = processor.process(ego_rgb)
        det = detector.detect(processed)

        renderer.render(
            state=vehicle.state,
            params=vehicle.params,
            projection=proj,
            lap=1,
            hint="Integration test HUD",
            action=np.array([0.35, 0.85, 0.0], dtype=np.float32),
            ego_rgb=ego_rgb,
            roi_edges=processed.roi_edges,
            visual_info=(det.lateral_offset_norm, det.confidence),
        )
        frame = renderer.get_frame_rgb()
        assert frame.shape == (720, 1000, 3)
        assert frame.dtype == np.uint8
    finally:
        renderer.close()


def test_cli_demo_mode_runs_cleanly(tmp_path: Path) -> None:
    """main.main() with --mode demo --driver hybrid should exit 0."""
    exit_code = app_main.main(["--mode", "demo", "--driver", "hybrid", "--track", "oval"])
    logger = logging.getLogger("racing_ai")
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    assert exit_code == 0
