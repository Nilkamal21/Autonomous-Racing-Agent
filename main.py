"""Entry point for the Autonomous Racing AI project."""

from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from training.config import (
    DEFAULT_CONFIG_PATH,
    ProjectConfig,
    load_config,
    set_global_seed,
    setup_logging,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the application entry point."""
    parser = argparse.ArgumentParser(
        description="Autonomous Racing AI — Project Entry Point"
    )
    parser.add_argument(
        "--mode",
        choices=(
            "foundation",
            "preview",
            "baseline",
            "train",
            "drive",
            "evaluate",
            "perception",
            "demo",
        ),
        default="foundation",
        help=(
            "Execution mode: 'foundation', 'preview', 'baseline', 'train', "
            "'drive', 'evaluate', 'perception', or 'demo' (final integrated showcase)."
        ),
    )
    parser.add_argument(
        "--driver",
        choices=("ppo", "hybrid"),
        default="ppo",
        help="Autonomous driver used in demo mode: 'ppo' (trained RL) or 'hybrid' (OpenCV+telemetry).",
    )
    parser.add_argument(
        "--track",
        choices=("circuit", "oval"),
        default="circuit",
        help="Track layout used in preview/baseline/train/drive mode (default: circuit).",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Render live Pygame window during baseline or PPO evaluation.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=3,
        help="Number of episodes for baseline or PPO evaluation (default: 3).",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=None,
        help="Override total PPO training timesteps.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Checkpoint path or alias ('best'/'latest') to resume PPO training from.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="best",
        help="Checkpoint path or alias ('best'/'latest') to load in drive mode (default: best).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to the JSON configuration file (default: configs/default.json).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed override.",
    )
    return parser.parse_args(argv)


def run_foundation_check(
    config_path: Path | str | None = None,
    seed_override: int | None = None,
) -> ProjectConfig:
    """Initialize configuration, logging, directories, and reproducible seeding."""
    config = load_config(config_path=config_path, seed_override=seed_override)
    logger = setup_logging(config)
    rng = set_global_seed(config.seed)

    sample_value = float(rng.random())
    logger.info("Initialized project '%s'", config.project_name)
    logger.info("Python %s | NumPy %s", platform.python_version(), np.__version__)
    logger.info("Random seed set to %d (sanity sample=%.6f)", config.seed, sample_value)
    logger.info("Logs directory: %s", config.paths.logs_dir)
    logger.info("Checkpoints directory: %s", config.paths.checkpoints_dir)
    logger.info("Foundation check complete.")
    return config


def run_sim_preview(
    config: ProjectConfig,
    track_name: str = "circuit",
) -> None:
    """Launch an interactive keyboard-driven Pygame preview of the Phase 2 simulator."""
    import pygame

    from environment import ControlInput, KinematicBicyclePhysics, Track, Vehicle
    from visualization import PygameRenderer

    logger = setup_logging(config)
    track = Track.create_oval() if track_name == "oval" else Track.create_default_circuit()
    vehicle = Vehicle()
    x0, y0, h0 = track.start_pose()
    vehicle.reset(x=x0, y=y0, heading=h0, speed=0.0)
    physics = KinematicBicyclePhysics(dt=0.02)
    renderer = PygameRenderer(track=track)

    proj = track.project_point(vehicle.state.x, vehicle.state.y, vehicle.state.heading)
    prev_s = proj.s
    accumulated_s = 0.0
    lap = 1

    logger.info(
        "Starting Phase 2 simulator preview on '%s' (length=%.1f m). Use Arrow keys/WASD, R=reset, Esc=quit.",
        track.name,
        track.total_length,
    )

    running = True
    try:
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    running = False
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                    vehicle.reset(x=x0, y=y0, heading=h0, speed=0.0)
                    proj = track.project_point(x0, y0, h0)
                    prev_s = proj.s
                    accumulated_s = 0.0
                    lap = 1

            keys = pygame.key.get_pressed()
            throttle = 1.0 if (keys[pygame.K_UP] or keys[pygame.K_w]) else 0.0
            brake = 1.0 if (keys[pygame.K_DOWN] or keys[pygame.K_s]) else 0.0
            steer_left = 1.0 if (keys[pygame.K_LEFT] or keys[pygame.K_a]) else 0.0
            steer_right = 1.0 if (keys[pygame.K_RIGHT] or keys[pygame.K_d]) else 0.0
            steering = steer_left - steer_right

            physics.step(vehicle, ControlInput(steering=steering, throttle=throttle, brake=brake))
            proj = track.project_point(vehicle.state.x, vehicle.state.y, vehicle.state.heading)

            accumulated_s += track.progress_delta(prev_s, proj.s)
            prev_s = proj.s
            lap = max(1, int(accumulated_s // track.total_length) + 1)

            renderer.render(
                state=vehicle.state,
                params=vehicle.params,
                projection=proj,
                lap=lap,
                hint="Controls: W/Up=Throttle  S/Down=Brake  A/D=Steer  R=Reset  Esc=Quit",
            )
    finally:
        renderer.close()


def run_baseline_eval(
    config: ProjectConfig,
    track_name: str = "circuit",
    episodes: int = 3,
    render: bool = False,
) -> None:
    """Evaluate the Phase 4 rule-based baseline controller using shared metrics."""
    from controllers import BaselineController
    from environment import RacingEnv, Track
    from evaluation import evaluate_policy

    logger = setup_logging(config)
    track = Track.create_oval() if track_name == "oval" else Track.create_default_circuit()
    env = RacingEnv(track=track, render_mode="human" if render else None)
    controller = BaselineController()

    try:
        summary = evaluate_policy(
            env,
            controller,
            num_episodes=episodes,
            base_seed=config.seed,
            reset_options={"lateral_jitter": 1.5, "heading_jitter": 0.1},
        )
    finally:
        env.close()

    lap_time_str = (
        f"{summary.mean_lap_time_s:.2f}s (best={summary.best_lap_time_s:.2f}s)"
        if summary.mean_lap_time_s is not None
        else "N/A"
    )
    logger.info(
        "Baseline evaluation on '%s' (%d episodes): completion=%.0f%%, crash=%.0f%%, "
        "lap_time=%s, avg_speed=%.2f m/s, max_speed=%.2f m/s, off_track=%.2f%%, "
        "mean_reward=%.2f, steer_smoothness=%.4f",
        track.name,
        summary.num_episodes,
        summary.lap_completion_rate * 100.0,
        summary.crash_rate * 100.0,
        lap_time_str,
        summary.mean_avg_speed_mps,
        summary.mean_max_speed_mps,
        summary.mean_off_track_rate * 100.0,
        summary.mean_reward,
        summary.mean_abs_steer_delta,
    )


def run_ppo_drive(
    config: ProjectConfig,
    track_name: str = "circuit",
    checkpoint: str = "best",
    episodes: int = 3,
    render: bool = False,
) -> None:
    """Load a trained PPO checkpoint and evaluate or watch it drive."""
    from agent import ModelManager, load_ppo_agent
    from environment import RacingEnv, Track
    from evaluation import evaluate_policy

    logger = setup_logging(config)
    manager = ModelManager(config.paths.checkpoints_dir)
    ckpt_path = manager.resolve_checkpoint(checkpoint)
    model = load_ppo_agent(ckpt_path, device="cpu")

    track = Track.create_oval() if track_name == "oval" else Track.create_default_circuit()
    env = RacingEnv(track=track, render_mode="human" if render else None)
    try:
        summary = evaluate_policy(
            env,
            model,
            num_episodes=episodes,
            base_seed=config.seed,
            deterministic=True,
        )
    finally:
        env.close()

    lap_time_str = (
        f"{summary.mean_lap_time_s:.2f}s (best={summary.best_lap_time_s:.2f}s)"
        if summary.mean_lap_time_s is not None
        else "N/A"
    )
    logger.info(
        "PPO (%s) on '%s' (%d episodes): completion=%.0f%%, crash=%.0f%%, "
        "lap_time=%s, avg_speed=%.2f m/s, max_speed=%.2f m/s, off_track=%.2f%%, "
        "mean_reward=%.2f, steer_smoothness=%.4f",
        ckpt_path.name,
        track.name,
        summary.num_episodes,
        summary.lap_completion_rate * 100.0,
        summary.crash_rate * 100.0,
        lap_time_str,
        summary.mean_avg_speed_mps,
        summary.mean_max_speed_mps,
        summary.mean_off_track_rate * 100.0,
        summary.mean_reward,
        summary.mean_abs_steer_delta,
    )


def run_full_evaluation(
    config: ProjectConfig,
    checkpoint: str = "best",
    episodes: int = 5,
) -> None:
    """Compare Random, Baseline, and trained PPO policies and generate CSV + plots."""
    from agent import ModelManager, load_ppo_agent
    from controllers import BaselineController
    from environment import RacingEnv
    from evaluation import (
        RandomPolicy,
        compare_policies,
        default_scenarios,
        plot_policy_comparison,
        plot_training_curve,
    )

    logger = setup_logging(config)
    probe_env = RacingEnv()
    try:
        policies: dict[str, object] = {
            "Random": RandomPolicy(probe_env.action_space, seed=config.seed),
            "Baseline": BaselineController(),
        }
    finally:
        probe_env.close()

    manager = ModelManager(config.paths.checkpoints_dir)
    try:
        ckpt_path = manager.resolve_checkpoint(checkpoint)
        policies["PPO"] = load_ppo_agent(ckpt_path, device="cpu")
        logger.info("Loaded PPO checkpoint for evaluation: %s", ckpt_path.name)
    except FileNotFoundError:
        logger.warning("No PPO checkpoint found for '%s'; evaluating Random vs Baseline only.", checkpoint)

    csv_path = config.paths.logs_dir / "evaluation_results.csv"
    df, _ = compare_policies(
        policies,  # type: ignore[arg-type]
        scenarios=default_scenarios(num_episodes=episodes),
        base_seed=config.seed,
        save_csv_path=csv_path,
    )
    comp_plot = plot_policy_comparison(df, config.paths.logs_dir / "policy_comparison.png")

    monitor_csv = config.paths.logs_dir / "ppo_circuit_monitor.csv"
    if monitor_csv.exists():
        train_plot = plot_training_curve(monitor_csv, config.paths.logs_dir / "training_curve.png")
        logger.info("Saved training curve plot: %s", train_plot)

    logger.info("Saved comparison CSV: %s", csv_path)
    logger.info("Saved comparison plot: %s", comp_plot)
    logger.info("Evaluation Summary Table:\n%s", df.to_string(index=False))


def run_perception_check(
    config: ProjectConfig,
    track_name: str = "circuit",
) -> None:
    """Verify OpenCV road perception and hybrid observations against ground truth."""
    import cv2
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from controllers import BaselineController
    from environment import RacingEnv, Track
    from perception import GroundTruthState, HybridObservationBuilder
    from visualization import PygameRenderer

    logger = setup_logging(config)
    track = Track.create_oval() if track_name == "oval" else Track.create_default_circuit()
    env = RacingEnv(track=track)
    renderer = PygameRenderer(track=track, headless=True)
    builder = HybridObservationBuilder()
    controller = BaselineController()

    lat_errors: list[float] = []
    confidences: list[float] = []
    sample_hybrid = None

    try:
        obs, _ = env.reset(seed=config.seed, options={"lateral_jitter": 1.2, "heading_jitter": 0.08})
        for step_idx in range(300):
            action, _ = controller.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)

            ego_rgb = renderer.render_ego_camera(env.vehicle.state)
            proj = track.project_point(
                env.vehicle.state.x, env.vehicle.state.y, env.vehicle.state.heading
            )
            gt = GroundTruthState.from_simulator(
                env.vehicle.state, proj, track.half_width
            )
            hybrid = builder.build(
                rgb_image=ego_rgb,
                vehicle_state=env.vehicle.state,
                vehicle_params=env.vehicle.params,
                ground_truth=gt,
            )

            lat_errors.append(abs(hybrid.visual.lateral_offset_norm - gt.lateral_offset_norm))
            confidences.append(hybrid.visual.confidence)
            if step_idx == 140:
                sample_hybrid = hybrid

            if terminated or truncated:
                break
    finally:
        renderer.close()
        env.close()

    mean_lat_mae = float(np.mean(lat_errors)) if lat_errors else float("nan")
    mean_conf = float(np.mean(confidences)) if confidences else 0.0
    logger.info(
        "Perception check on '%s' (%d frames): mean_confidence=%.3f, "
        "lateral_offset_norm_MAE=%.4f",
        track.name,
        len(lat_errors),
        mean_conf,
        mean_lat_mae,
    )

    if sample_hybrid is not None and sample_hybrid.ground_truth is not None:
        logger.info(
            "Sample frame telemetry=%s | visual=%s | ground_truth_lat=%.3f",
            sample_hybrid.telemetry,
            sample_hybrid.visual,
            sample_hybrid.ground_truth.lateral_offset_norm,
        )
        # Save visual debug figure showing Ego Camera, ROI Canny Edges, and Detected Road Centers.
        overlay = sample_hybrid.processed_frame.rgb.copy()
        det = sample_hybrid.detection
        h = overlay.shape[0]
        for ratio, cx, color in (
            (0.78, det.near_center_x, (255, 80, 80)),
            (0.52, det.mid_center_x, (255, 220, 60)),
            (0.28, det.far_center_x, (80, 220, 255)),
        ):
            if cx is not None:
                cv2.circle(overlay, (int(round(cx)), int(round(ratio * h))), 4, color, -1)

        fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), dpi=130)
        axes[0].imshow(sample_hybrid.processed_frame.rgb)
        axes[0].set_title("Simulated Ego Camera")
        axes[1].imshow(sample_hybrid.processed_frame.roi_edges, cmap="gray")
        axes[1].set_title("OpenCV ROI + Canny Edges")
        axes[2].imshow(overlay)
        axes[2].set_title(f"Detected Centers (conf={det.confidence:.2f})")
        for ax in axes:
            ax.axis("off")
        fig.tight_layout()
        debug_path = config.paths.logs_dir / "perception_debug.png"
        fig.savefig(debug_path)
        plt.close(fig)
        logger.info("Saved OpenCV perception debug image: %s", debug_path)


def run_integrated_demo(
    config: ProjectConfig,
    *,
    track_name: str = "circuit",
    driver: str = "ppo",
    checkpoint: str = "best",
    render: bool = False,
):
    """Run the Phase 8 end-to-end autonomous racing demo with optional CV inset."""
    import pygame

    from agent import ModelManager, load_ppo_agent
    from controllers import HybridVisionController
    from environment import RacingEnv, Track
    from evaluation.metrics import EpisodeMetrics
    from perception import HybridObservationBuilder
    from visualization import PygameRenderer

    logger = setup_logging(config)
    track = Track.create_oval() if track_name == "oval" else Track.create_default_circuit()
    env = RacingEnv(track=track)
    renderer = PygameRenderer(track=track, headless=not render)
    builder = HybridObservationBuilder()

    if driver == "hybrid":
        policy = HybridVisionController()
        driver_label = "HybridVision (OpenCV + Telemetry)"
    else:
        manager = ModelManager(config.paths.checkpoints_dir)
        ckpt_path = manager.resolve_checkpoint(checkpoint)
        policy = load_ppo_agent(ckpt_path, device="cpu")
        driver_label = f"PPO ({ckpt_path.name})"

    obs, _ = env.reset(seed=config.seed)
    total_reward = 0.0
    speeds: list[float] = []
    steer_deltas: list[float] = []
    off_track_steps = 0
    prev_steer: float | None = None
    terminated = False
    truncated = False
    info: dict[str, object] = {}
    user_quit = False

    try:
        while not (terminated or truncated or user_quit):
            if render:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (
                        event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                    ):
                        user_quit = True

            ego_rgb = renderer.render_ego_camera(env.vehicle.state)
            hybrid = builder.build(
                rgb_image=ego_rgb,
                vehicle_state=env.vehicle.state,
                vehicle_params=env.vehicle.params,
            )

            if driver == "hybrid":
                action, _ = policy.predict(hybrid.vector, deterministic=True)
            else:
                action, _ = policy.predict(obs, deterministic=True)

            steer = float(np.clip(action[0], -1.0, 1.0))
            if prev_steer is not None:
                steer_deltas.append(abs(steer - prev_steer))
            prev_steer = steer

            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            speeds.append(float(info["speed"]))
            if not info["is_on_track"]:
                off_track_steps += 1

            if render:
                proj = track.project_point(
                    env.vehicle.state.x, env.vehicle.state.y, env.vehicle.state.heading
                )
                renderer.render(
                    state=env.vehicle.state,
                    params=env.vehicle.params,
                    projection=proj,
                    lap=int(info["laps_completed"]) + 1,
                    hint=f"Driver: {driver_label}  |  Esc=Quit",
                    action=action,
                    ego_rgb=ego_rgb,
                    roi_edges=hybrid.processed_frame.roi_edges,
                    visual_info=(hybrid.visual.lateral_offset_norm, hybrid.visual.confidence),
                )
    finally:
        renderer.close()
        env.close()

    steps = int(info.get("step_count", len(speeds)))
    elapsed_time = float(info.get("elapsed_time", steps * env.config.dt))
    laps_completed = int(info.get("laps_completed", 0))
    completed_lap = laps_completed >= env.config.target_laps

    metrics = EpisodeMetrics(
        episode_index=0,
        completed_lap=completed_lap,
        laps_completed=laps_completed,
        crashed=bool(info.get("is_crashed", False)),
        stalled=bool(info.get("is_stalled", False)),
        truncated=truncated,
        steps=steps,
        episode_time_s=elapsed_time,
        lap_time_s=elapsed_time if completed_lap else None,
        total_reward=total_reward,
        avg_speed_mps=float(np.mean(speeds)) if speeds else 0.0,
        max_speed_mps=float(np.max(speeds)) if speeds else 0.0,
        off_track_steps=off_track_steps,
        off_track_rate=float(off_track_steps / steps) if steps > 0 else 0.0,
        mean_abs_steer_delta=float(np.mean(steer_deltas)) if steer_deltas else 0.0,
        distance_m=float(info.get("accumulated_distance", 0.0)),
    )

    lap_str = f"{metrics.lap_time_s:.2f}s" if metrics.lap_time_s is not None else "N/A"
    logger.info(
        "Demo [%s] on '%s': completed_lap=%s | lap_time=%s | avg_speed=%.2f m/s | "
        "max_speed=%.2f m/s | off_track=%.2f%% | reward=%.2f | steer_smoothness=%.4f",
        driver_label,
        track.name,
        metrics.completed_lap,
        lap_str,
        metrics.avg_speed_mps,
        metrics.max_speed_mps,
        metrics.off_track_rate * 100.0,
        metrics.total_reward,
        metrics.mean_abs_steer_delta,
    )
    return metrics


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI entry point and return an OS exit code."""
    args = parse_args(argv)
    config = run_foundation_check(config_path=args.config, seed_override=args.seed)
    if args.mode == "preview":
        run_sim_preview(config=config, track_name=args.track)
    elif args.mode == "baseline":
        run_baseline_eval(
            config=config,
            track_name=args.track,
            episodes=args.episodes,
            render=args.render,
        )
    elif args.mode == "train":
        from training.train import train_ppo

        train_ppo(
            config=config,
            track_name=args.track,
            total_timesteps=args.timesteps,
            resume_from=args.resume,
            seed=args.seed,
        )
    elif args.mode == "drive":
        run_ppo_drive(
            config=config,
            track_name=args.track,
            checkpoint=args.checkpoint,
            episodes=args.episodes,
            render=args.render,
        )
    elif args.mode == "evaluate":
        run_full_evaluation(
            config=config,
            checkpoint=args.checkpoint,
            episodes=args.episodes,
        )
    elif args.mode == "perception":
        run_perception_check(config=config, track_name=args.track)
    elif args.mode == "demo":
        run_integrated_demo(
            config=config,
            track_name=args.track,
            driver=args.driver,
            checkpoint=args.checkpoint,
            render=args.render,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
