"""CPU-friendly PPO training pipeline with Monitor, callbacks, and resume support."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from stable_baselines3.common.monitor import Monitor

from agent.model_manager import ModelManager
from agent.policy import PolicySpec
from agent.ppo_agent import create_ppo_agent, load_ppo_agent
from environment.racing_env import EnvConfig, RacingEnv
from environment.track import Track
from evaluation.metrics import EvaluationSummary, evaluate_policy
from training.callbacks import EvalRecord, RacingTrainingCallback
from training.config import ProjectConfig, set_global_seed, setup_logging


@dataclass(frozen=True)
class TrainResult:
    """Summary returned after a PPO training run completes."""

    latest_model_path: Path
    best_model_path: Path
    timesteps_trained: int
    final_summary: EvaluationSummary
    eval_history: tuple[EvalRecord, ...]


def _build_track(track_name: str) -> Track:
    if track_name == "oval":
        return Track.create_oval()
    if track_name == "circuit":
        return Track.create_default_circuit()
    raise ValueError(f"Unsupported track_name '{track_name}'. Expected 'circuit' or 'oval'.")


def make_monitored_env(
    *,
    track_name: str = "circuit",
    env_config: EnvConfig | None = None,
    seed: int = 42,
    monitor_path: Path | None = None,
) -> Monitor:
    """Create a RacingEnv wrapped in SB3 Monitor for episode reward/length tracking."""
    track = _build_track(track_name)
    env = RacingEnv(track=track, config=env_config)
    env.reset(seed=seed)
    filename = str(monitor_path) if monitor_path is not None else None
    return Monitor(env, filename=filename)


def train_ppo(
    config: ProjectConfig,
    *,
    track_name: str = "circuit",
    total_timesteps: int | None = None,
    resume_from: Path | str | None = None,
    seed: int | None = None,
    eval_episodes: int = 3,
    env_config: EnvConfig | None = None,
    logger: logging.Logger | None = None,
) -> TrainResult:
    """Train (or resume) a CPU PPO autonomous racing agent and save checkpoints."""
    active_seed = config.seed if seed is None else int(seed)
    set_global_seed(active_seed)
    app_logger = logger or setup_logging(config)

    steps = int(total_timesteps if total_timesteps is not None else config.ppo.total_timesteps)
    if steps < 1:
        raise ValueError(f"total_timesteps must be positive, got {steps}.")

    config.ensure_directories()
    model_manager = ModelManager(config.paths.checkpoints_dir)
    monitor_csv = config.paths.logs_dir / f"ppo_{track_name}_monitor.csv"

    train_env = make_monitored_env(
        track_name=track_name,
        env_config=env_config,
        seed=active_seed,
        monitor_path=monitor_csv,
    )
    eval_env = RacingEnv(track=_build_track(track_name), config=env_config)

    try:
        if resume_from is not None:
            ckpt_path = model_manager.resolve_checkpoint(resume_from)
            app_logger.info("Resuming PPO training from checkpoint: %s", ckpt_path)
            model = load_ppo_agent(ckpt_path, env=train_env, device="cpu")
            reset_num_timesteps = False
        else:
            policy_spec = PolicySpec(net_arch=config.ppo.net_arch, device="cpu")
            model = create_ppo_agent(
                train_env,
                ppo_config=config.ppo,
                policy_spec=policy_spec,
                seed=active_seed,
            )
            reset_num_timesteps = True

        app_logger.info(
            "Starting CPU PPO training on '%s' for %d timesteps (net_arch=%s, n_steps=%d, batch_size=%d)",
            track_name,
            steps,
            list(config.ppo.net_arch),
            config.ppo.n_steps,
            config.ppo.batch_size,
        )

        callback = RacingTrainingCallback(
            eval_env=eval_env,
            model_manager=model_manager,
            logger=app_logger,
            eval_freq=config.ppo.eval_freq,
            checkpoint_freq=config.ppo.checkpoint_freq,
            eval_episodes=eval_episodes,
            base_seed=active_seed,
        )

        model.learn(
            total_timesteps=steps,
            callback=callback,
            reset_num_timesteps=reset_num_timesteps,
            progress_bar=False,
        )

        latest_path = model_manager.save_latest(model)
        if not model_manager.best_path.exists():
            model_manager.save_best(model)

        final_summary = evaluate_policy(
            eval_env,
            model,
            num_episodes=eval_episodes,
            base_seed=active_seed + 5000,
            deterministic=True,
        )

        lap_str = (
            f"{final_summary.mean_lap_time_s:.2f}s"
            if final_summary.mean_lap_time_s is not None
            else "N/A"
        )
        app_logger.info(
            "Finished PPO training (%d total steps). Final eval: completion=%.0f%%, "
            "lap_time=%s, avg_speed=%.2f m/s, off_track=%.1f%%, mean_reward=%.2f",
            model.num_timesteps,
            final_summary.lap_completion_rate * 100.0,
            lap_str,
            final_summary.mean_avg_speed_mps,
            final_summary.mean_off_track_rate * 100.0,
            final_summary.mean_reward,
        )

        return TrainResult(
            latest_model_path=latest_path,
            best_model_path=model_manager.best_path,
            timesteps_trained=int(model.num_timesteps),
            final_summary=final_summary,
            eval_history=tuple(callback.eval_history),
        )
    finally:
        train_env.close()
        eval_env.close()
