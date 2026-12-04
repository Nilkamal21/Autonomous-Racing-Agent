"""Configuration, seeding, and logging conventions for Autonomous Racing AI."""

from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "default.json"


@dataclass(frozen=True)
class PathsConfig:
    """Directory paths used across simulation, training, and evaluation."""

    logs_dir: Path = Path("logs")
    checkpoints_dir: Path = Path("checkpoints")
    configs_dir: Path = Path("configs")

    def resolve(self, base_dir: Path = PROJECT_ROOT) -> "PathsConfig":
        """Return a copy with all relative paths resolved against ``base_dir``."""
        return PathsConfig(
            logs_dir=self._resolve_one(self.logs_dir, base_dir),
            checkpoints_dir=self._resolve_one(self.checkpoints_dir, base_dir),
            configs_dir=self._resolve_one(self.configs_dir, base_dir),
        )

    @staticmethod
    def _resolve_one(path: Path, base_dir: Path) -> Path:
        return path if path.is_absolute() else (base_dir / path)


@dataclass(frozen=True)
class LoggingConfig:
    """Logging format and destination settings."""

    level: str = "INFO"
    log_to_file: bool = True
    log_filename: str = "racing_ai.log"


@dataclass(frozen=True)
class PPOConfig:
    """CPU-friendly PPO hyperparameters and checkpoint schedule."""

    total_timesteps: int = 60_000
    learning_rate: float = 3e-4
    n_steps: int = 1024
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.005
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    net_arch: tuple[int, ...] = (64, 64)
    eval_freq: int = 5_000
    checkpoint_freq: int = 10_000


@dataclass(frozen=True)
class ProjectConfig:
    """Top-level configuration container for the project."""

    project_name: str = "autonomous-racing-ai"
    seed: int = 42
    paths: PathsConfig = field(default_factory=PathsConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not already exist."""
        self.paths.logs_dir.mkdir(parents=True, exist_ok=True)
        self.paths.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.paths.configs_dir.mkdir(parents=True, exist_ok=True)


def _validate_log_level(level_name: str) -> str:
    """Normalize and validate a standard Python logging level name."""
    normalized = level_name.upper().strip()
    valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
    if normalized not in valid_levels:
        raise ValueError(
            f"Invalid log level '{level_name}'. Expected one of {sorted(valid_levels)}."
        )
    return normalized


def load_config(
    config_path: Path | str | None = None,
    *,
    base_dir: Path = PROJECT_ROOT,
    seed_override: int | None = None,
) -> ProjectConfig:
    """Load project configuration from a JSON file and resolve runtime paths.

    Args:
        config_path: Path to a JSON config file. Defaults to ``configs/default.json``.
        base_dir: Project root used to resolve relative paths.
        seed_override: Optional integer seed that overrides the file's seed.

    Returns:
        A validated ``ProjectConfig`` instance with resolved paths.
    """
    resolved_path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not resolved_path.is_absolute():
        resolved_path = base_dir / resolved_path

    if not resolved_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {resolved_path}")

    with resolved_path.open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = json.load(handle)

    raw_paths = raw.get("paths", {})
    raw_logging = raw.get("logging", {})
    raw_ppo = raw.get("ppo", {})

    paths = PathsConfig(
        logs_dir=Path(raw_paths.get("logs_dir", "logs")),
        checkpoints_dir=Path(raw_paths.get("checkpoints_dir", "checkpoints")),
        configs_dir=Path(raw_paths.get("configs_dir", "configs")),
    ).resolve(base_dir)

    log_cfg = LoggingConfig(
        level=_validate_log_level(str(raw_logging.get("level", "INFO"))),
        log_to_file=bool(raw_logging.get("log_to_file", True)),
        log_filename=str(raw_logging.get("log_filename", "racing_ai.log")),
    )

    ppo_cfg = PPOConfig(
        total_timesteps=int(raw_ppo.get("total_timesteps", 60_000)),
        learning_rate=float(raw_ppo.get("learning_rate", 3e-4)),
        n_steps=int(raw_ppo.get("n_steps", 1024)),
        batch_size=int(raw_ppo.get("batch_size", 64)),
        n_epochs=int(raw_ppo.get("n_epochs", 10)),
        gamma=float(raw_ppo.get("gamma", 0.99)),
        gae_lambda=float(raw_ppo.get("gae_lambda", 0.95)),
        clip_range=float(raw_ppo.get("clip_range", 0.2)),
        ent_coef=float(raw_ppo.get("ent_coef", 0.005)),
        vf_coef=float(raw_ppo.get("vf_coef", 0.5)),
        max_grad_norm=float(raw_ppo.get("max_grad_norm", 0.5)),
        net_arch=tuple(int(x) for x in raw_ppo.get("net_arch", [64, 64])),
        eval_freq=int(raw_ppo.get("eval_freq", 5_000)),
        checkpoint_freq=int(raw_ppo.get("checkpoint_freq", 10_000)),
    )

    seed = int(seed_override if seed_override is not None else raw.get("seed", 42))
    if seed < 0:
        raise ValueError(f"Random seed must be non-negative, got {seed}.")

    project_name = str(raw.get("project_name", "autonomous-racing-ai"))

    return ProjectConfig(
        project_name=project_name,
        seed=seed,
        paths=paths,
        logging=log_cfg,
        ppo=ppo_cfg,
    )


def set_global_seed(seed: int) -> np.random.Generator:
    """Set reproducible seeds for Python's ``random`` module and NumPy.

    Args:
        seed: Non-negative integer seed.

    Returns:
        An isolated ``numpy.random.Generator`` initialized with ``seed``.
    """
    if seed < 0:
        raise ValueError(f"Random seed must be non-negative, got {seed}.")
    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)


def setup_logging(
    config: ProjectConfig,
    logger_name: str = "racing_ai",
) -> logging.Logger:
    """Configure console and optional file logging according to ``config``.

    Args:
        config: Loaded ``ProjectConfig`` containing logging and path settings.
        logger_name: Name of the application logger to configure.

    Returns:
        Configured ``logging.Logger`` instance.
    """
    config.ensure_directories()

    logger = logging.getLogger(logger_name)
    logger.setLevel(getattr(logging, config.logging.level))
    logger.propagate = False

    # Close and clear existing handlers so repeated calls (e.g. in tests) stay clean.
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if config.logging.log_to_file:
        log_file = config.paths.logs_dir / config.logging.log_filename
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger
