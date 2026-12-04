"""Tests for Phase 1 project foundation: imports, config, seeding, logging, and CLI."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pytest

import main as app_main
from training.config import (
    PROJECT_ROOT,
    ProjectConfig,
    load_config,
    set_global_seed,
    setup_logging,
)


def _close_logger(logger: logging.Logger) -> None:
    """Close and detach all handlers so Windows temp directories can be cleaned up."""
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()


def test_default_config_loads_and_resolves_paths() -> None:
    """Default configuration file should exist, parse cleanly, and resolve paths."""
    config = load_config()

    assert isinstance(config, ProjectConfig)
    assert config.project_name == "autonomous-racing-ai"
    assert config.seed == 42
    assert config.paths.logs_dir == PROJECT_ROOT / "logs"
    assert config.paths.checkpoints_dir == PROJECT_ROOT / "checkpoints"
    assert config.paths.configs_dir == PROJECT_ROOT / "configs"
    assert config.logging.level == "INFO"


def test_load_config_respects_seed_override_and_custom_base(tmp_path: Path) -> None:
    """Config loader should support isolated base directories and seed overrides."""
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    cfg_file = cfg_dir / "custom.json"
    cfg_file.write_text(
        json.dumps(
            {
                "project_name": "test-racer",
                "seed": 7,
                "paths": {
                    "logs_dir": "custom_logs",
                    "checkpoints_dir": "custom_ckpt",
                    "configs_dir": "configs",
                },
                "logging": {
                    "level": "debug",
                    "log_to_file": False,
                    "log_filename": "test.log",
                },
            }
        ),
        encoding="utf-8",
    )

    config = load_config(cfg_file, base_dir=tmp_path, seed_override=99)

    assert config.project_name == "test-racer"
    assert config.seed == 99
    assert config.logging.level == "DEBUG"
    assert config.paths.logs_dir == tmp_path / "custom_logs"
    assert config.paths.checkpoints_dir == tmp_path / "custom_ckpt"


def test_invalid_seed_and_log_level_raise_value_error(tmp_path: Path) -> None:
    """Invalid configuration values should fail fast with clear ValueErrors."""
    bad_cfg = tmp_path / "bad.json"
    bad_cfg.write_text(json.dumps({"logging": {"level": "VERBOSE"}}), encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid log level"):
        load_config(bad_cfg, base_dir=tmp_path)

    with pytest.raises(ValueError, match="non-negative"):
        set_global_seed(-1)


def test_global_seed_produces_reproducible_numpy_streams() -> None:
    """Calling set_global_seed with the same seed should yield identical random arrays."""
    rng_a = set_global_seed(123)
    seq_a = rng_a.normal(size=5)
    legacy_a = np.random.rand(3)

    rng_b = set_global_seed(123)
    seq_b = rng_b.normal(size=5)
    legacy_b = np.random.rand(3)

    np.testing.assert_array_equal(seq_a, seq_b)
    np.testing.assert_array_equal(legacy_a, legacy_b)


def test_setup_logging_creates_directories_and_writes_log_file(tmp_path: Path) -> None:
    """Logging setup should create runtime directories and persist log messages."""
    cfg_file = tmp_path / "cfg.json"
    cfg_file.write_text(
        json.dumps(
            {
                "seed": 42,
                "logging": {
                    "level": "INFO",
                    "log_to_file": True,
                    "log_filename": "unit_test.log",
                },
            }
        ),
        encoding="utf-8",
    )
    config = load_config(cfg_file, base_dir=tmp_path)
    logger = setup_logging(config, logger_name="racing_ai_test")
    try:
        logger.info("Foundation test message")
        log_path = config.paths.logs_dir / "unit_test.log"
        assert config.paths.checkpoints_dir.is_dir()
        assert log_path.is_file()
        assert "Foundation test message" in log_path.read_text(encoding="utf-8")
    finally:
        _close_logger(logger)


def test_main_entry_point_runs_cleanly(tmp_path: Path) -> None:
    """main.main() should exit with code 0 when given a valid config."""
    cfg_file = tmp_path / "main_cfg.json"
    cfg_file.write_text(
        json.dumps(
            {
                "seed": 11,
                "paths": {
                    "logs_dir": str(tmp_path / "logs"),
                    "checkpoints_dir": str(tmp_path / "checkpoints"),
                    "configs_dir": str(tmp_path / "configs"),
                },
                "logging": {
                    "level": "INFO",
                    "log_to_file": True,
                    "log_filename": "cli.log",
                },
            }
        ),
        encoding="utf-8",
    )

    exit_code = app_main.main(["--config", str(cfg_file), "--seed", "21"])
    _close_logger(logging.getLogger("racing_ai"))

    assert exit_code == 0
    assert (tmp_path / "logs" / "cli.log").is_file()
