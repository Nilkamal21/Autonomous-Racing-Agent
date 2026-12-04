"""Checkpoint management for saving, loading, and resuming PPO models."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from stable_baselines3 import PPO


class ModelManager:
    """Manages PPO ``.zip`` checkpoints inside a project checkpoints directory."""

    LATEST_FILENAME = "ppo_latest.zip"
    BEST_FILENAME = "ppo_best.zip"

    def __init__(self, checkpoints_dir: Path | str) -> None:
        self.checkpoints_dir: Path = Path(checkpoints_dir)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)

    @property
    def latest_path(self) -> Path:
        """Path to the most recently saved model checkpoint."""
        return self.checkpoints_dir / self.LATEST_FILENAME

    @property
    def best_path(self) -> Path:
        """Path to the highest-scoring evaluation checkpoint."""
        return self.checkpoints_dir / self.BEST_FILENAME

    def save(self, model: "PPO", path: Path | str) -> Path:
        """Save a PPO model to ``path`` (adding ``.zip`` if omitted) and return it."""
        target = Path(path)
        if not target.is_absolute():
            target = self.checkpoints_dir / target
        target.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(target))
        return target if target.suffix == ".zip" else target.with_suffix(".zip")

    def save_latest(self, model: "PPO") -> Path:
        """Save ``model`` as the latest checkpoint."""
        return self.save(model, self.latest_path)

    def save_best(self, model: "PPO") -> Path:
        """Save ``model`` as the best evaluation checkpoint."""
        return self.save(model, self.best_path)

    def list_checkpoints(self) -> list[Path]:
        """Return all ``.zip`` checkpoints sorted by modification time (newest last)."""
        return sorted(
            self.checkpoints_dir.glob("*.zip"),
            key=lambda p: p.stat().st_mtime,
        )

    def resolve_checkpoint(self, identifier: Path | str = "best") -> Path:
        """Resolve ``'best'``, ``'latest'``, or a file path into an existing checkpoint."""
        if isinstance(identifier, str):
            lowered = identifier.strip().lower()
            if lowered == "best":
                if self.best_path.exists():
                    return self.best_path
                if self.latest_path.exists():
                    return self.latest_path
                raise FileNotFoundError(
                    f"No best or latest checkpoint found in {self.checkpoints_dir}."
                )
            if lowered == "latest":
                if self.latest_path.exists():
                    return self.latest_path
                raise FileNotFoundError(
                    f"Latest checkpoint not found: {self.latest_path}"
                )

        candidate = Path(identifier)
        if not candidate.exists() and not candidate.is_absolute():
            in_dir = self.checkpoints_dir / candidate
            if in_dir.exists():
                candidate = in_dir
        if not candidate.exists():
            raise FileNotFoundError(f"Checkpoint file not found: {candidate}")
        return candidate
