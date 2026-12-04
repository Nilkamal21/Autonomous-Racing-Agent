"""Multi-policy evaluation across starting conditions and track layouts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import gymnasium as gym
import numpy as np
import pandas as pd

from environment.racing_env import EnvConfig, RacingEnv
from environment.track import Track
from evaluation.metrics import EvaluationSummary, PolicyProtocol, evaluate_policy


class RandomPolicy:
    """Reproducible random baseline sampling uniformly from a Box action space."""

    def __init__(self, action_space: gym.spaces.Box, seed: int = 42) -> None:
        self.low = np.asarray(action_space.low, dtype=np.float32)
        self.high = np.asarray(action_space.high, dtype=np.float32)
        self._rng = np.random.default_rng(seed)

    def predict(
        self, observation: np.ndarray, deterministic: bool = True
    ) -> tuple[np.ndarray, None]:
        """Sample a random valid continuous action independent of ``observation``."""
        del observation, deterministic
        action = self._rng.uniform(self.low, self.high).astype(np.float32)
        return action, None


@dataclass(frozen=True)
class EvaluationScenario:
    """Defines a track layout and start-condition configuration for evaluation."""

    name: str
    track_name: str
    num_episodes: int = 5
    reset_options: dict[str, Any] | None = None


def default_scenarios(num_episodes: int = 5) -> list[EvaluationScenario]:
    """Return clean and jittered evaluation scenarios across both track layouts."""
    jitter = {"lateral_jitter": 1.5, "heading_jitter": 0.1}
    return [
        EvaluationScenario(
            name="circuit_clean",
            track_name="circuit",
            num_episodes=1,
            reset_options=None,
        ),
        EvaluationScenario(
            name="circuit_jitter",
            track_name="circuit",
            num_episodes=num_episodes,
            reset_options=jitter,
        ),
        EvaluationScenario(
            name="oval_clean",
            track_name="oval",
            num_episodes=1,
            reset_options=None,
        ),
        EvaluationScenario(
            name="oval_jitter",
            track_name="oval",
            num_episodes=num_episodes,
            reset_options=jitter,
        ),
    ]


def _make_track(track_name: str) -> Track:
    if track_name == "oval":
        return Track.create_oval()
    if track_name == "circuit":
        return Track.create_default_circuit()
    raise ValueError(f"Unsupported track_name '{track_name}'. Expected 'circuit' or 'oval'.")


def compare_policies(
    policies: dict[str, PolicyProtocol],
    scenarios: Sequence[EvaluationScenario] | None = None,
    *,
    env_config: EnvConfig | None = None,
    base_seed: int = 42,
    save_csv_path: Path | str | None = None,
) -> tuple[pd.DataFrame, dict[tuple[str, str], EvaluationSummary]]:
    """Benchmark multiple policies identically across scenarios without training updates."""
    if not policies:
        raise ValueError("policies dictionary must not be empty.")

    active_scenarios = list(scenarios) if scenarios is not None else default_scenarios()
    rows: list[dict[str, Any]] = []
    summaries: dict[tuple[str, str], EvaluationSummary] = {}

    for scenario in active_scenarios:
        env = RacingEnv(track=_make_track(scenario.track_name), config=env_config)
        try:
            for policy_name, policy in policies.items():
                summary = evaluate_policy(
                    env,
                    policy,
                    num_episodes=scenario.num_episodes,
                    base_seed=base_seed,
                    reset_options=scenario.reset_options,
                    deterministic=True,
                )
                summaries[(scenario.name, policy_name)] = summary
                row = {
                    "scenario": scenario.name,
                    "track": scenario.track_name,
                    "policy": policy_name,
                    **summary.to_dict(),
                }
                rows.append(row)
        finally:
            env.close()

    df = pd.DataFrame(rows)
    if save_csv_path is not None:
        out_path = Path(save_csv_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)

    return df, summaries
