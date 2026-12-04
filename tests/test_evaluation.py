"""Tests for Phase 6 multi-policy evaluation, CSV export, and Matplotlib plots."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from controllers.baseline_controller import BaselineController
from environment.racing_env import EnvConfig, RacingEnv
from evaluation.evaluate import EvaluationScenario, RandomPolicy, compare_policies
from evaluation.plots import plot_policy_comparison, plot_training_curve


def test_random_policy_is_reproducible_and_within_bounds() -> None:
    """RandomPolicy with identical seeds should produce identical valid actions."""
    env = RacingEnv()
    try:
        obs, _ = env.reset(seed=42)
        p1 = RandomPolicy(env.action_space, seed=10)
        p2 = RandomPolicy(env.action_space, seed=10)
        a1, _ = p1.predict(obs)
        a2, _ = p2.predict(obs)
        np.testing.assert_array_equal(a1, a2)
        assert env.action_space.contains(a1)
    finally:
        env.close()


def test_compare_policies_exports_csv_and_comparison_plot(tmp_path: Path) -> None:
    """compare_policies and plot_policy_comparison should output valid DataFrame, CSV, and PNG."""
    env = RacingEnv()
    try:
        policies = {
            "Random": RandomPolicy(env.action_space, seed=42),
            "Baseline": BaselineController(),
        }
    finally:
        env.close()

    scenarios = [
        EvaluationScenario(name="oval_clean", track_name="oval", num_episodes=1),
        EvaluationScenario(
            name="oval_jitter",
            track_name="oval",
            num_episodes=2,
            reset_options={"lateral_jitter": 1.0, "heading_jitter": 0.05},
        ),
    ]
    csv_path = tmp_path / "results.csv"
    df, summaries = compare_policies(
        policies,
        scenarios=scenarios,
        env_config=EnvConfig(),
        base_seed=42,
        save_csv_path=csv_path,
    )

    assert len(df) == 4
    assert csv_path.is_file()
    loaded = pd.read_csv(csv_path)
    assert set(loaded["policy"]) == {"Random", "Baseline"}
    assert summaries[("oval_clean", "Baseline")].lap_completion_rate == 1.0

    png_path = plot_policy_comparison(df, tmp_path / "comparison.png")
    assert png_path.is_file()
    assert png_path.stat().st_size > 0


def test_plot_training_curve_reads_monitor_csv_and_creates_png(tmp_path: Path) -> None:
    """plot_training_curve should skip SB3 Monitor comment headers and render a PNG."""
    monitor_csv = tmp_path / "monitor.csv"
    monitor_csv.write_text(
        '#{"t_start": 0.0, "env_id": "RacingEnv"}\n'
        "r,l,t\n"
        "-12.5,150,0.5\n"
        "120.0,400,1.2\n"
        "480.0,850,2.5\n",
        encoding="utf-8",
    )

    out_png = plot_training_curve(monitor_csv, tmp_path / "train.png", rolling_window=2)
    assert out_png.is_file()
    assert out_png.stat().st_size > 0
