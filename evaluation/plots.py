"""Matplotlib plotting utilities for PPO training curves and policy comparisons."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_training_curve(
    monitor_csv_path: Path | str,
    output_path: Path | str,
    *,
    rolling_window: int = 10,
) -> Path:
    """Plot episode rewards over cumulative training timesteps from an SB3 Monitor CSV."""
    csv_path = Path(monitor_csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Monitor CSV not found: {csv_path}")

    df = pd.read_csv(csv_path, comment="#")
    if df.empty or "r" not in df.columns or "l" not in df.columns:
        raise ValueError(f"Monitor CSV '{csv_path}' does not contain valid episode rows.")

    timesteps = df["l"].cumsum().to_numpy()
    rewards = df["r"].to_numpy()
    rolling = df["r"].rolling(window=max(1, rolling_window), min_periods=1).mean().to_numpy()

    fig, ax = plt.subplots(figsize=(9, 5), dpi=130)
    ax.plot(timesteps, rewards, color="#9ecae1", alpha=0.55, linewidth=1.0, label="Episode reward")
    ax.plot(
        timesteps,
        rolling,
        color="#08519c",
        linewidth=2.2,
        label=f"Rolling mean ({rolling_window} episodes)",
    )
    ax.set_title("PPO Training Progress — Episode Reward vs. Timesteps")
    ax.set_xlabel("Training Timesteps")
    ax.set_ylabel("Episode Reward")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right")
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_policy_comparison(
    comparison_df: pd.DataFrame,
    output_path: Path | str,
) -> Path:
    """Create grouped bar charts comparing policies across evaluation scenarios."""
    if comparison_df.empty:
        raise ValueError("comparison_df must not be empty.")

    scenarios = list(dict.fromkeys(comparison_df["scenario"].tolist()))
    policies = list(dict.fromkeys(comparison_df["policy"].tolist()))
    x = np.arange(len(scenarios), dtype=np.float64)
    bar_width = 0.8 / max(1, len(policies))

    metric_specs = [
        ("lap_completion_rate", "Lap Completion (%)", 100.0),
        ("mean_lap_time_s", "Mean Lap Time (s)", 1.0),
        ("mean_avg_speed_mps", "Average Speed (m/s)", 1.0),
        ("mean_off_track_rate", "Off-Track Rate (%)", 100.0),
        ("mean_reward", "Mean Episode Reward", 1.0),
        ("mean_abs_steer_delta", "Steer Roughness (|dSteer|)", 1.0),
    ]

    colors = ["#bdbdbd", "#2b8cbe", "#e34a33", "#31a354"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), dpi=130)
    axes_flat = axes.flatten()

    for ax, (col, ylabel, scale) in zip(axes_flat, metric_specs):
        for idx, policy_name in enumerate(policies):
            vals = []
            for scen in scenarios:
                sub = comparison_df[
                    (comparison_df["scenario"] == scen)
                    & (comparison_df["policy"] == policy_name)
                ]
                raw_val = sub[col].iloc[0] if not sub.empty else np.nan
                vals.append(0.0 if pd.isna(raw_val) else float(raw_val) * scale)

            offset = (idx - 0.5 * (len(policies) - 1)) * bar_width
            bars = ax.bar(
                x + offset,
                vals,
                width=bar_width * 0.92,
                color=colors[idx % len(colors)],
                label=policy_name,
            )
            # Mark uncompleted lap times explicitly so zero height isn't misread as 0s.
            if col == "mean_lap_time_s":
                for bar, scen in zip(bars, scenarios):
                    sub = comparison_df[
                        (comparison_df["scenario"] == scen)
                        & (comparison_df["policy"] == policy_name)
                    ]
                    if sub.empty or pd.isna(sub[col].iloc[0]):
                        ax.text(
                            bar.get_x() + bar.get_width() / 2.0,
                            0.5,
                            "N/A",
                            ha="center",
                            va="bottom",
                            fontsize=7,
                            rotation=90,
                        )

        ax.set_title(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(scenarios, rotation=18, ha="right", fontsize=8)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(policies), frameon=True)
    fig.suptitle("Autonomous Racing Policy Comparison", fontsize=14, y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out
