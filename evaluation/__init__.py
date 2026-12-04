"""Shared evaluation metrics and rollout utilities for controllers and RL agents."""

from __future__ import annotations

from evaluation.evaluate import (
    EvaluationScenario,
    RandomPolicy,
    compare_policies,
    default_scenarios,
)
from evaluation.metrics import (
    EpisodeMetrics,
    EvaluationSummary,
    evaluate_policy,
    run_episode,
    summarize_episodes,
)
from evaluation.plots import plot_policy_comparison, plot_training_curve

__all__ = [
    "EpisodeMetrics",
    "EvaluationScenario",
    "EvaluationSummary",
    "RandomPolicy",
    "compare_policies",
    "default_scenarios",
    "evaluate_policy",
    "plot_policy_comparison",
    "plot_training_curve",
    "run_episode",
    "summarize_episodes",
]
