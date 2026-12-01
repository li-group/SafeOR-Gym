"""Policies and evaluation utilities for multiagent environments."""

from importlib import import_module
from typing import Any

_BASELINE_EXPORTS = frozenset({
    "BacktestForecaster",
    "FixedModelForecaster",
    "ForecastLPController",
    "GreedyController",
    "LLMToolForecaster",
    "RandomController",
    "RandomForecaster",
    "TimeOnlyController",
})
_EVALUATION_EXPORTS = frozenset({
    "TeamResult",
    "cross_play",
    "reward_safety_frontier",
    "run_episode",
})

__all__ = [
    "BacktestForecaster",
    "FixedModelForecaster",
    "ForecastLPController",
    "GreedyController",
    "LLMToolForecaster",
    "RandomController",
    "RandomForecaster",
    "TimeOnlyController",
    "TeamResult",
    "cross_play",
    "reward_safety_frontier",
    "run_episode",
]


def __getattr__(name: str) -> Any:
    if name in _BASELINE_EXPORTS:
        module = import_module("algorithms.multiagent.baselines")
    elif name in _EVALUATION_EXPORTS:
        module = import_module("algorithms.multiagent.evaluation")
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(module, name)
