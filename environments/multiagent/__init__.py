"""World definitions for the supply-chain forecaster/controller benchmark."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .env import SupplyChainForecastAECEnv, make_supply_chain_forecast_env
from .scenarios import DemandScenario, generate_scenario, split_seed
from .tools import LEADS, TOOL_NAMES, ToolResult, pretrained_lstm, run_tool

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
    "DemandScenario",
    "LEADS",
    "SupplyChainForecastAECEnv",
    "TOOL_NAMES",
    "ToolResult",
    "generate_scenario",
    "make_supply_chain_forecast_env",
    "pretrained_lstm",
    "run_tool",
    "split_seed",
]


def __getattr__(name: str) -> Any:
    """Load pre-split convenience imports only when a caller requests them."""

    if name in _BASELINE_EXPORTS:
        module = import_module("algorithms.multiagent.baselines")
    elif name in _EVALUATION_EXPORTS:
        module = import_module("algorithms.multiagent.evaluation")
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(module, name)
