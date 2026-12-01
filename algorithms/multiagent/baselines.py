"""Forecaster and controller baselines operating on public observations."""

from __future__ import annotations

import json
from typing import Any, Callable

import numpy as np
from scipy.optimize import linprog

from environments.multiagent.tools import TOOL_NAMES


class FixedModelForecaster:
    def __init__(self, model: str = "gaussian") -> None:
        self.index = TOOL_NAMES.index(model)

    def act(self, observation: dict) -> int:
        if observation["queried"][self.index]:
            return 4 + self.index
        return self.index


class BacktestForecaster:
    """Probe two candidate tools, then select lower rolling-origin MAE."""

    def __init__(self, models: tuple[str, str] = ("gaussian", "sarima")) -> None:
        if len(set(models)) != 2:
            raise ValueError("backtest selector needs two distinct models")
        self.indices = tuple(TOOL_NAMES.index(model) for model in models)

    def act(self, observation: dict) -> int:
        for index in self.indices:
            if not observation["queried"][index]:
                return index
        return 4 + min(self.indices, key=lambda index: observation["tool_backtest_mae"][index])


class LLMToolForecaster:
    """Provider-neutral tool choice; backend returns {"command": 0..7}."""

    def __init__(self, backend: Callable[[str], Any]) -> None:
        self.backend = backend

    def act(self, observation: dict) -> int:
        payload = {
            "tool_names": TOOL_NAMES,
            "commands": "0-3 query model; 4-7 publish a previously queried model",
            "history": observation["history"].tolist(),
            "exact_demand": observation["exact_demand"].tolist(),
            "queried": observation["queried"].tolist(),
            "backtest_mae": observation["tool_backtest_mae"].tolist(),
            "available_commands": np.flatnonzero(observation["action_mask"]).tolist(),
        }
        response = self.backend(json.dumps(payload))
        if isinstance(response, str):
            response = json.loads(response)
        command = int(response["command"])
        if command != response["command"] or not 0 <= command < 8 or not observation["action_mask"][command]:
            raise ValueError("LLM returned an unavailable forecasting command")
        return command


class RandomForecaster:
    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, observation: dict) -> int:
        valid = np.flatnonzero(observation["action_mask"])
        return int(self.rng.choice(valid))


class RandomController:
    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, observation: dict) -> np.ndarray:
        return self.rng.uniform(-1.0, 1.0, len(observation["route_capacity"])).astype(np.float32)


class TimeOnlyController:
    """A fixed action that ignores operational state and forecasts."""

    def act(self, observation: dict) -> np.ndarray:
        return np.full(len(observation["route_capacity"]), -1.0, dtype=np.float32)


def _required_by_destination(observation: dict) -> np.ndarray:
    demand = np.asarray(observation["forecast"], dtype=np.float64)
    destinations = np.asarray(observation["destination_index"])
    leads = np.asarray(observation["lead_times"])
    inventory = np.asarray(observation["on_hand"], dtype=np.float64)
    pipeline = np.asarray(observation["pipeline"], dtype=np.float64)
    required = np.zeros(len(destinations), dtype=np.float64)
    for index, destination in enumerate(destinations):
        lookahead = min(demand.shape[1], int(leads[index]) + 3)
        required[index] = max(
            0.0,
            float(np.sum(demand[:, :lookahead])) - float(inventory[destination]) - float(pipeline[index].sum()),
        )
    return required


class GreedyController:
    def act(self, observation: dict) -> np.ndarray:
        required = _required_by_destination(observation)
        destinations = np.asarray(observation["destination_index"])
        capacities = np.asarray(observation["route_capacity"], dtype=np.float64)
        physical = np.zeros_like(capacities)
        for destination in np.unique(destinations):
            indices = np.flatnonzero(destinations == destination)
            target = max(required[indices]) / len(indices)
            physical[indices] = np.minimum(capacities[indices], target)
        return (2.0 * physical / capacities - 1.0).astype(np.float32)


class ForecastLPController:
    """Optimize a lead-time inventory target from the published forecast."""

    def act(self, observation: dict) -> np.ndarray:
        required = _required_by_destination(observation)
        destinations = np.asarray(observation["destination_index"])
        capacities = np.asarray(observation["route_capacity"], dtype=np.float64)
        groups = np.unique(destinations)
        count = len(capacities)
        matrix = np.zeros((len(groups), count + len(groups)))
        rhs = np.zeros(len(groups))
        for group_index, destination in enumerate(groups):
            indices = np.flatnonzero(destinations == destination)
            matrix[group_index, indices] = -1.0
            matrix[group_index, count + group_index] = -1.0
            rhs[group_index] = -max(required[indices])
        result = linprog(
            np.r_[np.linspace(0.01, 0.02, count), np.full(len(groups), 10.0)],
            A_ub=matrix,
            b_ub=rhs,
            bounds=[(0.0, float(capacity)) for capacity in capacities] + [(0.0, None)] * len(groups),
            method="highs",
        )
        if not result.success:
            raise RuntimeError(f"forecast inventory LP failed: {result.message}")
        return (2.0 * result.x[:count] / capacities - 1.0).astype(np.float32)


__all__ = [
    "BacktestForecaster", "FixedModelForecaster", "ForecastLPController", "GreedyController",
    "LLMToolForecaster", "RandomController", "RandomForecaster", "TimeOnlyController",
]
