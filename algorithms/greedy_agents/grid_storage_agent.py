"""Grid-storage greedy dispatch and its existing heuristic baseline."""

from __future__ import annotations

from typing import Any, Callable, Iterable

import numpy as np

from ..environment_base import EnvironmentGreedyAgent, _GridStorageFamily
from ..optimization_agents.energy_common import normalize_action


class GridStorageGreedyAgent(_GridStorageFamily, EnvironmentGreedyAgent):
    """Grid-storage greedy policy with optional candidate and score overrides."""

    policy_family = "greedy"

    def __init__(
        self,
        env: Any,
        candidates: Callable[[Any], Iterable[Any]] | None = None,
        evaluator: Callable[[Any, Any], float] | None = None,
        *,
        tie_tolerance: float = 1e-12,
    ) -> None:
        super().__init__(
            env,
            candidates
            if candidates is not None
            else lambda observation: grid_storage_greedy_candidates(self.env, observation),
            evaluator
            if evaluator is not None
            else lambda _observation, action: _grid_score(self.env, action),
            tie_tolerance=tie_tolerance,
        )


def _grid_generation_cost(env: Any, generator: Any) -> float:
    return float(
        env.GeneratorCost.get((generator, 1), env.GeneratorCost.get((generator, 0), 0.0))
    )


def _grid_action(env: Any) -> np.ndarray:
    demand = np.asarray([env.demand[(bus, env.t)] for bus in env.Buses], dtype=np.float32)
    charge = np.zeros(env.N, dtype=np.float32)
    discharge = np.minimum(demand, np.maximum(env.E - env.E_cap_min, 0.0))
    discharge = np.minimum(
        discharge,
        np.asarray(
            [env.UpperBatteryDischargeRate[bus] for bus in env.Buses], dtype=np.float32
        ),
    )
    residual = np.maximum(demand - discharge, 0.0)
    power = np.zeros(env.G, dtype=np.float32)
    for generator in sorted(env.Generators, key=lambda g: _grid_generation_cost(env, g)):
        bus = env.BusGeneratorLink[generator]
        bus_index = env.bus_idx[bus]
        lower = float(env.GeneratorLowerLimit[generator])
        upper = float(env.GeneratorUpperLimit[generator])
        dispatch = min(max(float(residual[bus_index]), 0.0), upper)
        if dispatch > 0.0:
            dispatch = max(dispatch, lower)
        power[env.gen_idx[generator]] = dispatch
        residual[bus_index] = max(residual[bus_index] - dispatch, 0.0)
    shed = residual
    theta = np.zeros(max(env.N - 1, 0), dtype=np.float32)
    physical = np.concatenate([power, charge, discharge, shed, theta])
    return normalize_action(physical, env.amin, env.amax)


def _grid_score(env: Any, action: Any) -> float:
    physical = (np.asarray(action) + 1.0) / 2.0 * (env.amax - env.amin) + env.amin
    power = physical[:env.G]
    shed = physical[env.G + 2 * env.N : env.G + 3 * env.N]
    cost = sum(
        _grid_generation_cost(env, generator) * float(power[index])
        for index, generator in enumerate(env.Generators)
    )
    return -(cost + float(env.Kls) * np.sum(shed))


def grid_storage_greedy_candidates(
    env: Any, _observation: Any = None
) -> Iterable[np.ndarray]:
    """Return storage-first dispatch and no-storage alternatives."""

    primary = _grid_action(env)
    fallback = primary.copy()
    discharge_start = env.G + env.N
    fallback[discharge_start : discharge_start + env.N] = -1.0
    return (primary, fallback)


def grid_storage_greedy_action(env: Any, observation: Any = None) -> np.ndarray:
    """Dispatch available storage before the least-cost generators."""

    return GridStorageGreedyAgent(env).act(observation)


def make_grid_storage_greedy_agent(env: Any) -> GridStorageGreedyAgent:
    return GridStorageGreedyAgent(env)


__all__ = [
    "GridStorageGreedyAgent",
    "grid_storage_greedy_action",
    "grid_storage_greedy_candidates",
    "make_grid_storage_greedy_agent",
]
