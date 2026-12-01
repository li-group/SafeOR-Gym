"""Bounded greedy policies for integrated GASU scheduling and maintenance."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from ..environment_base import EnvironmentGreedyAgent, _GASUFamily


class GASUGreedyAgent(_GASUFamily, EnvironmentGreedyAgent):
    """GASU greedy adapter using caller-supplied candidates and scores."""

    policy_family = "greedy"


def _gasu_candidates(env: Any) -> Iterable[np.ndarray]:
    n = len(env.compressors)
    zero = np.zeros(2 * n + 1, dtype=np.float32)
    yield zero
    demand = float(env.demand_array[min(env.current_day, len(env.demand_array) - 1)])
    for index in range(n):
        action = zero.copy()
        compressor = list(env.compressors.values())[index]
        action[n + index] = np.clip(demand / max(float(compressor.capacity), 1e-9), 0.0, 1.0)
        yield action
    all_on = zero.copy()
    for index in range(n):
        all_on[n + index] = 1.0
    yield all_on
    purchase = zero.copy()
    purchase[-1] = np.clip(demand / max(float(env.max_purchase_quantity), 1e-9), 0.0, 1.0)
    yield purchase


def make_gasu_greedy_agent(env: Any) -> GASUGreedyAgent:
    """Build a demand-aware one-step GASU production/maintenance policy."""

    physical_env = getattr(env, "legacy_env", env)

    def score(_observation: Any, action: np.ndarray) -> float:
        n = len(physical_env.compressors)
        action = np.asarray(action, dtype=float)
        production = sum(
            action[n + index] * float(comp.capacity)
            for index, comp in enumerate(physical_env.compressors.values())
        )
        purchase = action[-1] * float(physical_env.max_purchase_quantity)
        day = min(physical_env.current_day, len(physical_env.demand_array) - 1)
        demand = float(physical_env.demand_array[day])
        price = float(physical_env.price_array[min(physical_env.current_day, len(physical_env.price_array) - 1)])
        energy_cost = sum(
            action[n + index] * float(comp.capacity) * float(comp.specific_energy) * price
            for index, comp in enumerate(physical_env.compressors.values())
        )
        purchase_cost = purchase * float(physical_env.external_purchase_price)
        mismatch = abs(demand - production - purchase)
        return -float(
            energy_cost + purchase_cost + physical_env.Penalty_demand * mismatch
        )

    return GASUGreedyAgent(
        env,
        lambda _observation: _gasu_candidates(physical_env),
        score,
    )


def greedy_gasu_action(env: Any, observation: Any = None) -> np.ndarray:
    """Return one bounded action from the built-in GASU greedy policy."""

    return np.asarray(make_gasu_greedy_agent(env).act(observation), dtype=np.float32)


__all__ = ["GASUGreedyAgent", "greedy_gasu_action", "make_gasu_greedy_agent"]
