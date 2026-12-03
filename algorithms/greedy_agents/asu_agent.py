"""Bounded greedy policies for air-separation-unit production scheduling."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from ..environment_base import EnvironmentGreedyAgent, _ASUFamily


class ASUGreedyAgent(_ASUFamily, EnvironmentGreedyAgent):
    """ASU greedy adapter using caller-supplied candidates and scores."""

    policy_family = "greedy"


def _asu_candidates(env: Any) -> Iterable[np.ndarray]:
    zeros = np.zeros(env.action_space.shape, dtype=np.float32)
    yield zeros
    for index in range(env.row_liqprod):
        action = zeros.copy()
        action[index] = 1.0
        yield action
    yield np.full(env.action_space.shape, 1.0 / env.row_liqprod, dtype=np.float32)


def make_asu_greedy_agent(env: Any) -> ASUGreedyAgent:
    """Build the built-in one-step ASU policy."""

    physical_env = getattr(env, "legacy_env", env)

    def score(_observation: Any, action: np.ndarray) -> float:
        weights = np.asarray(action, dtype=float)
        total = weights.sum()
        normalized = weights / total if total > 0 else weights
        production = normalized @ np.asarray(physical_env.extreme_points_liqp, dtype=float)
        price = float(np.asarray(physical_env.state["electricity_prices"]).reshape(-1)[0])
        demand = np.asarray(physical_env.state["demand"], dtype=float)[:, 0]
        inventory = np.asarray(physical_env.IV, dtype=float)
        shortfall = np.maximum(demand - inventory - production, 0.0).sum()
        operating_cost = (
            physical_env.unit_prod_cost * production.sum()
            + (physical_env.fixed_cost if total > 0 else 0.0)
        ) * price
        return -float(operating_cost + physical_env.Penalty_demand * shortfall)

    return ASUGreedyAgent(
        env,
        lambda _observation: _asu_candidates(physical_env),
        score,
    )


def greedy_asu_action(env: Any, observation: Any = None) -> np.ndarray:
    """Return one bounded action from the built-in ASU greedy policy."""

    return np.asarray(make_asu_greedy_agent(env).act(observation), dtype=np.float32)


__all__ = ["ASUGreedyAgent", "greedy_asu_action", "make_asu_greedy_agent"]
