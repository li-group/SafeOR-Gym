"""Shared helpers for one-step network-family baseline agents."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from .base import GreedyAgent


def normalise(value: float, lower: float, upper: float) -> float:
    if upper <= lower + 1e-12:
        return -1.0
    return float(np.clip(2.0 * (value - lower) / (upper - lower) - 1.0, -1.0, 1.0))


def product_demand(env: Any) -> dict[str, float]:
    current = np.asarray(env._compute_current_demand(), dtype=float)
    return {
        product: max(0.0, -float(current[index]))
        for index, product in enumerate(env.products)
    }


def one_candidate_agent(action_factory: Callable[[Any], np.ndarray]) -> GreedyAgent:
    """Wrap a deterministic environment callback in the generic greedy API."""

    return GreedyAgent(
        lambda observation: (action_factory(observation),),
        lambda _observation, action: float(np.sum(np.asarray(action, dtype=float))),
    )


__all__ = ["normalise", "one_candidate_agent", "product_demand"]
