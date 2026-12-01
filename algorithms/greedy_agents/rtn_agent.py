"""RTN greedy adapters and the existing network baseline."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..environment_base import EnvironmentGreedyAgent, _RTNFamily
from .network_common import normalise, one_candidate_agent, product_demand


class RTNGreedyAgent(_RTNFamily, EnvironmentGreedyAgent):
    """RTN greedy policy with injected candidate batches and scoring."""

    policy_family = "greedy"


def rtn_greedy_action(env: Any, _observation: Any = None) -> np.ndarray:
    """Select feasible RTN batches that cover visible product demand."""

    remaining = product_demand(env)
    action = np.full(env.num_tasks, -1.0, dtype=np.float32)
    for index, _task in enumerate(env.task_names):
        stoich = env.task_stoichs[index]
        output = next(
            (
                product
                for product in env.products
                if stoich.get(product, 0.0) > 0.0 and remaining.get(product, 0.0) > 0.0
            ),
            None,
        )
        if output is None:
            continue
        output_rate = float(stoich[output])
        lower = float(env.min_batch[index])
        upper = float(env.max_batch[index])
        batch = min(upper, remaining[output] / max(output_rate, 1e-12))
        for resource, coefficient in stoich.items():
            if coefficient < 0.0 and resource in env.materials:
                resource_index = env.resources.index(resource)
                available = max(
                    0.0,
                    float(env.inventory[resource_index] - env.lower_bounds[resource_index]),
                )
                batch = min(batch, available / abs(float(coefficient)))
        if batch >= max(lower, 1e-6):
            action[index] = normalise(batch, lower, upper)
            remaining[output] = max(0.0, remaining[output] - batch * output_rate)
    return action


def make_rtn_greedy_agent(env: Any):
    return one_candidate_agent(lambda observation: rtn_greedy_action(env, observation))


__all__ = ["RTNGreedyAgent", "make_rtn_greedy_agent", "rtn_greedy_action"]
