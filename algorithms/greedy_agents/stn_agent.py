"""STN greedy adapters and the existing network baseline."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..environment_base import EnvironmentGreedyAgent, _STNFamily
from .network_common import normalise, one_candidate_agent, product_demand


class STNGreedyAgent(_STNFamily, EnvironmentGreedyAgent):
    """STN greedy policy with injected task/equipment candidates and score."""

    policy_family = "greedy"


def stn_greedy_action(env: Any, _observation: Any = None) -> np.ndarray:
    """Select feasible STN task/equipment batches for visible demand."""

    remaining = product_demand(env)
    action = np.full(env.num_tasks * len(env.equipments), -1.0, dtype=np.float32)
    for task_index, _task in enumerate(env.task_names):
        stoich = env.task_stoichs[task_index]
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
        equipment_index = next(
            (env.equipments.index(equipment) for equipment in env.task_equipments[task_index]),
            None,
        )
        if equipment_index is None:
            continue
        lower = float(env.min_batch[task_index, equipment_index])
        upper = float(env.max_batch[task_index, equipment_index])
        if upper <= lower + 1e-12:
            continue
        batch = min(upper, remaining[output] / max(float(stoich[output]), 1e-12))
        for resource, coefficient in stoich.items():
            if coefficient < 0.0 and resource in env.materials:
                resource_index = env.resources.index(resource)
                available = max(
                    0.0,
                    float(env.inventory[resource_index] - env.lower_bounds[resource_index]),
                )
                batch = min(batch, available / abs(float(coefficient)))
        if batch >= max(lower, 1e-6):
            action[task_index * len(env.equipments) + equipment_index] = normalise(
                batch, lower, upper
            )
            remaining[output] = max(
                0.0, remaining[output] - batch * float(stoich[output])
            )
    return action


def make_stn_greedy_agent(env: Any):
    return one_candidate_agent(lambda observation: stn_greedy_action(env, observation))


__all__ = ["STNGreedyAgent", "make_stn_greedy_agent", "stn_greedy_action"]
