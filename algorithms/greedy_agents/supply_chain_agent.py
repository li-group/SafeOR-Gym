"""Supply-chain greedy adapters and the existing network baseline."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..environment_base import EnvironmentGreedyAgent, _SupplyChainFamily
from .network_common import normalise, one_candidate_agent


class SupplyChainGreedyAgent(_SupplyChainFamily, EnvironmentGreedyAgent):
    """Supply-chain greedy policy with injected candidate and scoring callbacks."""

    policy_family = "greedy"


def supply_chain_greedy_action(env: Any, _observation: Any = None) -> np.ndarray:
    """Order enough upstream material for the next visible retailer demand."""

    inventory = env.state.get("on_hand_inventory", {})
    demand_window = env.state.get("demand_window", {})
    backlog = env.state.get("backlog", {})
    need_at_node = {}
    for route in env.retailer_routes:
        demand = demand_window.get(route, [0.0])
        need_at_node[route[0]] = need_at_node.get(route[0], 0.0) + max(
            0.0,
            float(demand[0] if demand else 0.0) + float(backlog.get(route, 0.0)),
        )

    for node in sorted(env.main_nodes, reverse=True):
        children = env.j_out.get(node, [])
        if children:
            need_at_node[node] = max(
                need_at_node.get(node, 0.0),
                sum(need_at_node.get(child, 0.0) for child in children),
            )

    action = np.full(len(env.reordering_routes), -1.0, dtype=np.float32)
    incoming = {}
    for route in env.reordering_routes:
        incoming.setdefault(route[1], []).append(route)
    for index, route in enumerate(env.reordering_routes):
        destination = route[1]
        routes = incoming.get(destination, [route])
        target = max(
            0.0,
            (need_at_node.get(destination, 0.0) - float(inventory.get(destination, 0.0)))
            / max(1, len(routes)),
        )
        capacity = float(env.reordering_route_capacity[route])
        action[index] = normalise(min(target, capacity), 0.0, capacity)
    return action


def make_supply_chain_greedy_agent(env: Any):
    return one_candidate_agent(
        lambda observation: supply_chain_greedy_action(env, observation)
    )


__all__ = [
    "SupplyChainGreedyAgent",
    "make_supply_chain_greedy_agent",
    "supply_chain_greedy_action",
]
