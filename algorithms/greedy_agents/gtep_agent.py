"""GTEP greedy policy and its existing demand-covering baseline."""

from __future__ import annotations

from typing import Any, Callable, Iterable

import numpy as np

from ..environment_base import EnvironmentGreedyAgent, _GTEPFamily
from ..optimization_agents.energy_common import normalize_action


class GTEPGreedyAgent(_GTEPFamily, EnvironmentGreedyAgent):
    """GTEP greedy policy with optional candidate and score overrides."""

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
            else lambda observation: gtep_greedy_candidates(self.env, observation),
            evaluator
            if evaluator is not None
            else lambda _observation, action: _gtep_score(self.env, action),
            tie_tolerance=tie_tolerance,
        )


def _gtep_action(env: Any, *, conservative: bool = False) -> np.ndarray:
    physical = np.zeros(len(env.mapping_act), dtype=np.float32)
    current = env.state.get("num_gen", {})
    demand = {
        region: float(env.state.get("Dem", {}).get((region, 0), 0.0))
        for region in env.regions
    }
    installed = {
        region: sum(
            float(current.get((generator, region), 0.0)) * float(env.gencap[generator])
            for generator in env.generators
        )
        for region in env.regions
    }
    generator_order = sorted(
        env.generators,
        key=lambda generator: float(env.installcost["generators"][generator])
        / max(float(env.gencap[generator]), 1e-12),
    )
    additions = {
        (generator, region): 0.0
        for generator in env.generators
        for region in env.regions
    }
    for region in env.regions:
        deficit = max(demand[region] - installed[region], 0.0)
        if conservative:
            deficit *= 1.15
        for generator in generator_order:
            available = max(
                float(env.maxgen[generator][region])
                - float(current.get((generator, region), 0.0))
                - additions[(generator, region)],
                0.0,
            )
            count = min(
                available,
                np.ceil(deficit / max(float(env.gencap[generator]), 1e-12)),
            )
            additions[(generator, region)] += count
            deficit = max(deficit - count * float(env.gencap[generator]), 0.0)
            if deficit <= 1e-9:
                break

    for index, path in env.mapping_act:
        if path[0] == "addgen":
            physical[index] = additions[(path[1], path[2])]
        elif path[0] in ("powflow", "pow_flow"):
            physical[index] = 0.0
    return normalize_action(physical, env.action_low, env.action_high)


def _gtep_score(env: Any, action: Any) -> float:
    action = np.asarray(action)
    decoded = (action + 1.0) / 2.0 * (env.action_high - env.action_low) + env.action_low
    install_cost = 0.0
    capacity = {region: 0.0 for region in env.regions}
    for index, path in env.mapping_act:
        if path[0] == "addgen":
            amount = max(float(decoded[index]), 0.0)
            install_cost += amount * float(env.installcost["generators"][path[1]])
            capacity[path[2]] += amount * float(env.gencap[path[1]])
    for region in env.regions:
        existing = sum(
            float(env.state["num_gen"].get((generator, region), 0.0))
            * float(env.gencap[generator])
            for generator in env.generators
        )
        demand = float(env.state["Dem"].get((region, 0), 0.0))
        capacity[region] += existing
        install_cost += 10.0 * max(demand - capacity[region], 0.0) ** 2
    return -install_cost


def gtep_greedy_candidates(env: Any, _observation: Any = None) -> Iterable[np.ndarray]:
    """Return local, conservative, and no-build GTEP candidates."""

    return (
        _gtep_action(env),
        _gtep_action(env, conservative=True),
        np.full(len(env.mapping_act), -1.0, dtype=np.float32),
    )


def gtep_greedy_action(env: Any, observation: Any = None) -> np.ndarray:
    """Choose generator additions that cover current regional deficits."""

    return GTEPGreedyAgent(env).act(observation)


def make_gtep_greedy_agent(env: Any) -> GTEPGreedyAgent:
    return GTEPGreedyAgent(env)


__all__ = [
    "GTEPGreedyAgent",
    "gtep_greedy_action",
    "gtep_greedy_candidates",
    "make_gtep_greedy_agent",
]
