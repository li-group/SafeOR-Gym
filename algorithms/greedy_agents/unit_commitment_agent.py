"""Unit-commitment greedy dispatch and its existing heuristic baseline."""

from __future__ import annotations

from typing import Any, Callable, Iterable

import numpy as np

from ..environment_base import EnvironmentGreedyAgent, _UnitCommitmentFamily
from ..optimization_agents.energy_common import normalize_action


class UnitCommitmentGreedyAgent(_UnitCommitmentFamily, EnvironmentGreedyAgent):
    """Unit-commitment greedy policy with optional candidate and score overrides."""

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
            else lambda observation: unit_commitment_greedy_candidates(self.env, observation),
            evaluator
            if evaluator is not None
            else lambda _observation, action: _uc_score(self.env, action),
            tie_tolerance=tie_tolerance,
        )


def _uc_physical_action(env: Any) -> np.ndarray:
    demand = np.asarray(env.D_forecast[0], dtype=np.float64)
    on = np.asarray(env.u, dtype=np.float64).copy()
    generation = np.zeros(env.num_gen, dtype=np.float64)
    available = np.zeros(env.num_bus, dtype=np.float64)
    for generator in env.generators:
        if on[generator]:
            available[env.gen_bus[generator]] += float(env.P_max[generator])
    for bus in env.buses:
        if available[bus] < demand[bus]:
            for generator in sorted(
                env.generators,
                key=lambda i: float(env.b[i]) if hasattr(env, "b") else float(i),
            ):
                if env.gen_bus[generator] != bus or on[generator]:
                    continue
                on[generator] = 1.0
                available[bus] += float(env.P_max[generator])
                if available[bus] >= demand[bus]:
                    break
    for generator in env.generators:
        bus = env.gen_bus[generator]
        if on[generator]:
            remaining = max(
                demand[bus] - generation[env.bus_gen[bus]].sum(),
                0.0,
            )
            generation[generator] = np.clip(
                max(remaining, float(env.P_min[generator])),
                float(env.P_min[generator]),
                float(env.P_max[generator]),
            )
    if env.scale_action:
        on_action = 2.0 * on - 1.0
        power_action = normalize_action(generation, env.P_min, env.P_max)
        if env.num_bus > 1:
            angle_action = normalize_action(
                np.zeros(env.num_bus - 1), env.Pi_min[1:], env.Pi_max[1:]
            )
        else:
            angle_action = np.empty(0, dtype=np.float32)
        return np.concatenate([on_action, power_action, angle_action]).astype(np.float32)
    if env.num_bus > 1:
        angle = np.zeros(env.num_bus - 1, dtype=np.float32)
        return np.concatenate([on, generation, angle]).astype(np.float32)
    return np.concatenate([on, generation]).astype(np.float32)


def _uc_score(env: Any, action: Any) -> float:
    action = np.asarray(action)
    if env.scale_action:
        on = (action[: env.num_gen] >= 0.0).astype(float)
        power = (
            (action[env.num_gen : 2 * env.num_gen] + 1.0)
            / 2.0
            * (env.P_max - env.P_min)
            + env.P_min
        )
    else:
        on = action[: env.num_gen]
        power = action[env.num_gen : 2 * env.num_gen]
    power = on * np.clip(power, env.P_min, env.P_max)
    supplied = np.zeros(env.num_bus, dtype=float)
    for generator in env.generators:
        supplied[env.gen_bus[generator]] += power[generator]
    shortage = np.maximum(np.asarray(env.D_forecast[0]) - supplied, 0.0)
    return -float(np.sum(env.b * power) + env.C_LS * np.sum(shortage))


def unit_commitment_greedy_candidates(
    env: Any, _observation: Any = None
) -> Iterable[np.ndarray]:
    """Return a dispatch candidate and a current-commitment fallback."""

    primary = _uc_physical_action(env)
    fallback = primary.copy()
    if env.scale_action:
        fallback[: env.num_gen] = 2.0 * np.asarray(env.u) - 1.0
    else:
        fallback[: env.num_gen] = np.asarray(env.u)
    return (primary, fallback)


def unit_commitment_greedy_action(env: Any, observation: Any = None) -> np.ndarray:
    """Commit cost-effective units until next-period demand is covered."""

    return UnitCommitmentGreedyAgent(env).act(observation)


def make_unit_commitment_greedy_agent(env: Any) -> UnitCommitmentGreedyAgent:
    return UnitCommitmentGreedyAgent(env)


__all__ = [
    "UnitCommitmentGreedyAgent",
    "make_unit_commitment_greedy_agent",
    "unit_commitment_greedy_action",
    "unit_commitment_greedy_candidates",
]
