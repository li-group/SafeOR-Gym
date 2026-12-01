"""Bounded greedy policies for the multiperiod blending environment."""

from __future__ import annotations

from typing import Any, Iterable, Mapping

import numpy as np

from ..environment_base import EnvironmentGreedyAgent, _BlendingFamily


class BlendingGreedyAgent(_BlendingFamily, EnvironmentGreedyAgent):
    """Blending greedy adapter using caller-supplied candidates and scores."""

    policy_family = "greedy"


def _raw_action(env: Any, values: Mapping[tuple[str, ...], float]) -> np.ndarray:
    raw = np.full(len(env.mapping_act), -1.0, dtype=np.float32)
    for index, path in env.mapping_act:
        key = tuple(path)
        if key not in values:
            continue
        if path[0] == "tau":
            high = float(env.tau0[path[1]].get(str(env.t), 0.0))
        elif path[0] == "delta":
            high = float(env.delta0[path[1]].get(str(env.t), 0.0))
        else:
            high = float(env.MAXFLOW)
        if high > 0:
            raw[index] = np.clip(2.0 * float(values[key]) / high - 1.0, -1.0, 1.0)
    return raw


def _blending_candidates(env: Any) -> Iterable[np.ndarray]:
    yield np.full(len(env.mapping_act), -1.0, dtype=np.float32)
    source = env.sources[0]
    blender = env.blenders[0]
    demand = env.demands[0]
    supply = float(env.state["sources_avail"][source].get("0", 0.0))
    available = min(supply, float(env.s_inv_ub[source]), float(env.b_inv_ub[blender]))
    yield _raw_action(env, {("source_blend", source, blender): available, ("tau", source): available})
    in_inventory = float(env.state["blenders"][blender])
    sellable = min(in_inventory, float(env.state["demands_avail"][demand].get("0", 0.0)))
    yield _raw_action(env, {("blend_demand", blender, demand): sellable, ("delta", demand): sellable})
    yield _raw_action(
        env,
        {
            ("source_blend", source, blender): available,
            ("tau", source): available,
            ("blend_demand", blender, demand): min(available, sellable),
            ("delta", demand): min(available, sellable),
        },
    )


def make_blending_greedy_agent(env: Any) -> BlendingGreedyAgent:
    """Build a one-step blending policy using availability and inventory."""

    physical_env = getattr(env, "legacy_env", env)

    def score(_observation: Any, action: np.ndarray) -> float:
        values = physical_env.sanitize_action(np.asarray(action, dtype=np.float32).copy())
        revenue = sum(float(physical_env.betaT_d[p]) * float(values["delta"][p]) for p in physical_env.demands)
        purchase = sum(float(physical_env.betaT_s[s]) * float(values["tau"][s]) for s in physical_env.sources)
        flows = physical_env.compute_reward_flowarc(values)
        return float(revenue - purchase + flows)

    return BlendingGreedyAgent(
        env,
        lambda _observation: _blending_candidates(physical_env),
        score,
    )


def greedy_blending_action(env: Any, observation: Any = None) -> np.ndarray:
    """Return one bounded action from the built-in blending greedy policy."""

    return np.asarray(make_blending_greedy_agent(env).act(observation), dtype=np.float32)


__all__ = ["BlendingGreedyAgent", "greedy_blending_action", "make_blending_greedy_agent"]
