"""Record agent-environment interaction for the visualization modules."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Optional


def _observation(reset_result: Any) -> Any:
    if isinstance(reset_result, tuple) and len(reset_result) == 2:
        return reset_result[0]
    return reset_result


def _snapshot(env: Any, observation: Any, step: int) -> Any:
    if hasattr(env, "state"):
        return deepcopy(env.state)
    return {"observation": deepcopy(observation), "t": step}


def _metric_value(value: Any) -> float:
    if hasattr(value, "detach"):
        value = value.detach().cpu().item()
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _metric(env: Any, name: str, fallback: float = 0.0) -> float:
    return _metric_value(getattr(env, name, fallback))


def record_rollout(
    env: Any,
    agent: Any,
    *,
    periods: Optional[int] = None,
    reset_seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Run an agent and return snapshots suitable for every renderer.

    The initial state and every state after an action are retained. Therefore,
    ``actions[t]`` is aligned with ``states[t] -> states[t + 1]``.
    """

    observation = _observation(env.reset(seed=reset_seed))
    horizon = periods if periods is not None else int(getattr(env, "T", 1))
    if horizon < 0:
        raise ValueError("periods must be non-negative")

    states: List[Any] = [_snapshot(env, observation, 0)]
    observations: List[Any] = [deepcopy(observation)]
    actions: List[Any] = []
    rewards: List[float] = []
    costs: List[float] = []

    for step in range(horizon):
        action = agent.act(observation)
        result = env.step(action)
        if len(result) == 5:
            next_observation, returned, terminated, truncated, _info = result
        elif len(result) == 4:
            next_observation, returned, terminated, _info = result
            truncated = False
        else:
            raise ValueError("env.step(action) must return four or five values")

        actions.append(deepcopy(action))
        rewards.append(_metric(env, "reward", _metric_value(returned)))
        costs.append(_metric(env, "cost", 0.0))
        observation = next_observation
        observations.append(deepcopy(observation))
        states.append(_snapshot(env, observation, step + 1))
        if bool(terminated) or bool(truncated):
            break

    return {
        "env": env,
        "states": states,
        "observations": observations,
        "actions": actions,
        "rewards": rewards,
        "costs": costs,
    }


__all__ = ["record_rollout"]
