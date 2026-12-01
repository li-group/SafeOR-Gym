"""Utilities for recording reproducible environment transitions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, List, Optional

import numpy as np

from .base import RandomAgent


def as_numpy(value: Any) -> np.ndarray:
    """Convert a NumPy-like value or CPU tensor to a copied array."""

    if hasattr(value, "detach"):
        return value.detach().cpu().numpy().copy()
    return np.asarray(value).copy()


def as_float(value: Any) -> float:
    """Convert a scalar-like value or CPU tensor to a Python float."""

    if hasattr(value, "detach"):
        return float(value.detach().cpu().item())
    return float(np.asarray(value).item())


@dataclass(frozen=True)
class TransitionRecord:
    """One auditable RL transition ``(o_t, a_t, r_t, c_t, o_{t+1})``."""

    step: int
    observation_t: np.ndarray
    forecast_t: np.ndarray
    action_t: np.ndarray
    reward_t: float
    cost_t: float
    returned_value_t: float
    observation_tp1: np.ndarray
    forecast_tp1: np.ndarray
    terminated: bool
    truncated: bool


ForecastReader = Callable[[Any, np.ndarray], np.ndarray]
AfterReset = Callable[[Any], None]


def run_random_agent(
    env: Any,
    forecast_reader: ForecastReader,
    *,
    periods: int = 3,
    agent_seed: int = 2026,
    reset_seed: int = 17,
    after_reset: Optional[AfterReset] = None,
) -> List[TransitionRecord]:
    """Run a seeded policy and retain a complete transition trace.

    ``forecast_reader`` selects the forecast slice relevant to the diagnostic;
    it can expose one period even when an environment has a larger native
    observation horizon. ``after_reset`` is useful for installing synthetic
    marker trajectories in tests without changing production environments.
    """

    observation, _ = env.reset(seed=reset_seed)
    if after_reset is not None:
        after_reset(env)
        observation = as_numpy(env._get_state() if hasattr(env, "_get_state") else observation)
    observation = as_numpy(observation)
    agent = RandomAgent(env.action_space, seed=agent_seed)
    trace: List[TransitionRecord] = []

    for step in range(periods):
        action = agent.act(observation)
        forecast_t = as_numpy(forecast_reader(env, observation))
        next_observation, returned, terminated, truncated, _ = env.step(action)
        next_observation = as_numpy(next_observation)
        trace.append(
            TransitionRecord(
                step=step,
                observation_t=observation.copy(),
                forecast_t=forecast_t,
                action_t=action.copy(),
                reward_t=float(env.reward),
                cost_t=float(env.cost),
                returned_value_t=as_float(returned),
                observation_tp1=next_observation.copy(),
                forecast_tp1=as_numpy(forecast_reader(env, next_observation)),
                terminated=bool(as_float(terminated)),
                truncated=bool(as_float(truncated)),
            )
        )
        observation = next_observation
        if trace[-1].terminated or trace[-1].truncated:
            break

    return trace


__all__ = [
    "AfterReset",
    "ForecastReader",
    "TransitionRecord",
    "as_float",
    "as_numpy",
    "run_random_agent",
]
