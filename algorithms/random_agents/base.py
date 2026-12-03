"""Generic and environment-bound reproducible random policies."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..base import AgentBase
from ..environment_base import EnvironmentAgentMixin


class RandomAgent(AgentBase):
    """Uniform random policy for finite continuous Gym Box action spaces.

    The policy owns a NumPy generator, so action sequences are reproducible
    independently of an environment's random-number implementation.
    """

    def __init__(self, action_space: Any, seed: int = 0) -> None:
        self.action_space = action_space
        self.rng = np.random.default_rng(seed)

    def act(self, _observation: Any) -> np.ndarray:
        """Sample one action within the action-space bounds."""

        low = np.asarray(self.action_space.low, dtype=np.float64)
        high = np.asarray(self.action_space.high, dtype=np.float64)
        if not np.all(np.isfinite(low)) or not np.all(np.isfinite(high)):
            raise ValueError("RandomAgent requires finite Box action bounds")
        return self.rng.uniform(low, high).astype(self.action_space.dtype)


class EnvironmentRandomAgent(EnvironmentAgentMixin, RandomAgent):
    """Random policy that applies the shared environment-family validation."""

    def __init__(self, env: Any, seed: int = 0) -> None:
        self._initialize_environment(env)
        RandomAgent.__init__(self, self.action_space, seed=seed)

    def act(self, observation: Any) -> np.ndarray:
        return self.validate_action(RandomAgent.act(self, observation))


__all__ = ["EnvironmentRandomAgent", "RandomAgent"]
