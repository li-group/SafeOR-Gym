"""Shared base classes for supplied trained RL policies."""

from __future__ import annotations

import inspect
from abc import abstractmethod
from collections.abc import Callable, Mapping
from typing import Any, Optional

import numpy as np

from ..base import AgentBase


class RLPolicyUnavailableError(NotImplementedError):
    """Raised when an RL adapter has no supplied trained policy to run."""


class RLAgentBase(AgentBase):
    """Adapter contract for an externally trained reinforcement-learning policy."""

    @abstractmethod
    def encode_rl_observation(self, observation: Any) -> Any:
        """Convert a native observation to the policy's input representation."""

    @abstractmethod
    def predict_rl_action(self, encoded_observation: Any) -> Any:
        """Ask a supplied policy for an action; this hook does not train it."""

    @abstractmethod
    def validate_rl_action(self, action: Any) -> Any:
        """Convert a policy output to an action accepted by its action space."""

    def act(self, observation: Any) -> Any:
        encoded = self.encode_rl_observation(observation)
        proposed = self.predict_rl_action(encoded)
        return self.validate_rl_action(proposed)


class RLAgent(RLAgentBase):
    """Run an already-trained policy against a bounded continuous action space."""

    def __init__(
        self,
        action_space: Any,
        policy: Any = None,
        *,
        observation_encoder: Optional[Callable[[Any], Any]] = None,
        deterministic: bool = True,
        clip_actions: bool = True,
    ) -> None:
        if policy is None:
            raise RLPolicyUnavailableError(
                "No trained RL policy is bundled. Supply a trained callable or "
                "an object with predict(observation, deterministic=...)."
            )
        if not callable(policy) and not callable(getattr(policy, "predict", None)):
            raise TypeError("RL policy must be callable or define predict(observation)")
        if not all(hasattr(action_space, name) for name in ("shape", "low", "high", "dtype")):
            raise NotImplementedError("RLAgent currently supports bounded continuous Box action spaces")

        self.action_space = action_space
        self.policy = policy
        self.observation_encoder = observation_encoder or self._default_encode
        self.deterministic = bool(deterministic)
        self.clip_actions = bool(clip_actions)

    @staticmethod
    def _to_numpy(value: Any) -> np.ndarray:
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return np.asarray(value)

    @classmethod
    def _default_encode(cls, observation: Any) -> np.ndarray:
        values = cls._to_numpy(observation)
        if not np.issubdtype(values.dtype, np.number) or not np.all(np.isfinite(values)):
            raise ValueError("RL observation must contain finite numeric values")
        return values.astype(np.float32, copy=True)

    def encode_rl_observation(self, observation: Any) -> Any:
        encoded = self.observation_encoder(observation)
        values = self._to_numpy(encoded)
        if not np.issubdtype(values.dtype, np.number) or not np.all(np.isfinite(values)):
            raise ValueError("encoded RL observation must contain finite numeric values")
        return encoded

    def predict_rl_action(self, encoded_observation: Any) -> Any:
        if callable(self.policy):
            proposed = self.policy(encoded_observation)
        else:
            predict = self.policy.predict
            try:
                parameters = inspect.signature(predict).parameters.values()
                accepts_deterministic = any(
                    parameter.name == "deterministic"
                    or parameter.kind == inspect.Parameter.VAR_KEYWORD
                    for parameter in parameters
                )
            except (TypeError, ValueError):
                accepts_deterministic = True
            if accepts_deterministic:
                proposed = predict(encoded_observation, deterministic=self.deterministic)
            else:
                proposed = predict(encoded_observation)
        if isinstance(proposed, Mapping) and "action" in proposed:
            proposed = proposed["action"]
        elif isinstance(proposed, tuple):
            proposed = proposed[0]
        return proposed

    def validate_rl_action(self, action: Any) -> np.ndarray:
        values = self._to_numpy(action).astype(self.action_space.dtype, copy=False)
        if values.shape != tuple(self.action_space.shape):
            raise ValueError(
                f"RL action shape {values.shape} does not match {self.action_space.shape}"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("RL action must contain only finite values")

        low = np.asarray(self.action_space.low)
        high = np.asarray(self.action_space.high)
        if self.clip_actions:
            values = np.clip(values, low, high)
        elif np.any(values < low) or np.any(values > high):
            raise ValueError("RL action is outside the action-space bounds")
        return np.asarray(values, dtype=self.action_space.dtype)


__all__ = ["RLAgent", "RLAgentBase", "RLPolicyUnavailableError"]
