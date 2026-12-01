"""Small shared interface for policies used by SafeOR-Gym."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Agent(Protocol):
    """Minimal protocol implemented by action-producing policies."""

    def act(self, observation: Any) -> Any:
        """Return one environment action for the supplied observation."""


def action_from(agent: Any, observation: Any) -> Any:
    """Call an object policy or a plain callable through one interface."""

    if hasattr(agent, "act"):
        return agent.act(observation)
    if callable(agent):
        return agent(observation)
    raise TypeError("agent must define act(observation) or be callable")


class AgentBase(ABC):
    """Common object-policy contract."""

    @abstractmethod
    def act(self, observation: Any) -> Any:
        """Return one action for an observation."""


__all__ = ["Agent", "AgentBase", "action_from"]
