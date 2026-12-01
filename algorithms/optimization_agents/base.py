"""Shared base classes for callback-driven optimization policies."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Optional

from ..base import AgentBase


@dataclass(frozen=True)
class _OptimizationBaseResult:
    """Result record used by the abstract optimization workflow."""

    action: Any
    raw_result: Any


@dataclass(frozen=True)
class OptimizationResult:
    """Selected action and unmodified output from an optimization callback."""

    action: Any
    raw_result: Any


class OptimizationAgentBase(AgentBase):
    """Receding-horizon optimization contract with explicit solver hooks."""

    def __init__(self) -> None:
        self.last_result: _OptimizationBaseResult | None = None

    @abstractmethod
    def solve_problem(self, observation: Any) -> Any:
        """Return a solver result or an action plan for this observation."""

    @abstractmethod
    def extract_optimization_action(self, result: Any) -> Any:
        """Select the action to apply from a solver result."""

    def act(self, observation: Any) -> Any:
        raw_result = self.solve_problem(observation)
        action = self.extract_optimization_action(raw_result)
        self.last_result = self.make_optimization_result(action, raw_result)
        return action

    def make_optimization_result(self, action: Any, raw_result: Any) -> _OptimizationBaseResult:
        return _OptimizationBaseResult(action=action, raw_result=raw_result)


SolveCallback = Callable[[Any], Any]
ActionExtractor = Callable[[Any], Any]


class OptimizationAgent(OptimizationAgentBase):
    """Solve through a caller-provided callback and extract the action."""

    def __init__(
        self,
        solve: SolveCallback,
        *,
        extract_action: Optional[ActionExtractor] = None,
    ) -> None:
        super().__init__()
        self.solve = solve
        self.extract_action = extract_action or self._default_extract

    @staticmethod
    def _default_extract(result: Any) -> Any:
        if result is None:
            raise RuntimeError("optimization callback returned no solution")
        if hasattr(result, "action"):
            return result.action
        if isinstance(result, dict) and "action" in result:
            return result["action"]
        return result

    def solve_problem(self, observation: Any) -> Any:
        return self.solve(observation)

    def extract_optimization_action(self, result: Any) -> Any:
        return self.extract_action(result)

    def make_optimization_result(self, action: Any, raw_result: Any) -> OptimizationResult:
        return OptimizationResult(action=action, raw_result=raw_result)


__all__ = [
    "ActionExtractor",
    "OptimizationAgent",
    "OptimizationAgentBase",
    "OptimizationResult",
    "SolveCallback",
    "_OptimizationBaseResult",
]
