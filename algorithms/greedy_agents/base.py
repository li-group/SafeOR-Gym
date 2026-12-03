"""Shared base classes for greedy policies."""

from __future__ import annotations

from abc import abstractmethod
from typing import Any, Callable, Iterable

import numpy as np

from ..base import AgentBase


CandidateFactory = Callable[[Any], Iterable[Any]]
ActionEvaluator = Callable[[Any, Any], float]


class GreedyAgentBase(AgentBase):
    """One-step candidate scoring policy with domain hooks."""

    def __init__(self, *, tie_tolerance: float = 1e-12) -> None:
        self.tie_tolerance = tie_tolerance

    @abstractmethod
    def candidate_actions(self, observation: Any) -> Any:
        """Yield actions considered by the policy."""

    @abstractmethod
    def score_candidate(self, observation: Any, action: Any) -> float:
        """Return an immediate score, with larger values preferred."""

    def act(self, observation: Any) -> Any:
        best_action = None
        best_score = -np.inf
        for action in self.candidate_actions(observation):
            score = float(self.score_candidate(observation, action))
            if not np.isfinite(score):
                continue
            if best_action is None or score > best_score + self.tie_tolerance:
                best_action = action
                best_score = score
        if best_action is None:
            raise RuntimeError("greedy policy received no finite-scoring candidate")
        return best_action


class GreedyAgent(GreedyAgentBase):
    """Choose the highest scoring candidate supplied by callbacks."""

    def __init__(
        self,
        candidates: CandidateFactory,
        evaluator: ActionEvaluator,
        *,
        tie_tolerance: float = 1e-12,
    ) -> None:
        super().__init__(tie_tolerance=tie_tolerance)
        self.candidates = candidates
        self.evaluator = evaluator

    def candidate_actions(self, observation: Any) -> Iterable[Any]:
        return self.candidates(observation)

    def score_candidate(self, observation: Any, action: Any) -> float:
        return float(self.evaluator(observation, action))


__all__ = ["ActionEvaluator", "CandidateFactory", "GreedyAgent", "GreedyAgentBase"]
