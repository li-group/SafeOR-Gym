"""Shared optimization helpers for the network-family policies."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from pyomo.opt import TerminationCondition

from .base import OptimizationAgent


def first_action(actions: Any, time: int = 0) -> np.ndarray:
    """Extract one horizon action without changing its native shape."""

    values = np.asarray(actions)
    if values.ndim == 0:
        return values.copy()
    index = int(np.clip(time, 0, max(0, values.shape[0] - 1)))
    return np.asarray(values[index]).copy()


def make_optimization_agent(
    env: Any,
    solve_horizon: Callable[..., Any],
    *,
    solver: str = "gurobi",
    tee: bool = False,
    **solve_kwargs: Any,
) -> OptimizationAgent:
    """Build a shared optimizer around a full-space model bridge."""

    def solve(_observation: Any):
        actions = solve_horizon(env, solver=solver, tee=tee, **solve_kwargs)
        action = first_action(actions, getattr(env, "t", 0))
        return {"action": action, "actions": actions}

    return OptimizationAgent(solve)


def require_optimal_status(results: Any) -> Any:
    """Reject every solver termination other than global optimality."""

    solver = getattr(results, "solver", None)
    termination = getattr(solver, "termination_condition", None)
    if termination != TerminationCondition.optimal:
        raise RuntimeError(
            "Network optimization did not reach an optimal solution; "
            f"termination condition was {termination!s}."
        )
    return results


__all__ = ["first_action", "make_optimization_agent", "require_optimal_status"]
