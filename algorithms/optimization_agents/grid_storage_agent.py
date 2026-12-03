"""Causal grid-storage policy and explicitly full-information offline helpers."""

from __future__ import annotations

from typing import Any, Callable

from ..environment_base import _GridStorageFamily
from .energy_common import EnergyOptimizationAgent, solve_energy


class GridStorageOptimizationAgent(_GridStorageFamily, EnergyOptimizationAgent):
    """Causal receding-horizon grid policy with an optional solve override."""

    policy_family = "optimization"

    def __init__(
        self,
        env: Any,
        solve: Callable[[Any], Any] | None = None,
        *,
        solver: Any = "gurobi",
        tee: bool = False,
        extract_action: Callable[[Any], Any] | None = None,
    ) -> None:
        super().__init__(
            env,
            "grid_storage",
            solve,
            solver=solver,
            tee=tee,
            extract_action=extract_action,
        )


def optimize_grid_storage(
    env: Any, *, solver: Any = "gurobi", tee: bool = False
) -> Any:
    """Return a full-information offline/oracle plan from complete episode data."""

    return solve_energy(
        "grid_storage", getattr(env, "legacy_env", env), solver=solver, tee=tee
    )


def grid_storage_optimal_actions(
    env: Any, *, solver: Any = "gurobi", tee: bool = False
) -> Any:
    """Offline/oracle alias for :func:`optimize_grid_storage`."""

    return optimize_grid_storage(env, solver=solver, tee=tee)


def make_grid_storage_optimization_agent(
    env: Any, *, solver: Any = "gurobi", tee: bool = False
) -> GridStorageOptimizationAgent:
    return GridStorageOptimizationAgent(env, solver=solver, tee=tee)


__all__ = [
    "GridStorageOptimizationAgent",
    "grid_storage_optimal_actions",
    "make_grid_storage_optimization_agent",
    "optimize_grid_storage",
]
