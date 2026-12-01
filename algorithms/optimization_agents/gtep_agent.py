"""Causal GTEP policy and explicitly full-information offline helpers."""

from __future__ import annotations

from typing import Any, Callable

from ..environment_base import _GTEPFamily
from .energy_common import EnergyOptimizationAgent, solve_energy


class GTEPOptimizationAgent(_GTEPFamily, EnergyOptimizationAgent):
    """Causal receding-horizon GTEP policy with an optional solve override."""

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
            "gtep",
            solve,
            solver=solver,
            tee=tee,
            extract_action=extract_action,
        )


def optimize_gtep(env: Any, *, solver: Any = "gurobi", tee: bool = False) -> Any:
    """Return a full-information offline/oracle plan from complete episode data."""

    return solve_energy("gtep", getattr(env, "legacy_env", env), solver=solver, tee=tee)


def gtep_optimal_actions(env: Any, *, solver: Any = "gurobi", tee: bool = False) -> Any:
    """Offline/oracle alias for :func:`optimize_gtep` using complete episode data."""

    return optimize_gtep(env, solver=solver, tee=tee)


def make_gtep_optimization_agent(
    env: Any, *, solver: Any = "gurobi", tee: bool = False
) -> GTEPOptimizationAgent:
    return GTEPOptimizationAgent(env, solver=solver, tee=tee)


__all__ = [
    "GTEPOptimizationAgent",
    "gtep_optimal_actions",
    "make_gtep_optimization_agent",
    "optimize_gtep",
]
