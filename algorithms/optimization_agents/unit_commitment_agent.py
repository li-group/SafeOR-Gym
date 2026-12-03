"""Causal unit-commitment policy and full-information offline helpers."""

from __future__ import annotations

from typing import Any, Callable

from ..environment_base import _UnitCommitmentFamily
from .energy_common import EnergyOptimizationAgent, solve_energy


class UnitCommitmentOptimizationAgent(_UnitCommitmentFamily, EnergyOptimizationAgent):
    """Causal receding-horizon unit-commitment policy with an optional override."""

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
            "unit_commitment",
            solve,
            solver=solver,
            tee=tee,
            extract_action=extract_action,
        )


def optimize_unit_commitment(
    env: Any, *, solver: Any = "gurobi", tee: bool = False
) -> Any:
    """Return a full-information offline/oracle plan from complete episode data."""

    return solve_energy(
        "unit_commitment", getattr(env, "legacy_env", env), solver=solver, tee=tee
    )


def unit_commitment_optimal_actions(
    env: Any, *, solver: Any = "gurobi", tee: bool = False
) -> Any:
    """Offline/oracle alias for :func:`optimize_unit_commitment`."""

    return optimize_unit_commitment(env, solver=solver, tee=tee)


def make_unit_commitment_optimization_agent(
    env: Any, *, solver: Any = "gurobi", tee: bool = False
) -> UnitCommitmentOptimizationAgent:
    return UnitCommitmentOptimizationAgent(env, solver=solver, tee=tee)


__all__ = [
    "UnitCommitmentOptimizationAgent",
    "make_unit_commitment_optimization_agent",
    "optimize_unit_commitment",
    "unit_commitment_optimal_actions",
]
