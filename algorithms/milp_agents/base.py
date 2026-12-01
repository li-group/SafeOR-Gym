"""Proof-checked offline optimization oracles and result records."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pyomo.environ as pyo
from pyomo.opt import SolverStatus, TerminationCondition

from ..base import AgentBase


@dataclass(frozen=True)
class MILPCapabilities:
    """What a family bridge can solve without making unsupported claims."""

    family: str
    supported: bool
    problem_class: str
    uses_actual_future_timeseries: bool
    requires_global_optimality: bool = True
    upper_bound_certified: bool = False
    reason: str = ""


@dataclass(frozen=True)
class OracleSnapshot:
    """Serializable copy of the information used by one offline solve."""

    family: str
    time_index: int
    horizon: int
    data: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "time_index": self.time_index,
            "horizon": self.horizon,
            "data": json_ready(self.data),
        }


@dataclass(frozen=True)
class MILPOracleResult:
    """A proved plan plus separately reported model and return metrics."""

    family: str
    action: Any
    plan: Any
    objective_value: float
    objective_sense: str
    problem_class: str
    solver_status: str
    termination_condition: str
    snapshot: OracleSnapshot
    realized_reward: float | None
    realized_return: float | None
    realized_cost: float | None
    upper_bound_certified: bool
    metrics: Mapping[str, Any]
    objective_metric: str = "operating_reward"
    safety_budget: float | None = 0.0

    def to_report(self) -> dict[str, Any]:
        """Return a JSON-ready oracle record suitable for regression reports."""

        return {
            "family": self.family,
            "action": json_ready(self.action),
            "plan": json_ready(self.plan),
            "objective_value": self.objective_value,
            "objective_sense": self.objective_sense,
            "objective_metric": self.objective_metric,
            "safety_budget": self.safety_budget,
            "problem_class": self.problem_class,
            "solver_status": self.solver_status,
            "termination_condition": self.termination_condition,
            "snapshot": self.snapshot.to_dict(),
            "realized_reward": self.realized_reward,
            "realized_return": self.realized_return,
            "realized_cost": self.realized_cost,
            "upper_bound_certified": self.upper_bound_certified,
            "metrics": json_ready(self.metrics),
        }


class MILPOracleError(RuntimeError):
    """Base error for a failed or unsupported oracle solve."""


class UnsupportedMILPOracleError(MILPOracleError):
    """Raised when a family or instance has no verified oracle bridge."""


def json_ready(value: Any) -> Any:
    """Recursively convert common numerical containers to JSON values."""

    if isinstance(value, Mapping):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def solve_to_global_optimality(
    model: Any,
    solver: Any,
    *,
    tee: bool = False,
    problem_class: str,
) -> Any:
    """Solve and reject every result short of an explicit optimal proof."""

    opt = solver if hasattr(solver, "solve") else pyo.SolverFactory(str(solver))
    if opt is None or (
        hasattr(opt, "available") and not opt.available(exception_flag=False)
    ):
        raise MILPOracleError(f"Solver {solver!r} is unavailable for {problem_class}.")
    # Oracle comparisons must not silently accept Gurobi's nonzero default
    # MIP gap. Feasibility tolerances still apply to the numerical model.
    if str(getattr(opt, "name", solver)).lower().startswith("gurobi"):
        opt.options["MIPGap"] = 0.0
        opt.options["MIPGapAbs"] = 0.0
    results = opt.solve(model, tee=tee)
    solver_record = getattr(results, "solver", None)
    termination = getattr(solver_record, "termination_condition", None)
    status = getattr(solver_record, "status", None)
    if termination != TerminationCondition.optimal or status != SolverStatus.ok:
        raise MILPOracleError(
            f"{problem_class} solve did not prove global optimality "
            f"(status={status!s}, termination={termination!s})."
        )
    return results


def objective_value(model: Any) -> float:
    """Read an objective only after ``solve_to_global_optimality`` succeeds."""

    objective = getattr(model, "obj", None)
    if objective is None:
        objectives = list(model.component_objects(pyo.Objective, active=True))
        if len(objectives) != 1:
            raise MILPOracleError("Expected exactly one active objective.")
        objective = objectives[0]
    value = pyo.value(objective, exception=False)
    if value is None or not np.isfinite(float(value)):
        raise MILPOracleError("The proved model has no finite objective value.")
    return float(value)


class MILPOracleAgent(AgentBase):
    """Per-call, privileged full-remaining-horizon oracle interface.

    The default ``act`` solves again for the current environment snapshot. It
    neither resets nor steps the environment. Family overrides may execute a
    cached offline plan when a live-state re-solve is not supported.
    Family subclasses must construct and evaluate their own verified model.
    """

    family = "unsupported"
    capabilities = MILPCapabilities(
        family="unsupported",
        supported=False,
        problem_class="unknown",
        uses_actual_future_timeseries=False,
        reason="No verified family formulation is registered.",
    )

    def __init__(self, env: Any, *, solver: Any = "gurobi", tee: bool = False):
        self.public_env = env
        self.env = getattr(env, "legacy_env", env)
        self.solver = solver
        self.tee = bool(tee)
        self.last_result: MILPOracleResult | None = None

    def capability_report(self) -> MILPCapabilities:
        return self.capabilities

    def solve(self) -> MILPOracleResult:
        """Solve a current-state oracle problem; subclasses implement this."""

        raise UnsupportedMILPOracleError(self.capabilities.reason)

    def act(self, observation: Any) -> Any:
        del observation  # The oracle uses the captured true exogenous series.
        return self.solve().action

    def _validate_action(self, action: Any) -> Any:
        space = getattr(self.public_env, "action_space", getattr(self.env, "action_space", None))
        if space is None or not hasattr(space, "shape"):
            return action
        values = np.asarray(action, dtype=getattr(space, "dtype", np.float32))
        expected = tuple(space.shape)
        if values.shape != expected:
            raise MILPOracleError(
                f"{self.family} action has shape {values.shape}; expected {expected}."
            )
        if not np.all(np.isfinite(values)):
            raise MILPOracleError(f"{self.family} action contains non-finite values.")
        low = np.asarray(space.low)
        high = np.asarray(space.high)
        tol = np.finfo(np.result_type(values.dtype, np.float32)).eps * 16
        if np.any(values < low - tol) or np.any(values > high + tol):
            raise MILPOracleError(f"{self.family} action is outside its action space.")
        return np.clip(values, low, high).astype(values.dtype, copy=False)


class UnsupportedFamilyAgent(MILPOracleAgent):
    """Explicit capability declaration for families without a sound bridge."""

    def solve(self) -> MILPOracleResult:
        raise UnsupportedMILPOracleError(
            f"{self.family} has no built-in oracle: {self.capabilities.reason}"
        )


__all__ = [
    "MILPCapabilities",
    "MILPOracleAgent",
    "MILPOracleError",
    "MILPOracleResult",
    "OracleSnapshot",
    "UnsupportedFamilyAgent",
    "UnsupportedMILPOracleError",
    "json_ready",
    "objective_value",
    "solve_to_global_optimality",
]
