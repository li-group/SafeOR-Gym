"""Forecast-only optimization baseline for the canonical tensor environments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from scipy.optimize import linprog


_REQUIRED_DYNAMICS_VERSION = "explicit-matrix-v1"


@dataclass(frozen=True)
class ForecastOptimizationSolution:
    """Certified linear-program solution for one environment in a batch."""

    action: np.ndarray
    action_plan: np.ndarray
    state_plan: np.ndarray
    objective: float
    solver_status: int
    solver_message: str


class LinearForecastOptimizationAgent:
    """Solve the deterministic forecast model and apply its first action.

    The agent reads the physical state and rolling forecast exclusively from
    the supplied observation. It solves the finite-horizon linear program for
    the supplied explicit matrix dynamics (``explicit-matrix-v1``), enforcing
    state, action, and service constraints. Absolute action costs are
    represented with positive/negative split variables. Quadratic action costs
    are deliberately rejected rather than silently omitted.
    """

    def __init__(self, env: Any, *, solve_horizon: int | None = None) -> None:
        if getattr(env, "dynamics_version", None) != _REQUIRED_DYNAMICS_VERSION:
            raise TypeError(
                "LinearForecastOptimizationAgent requires an explicit-matrix-v1 tensor environment"
            )
        mode = env.forecast_model.config.mode
        if mode != "deterministic":
            raise ValueError("the certified forecast optimization test requires deterministic forecasts")
        if torch.any(env.spec.action_quadratic_cost != 0):
            raise ValueError("linear forecast optimization requires zero quadratic action costs")
        if torch.any(env.spec.action_cost < 0):
            raise ValueError("linear forecast optimization requires non-negative action costs")

        self.env = env
        self.spec = env.spec
        self.state_dim = int(self.spec.initial_state.numel())
        self.action_dim = int(self.spec.action_low.numel())
        self.exogenous_dim = int(self.spec.exogenous.shape[-1])
        self.solve_horizon = int(solve_horizon or self.spec.forecast_horizon)
        if not 1 <= self.solve_horizon <= self.spec.forecast_horizon:
            raise ValueError("solve_horizon must be between one and the visible forecast horizon")
        self.last_solutions: list[ForecastOptimizationSolution] = []

    @staticmethod
    def _numpy(value: torch.Tensor) -> np.ndarray:
        return value.detach().cpu().numpy().astype(np.float64, copy=False)

    def _solve(self, observation: np.ndarray) -> ForecastOptimizationSolution:
        nx, nu, nd, horizon = (
            self.state_dim,
            self.action_dim,
            self.exogenous_dim,
            self.solve_horizon,
        )
        required = nx + self.spec.forecast_horizon * nd
        if observation.shape != (required,):
            raise ValueError(f"observation must have shape ({required},)")
        initial = observation[:nx]
        forecast = observation[nx:].reshape(self.spec.forecast_horizon, nd)[:horizon]

        transition = self._numpy(self.spec.transition)
        control = self._numpy(self.spec.control)
        exogenous_effect = self._numpy(self.spec.exogenous_effect)
        service = self._numpy(self.spec.service)
        state_value = self._numpy(self.spec.state_value)
        action_cost = self._numpy(self.spec.action_cost)
        action_low = self._numpy(self.spec.action_low)
        action_high = self._numpy(self.spec.action_high)

        state_size = horizon * nx
        split_size = horizon * nu
        positive_start = state_size
        negative_start = state_size + split_size
        variable_count = state_size + 2 * split_size

        objective = np.zeros(variable_count, dtype=np.float64)
        objective[:state_size] = np.tile(-state_value, horizon)
        objective[positive_start:negative_start] = np.tile(action_cost, horizon)
        objective[negative_start:] = np.tile(action_cost, horizon)

        equality = np.zeros((horizon * nx, variable_count), dtype=np.float64)
        equality_rhs = np.zeros(horizon * nx, dtype=np.float64)
        inequalities: list[np.ndarray] = []
        inequality_rhs: list[float] = []

        for time in range(horizon):
            state_slice = slice(time * nx, (time + 1) * nx)
            positive_slice = slice(positive_start + time * nu, positive_start + (time + 1) * nu)
            negative_slice = slice(negative_start + time * nu, negative_start + (time + 1) * nu)
            rows = slice(time * nx, (time + 1) * nx)
            equality[rows, state_slice] = np.eye(nx)
            equality[rows, positive_slice] = -control
            equality[rows, negative_slice] = control
            equality_rhs[rows] = exogenous_effect @ forecast[time]
            if time == 0:
                equality_rhs[rows] += transition @ initial
            else:
                previous_state = slice((time - 1) * nx, time * nx)
                equality[rows, previous_state] = -transition

            for action_index in range(nu):
                upper = np.zeros(variable_count, dtype=np.float64)
                upper[positive_slice.start + action_index] = 1.0
                upper[negative_slice.start + action_index] = -1.0
                inequalities.append(upper)
                inequality_rhs.append(float(action_high[action_index]))
                inequalities.append(-upper)
                inequality_rhs.append(float(-action_low[action_index]))

            for demand_index in range(nd):
                service_row = np.zeros(variable_count, dtype=np.float64)
                service_row[positive_slice] = -service[demand_index]
                service_row[negative_slice] = service[demand_index]
                inequalities.append(service_row)
                inequality_rhs.append(float(-forecast[time, demand_index]))

        bounds = (
            list(zip(np.tile(self._numpy(self.spec.state_low), horizon),
                     np.tile(self._numpy(self.spec.state_high), horizon)))
            + [(0.0, None)] * (2 * split_size)
        )
        result = linprog(
            objective,
            A_ub=np.asarray(inequalities),
            b_ub=np.asarray(inequality_rhs),
            A_eq=equality,
            b_eq=equality_rhs,
            bounds=bounds,
            method="highs",
        )
        if not result.success or result.x is None:
            raise RuntimeError(f"forecast optimization failed: {result.message}")

        positive = result.x[positive_start:negative_start].reshape(horizon, nu)
        negative = result.x[negative_start:].reshape(horizon, nu)
        action_plan = positive - negative
        state_plan = result.x[:state_size].reshape(horizon, nx)
        return ForecastOptimizationSolution(
            action=action_plan[0].astype(np.float32),
            action_plan=action_plan.astype(np.float32),
            state_plan=state_plan.astype(np.float32),
            objective=float(result.fun),
            solver_status=int(result.status),
            solver_message=str(result.message),
        )

    def act(self, observation: Any) -> Any:
        """Return one optimal action per observed batch member."""

        is_tensor = isinstance(observation, torch.Tensor)
        device = observation.device if is_tensor else None
        dtype = observation.dtype if is_tensor else None
        values = self._numpy(observation) if is_tensor else np.asarray(observation, dtype=np.float64)
        was_unbatched = values.ndim == 1
        if was_unbatched:
            values = values[None, :]
        if values.ndim != 2:
            raise ValueError("observation must be a vector or a batch of vectors")
        self.last_solutions = [self._solve(row) for row in values]
        actions = np.stack([solution.action for solution in self.last_solutions])
        if was_unbatched:
            actions = actions[0]
        if is_tensor:
            return torch.as_tensor(actions, device=device, dtype=dtype)
        return actions


__all__ = ["ForecastOptimizationSolution", "LinearForecastOptimizationAgent"]
