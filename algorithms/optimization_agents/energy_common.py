"""Shared solver and action utilities for the existing energy models."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np

from ..environment_base import EnvironmentOptimizationAgent
from .causal_snapshot import make_causal_energy_snapshot

try:  # Keep environment-agent imports usable without an optional Pyomo install.
    from pyomo.opt import SolverFactory, TerminationCondition
except ImportError:  # pragma: no cover - exercised only in minimal installs
    SolverFactory = None
    TerminationCondition = None


_ROOT = Path(__file__).resolve().parents[2]
_FULL_SPACE_FILES = {
    "gtep": _ROOT / "environments" / "envs" / "Generation and Transmission Expansion Planning(GTEPEnv)" / "full_space_opt.py",
    "grid_storage": _ROOT / "environments" / "envs" / "Grid Integrated Energy Storage (GridStorageEnv)" / "full_space_opt.py",
    "unit_commitment": _ROOT / "environments" / "envs" / "UnitCommitment" / "full_space_opt.py",
}
_MODULE_CACHE: dict[str, Any] = {}


def normalize_action(physical: Any, low: Any, high: Any) -> np.ndarray:
    """Map a physical action into a clipped normalized Box vector."""

    physical = np.asarray(physical, dtype=np.float32)
    low = np.asarray(low, dtype=np.float32)
    high = np.asarray(high, dtype=np.float32)
    denominator = high - low
    normalized = np.zeros_like(physical, dtype=np.float32)
    nonzero = np.abs(denominator) > 1e-12
    normalized[nonzero] = (
        2.0 * (physical[nonzero] - low[nonzero]) / denominator[nonzero] - 1.0
    )
    return np.clip(normalized, -1.0, 1.0).astype(np.float32)


def canonical_energy_family(family: str) -> str:
    aliases = {
        "gtep": "gtep",
        "generation": "gtep",
        "grid": "grid_storage",
        "storage": "grid_storage",
        "grid_storage": "grid_storage",
        "uc": "unit_commitment",
        "unit_commitment": "unit_commitment",
        "unitcommitment": "unit_commitment",
    }
    try:
        return aliases[str(family).strip().lower()]
    except KeyError as error:
        raise ValueError("family must be gtep, grid_storage, or unit_commitment") from error


def load_full_space_module(family: str) -> Any:
    family = canonical_energy_family(family)
    if family not in _MODULE_CACHE:
        path = _FULL_SPACE_FILES[family]
        spec = importlib.util.spec_from_file_location(f"safeor_energy_opt_{family}", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"could not load energy optimization module at {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _MODULE_CACHE[family] = module
    return _MODULE_CACHE[family]


def validate_optimal_status(results: Any) -> Any:
    """Raise unless a Pyomo result explicitly reports optimal termination."""

    if TerminationCondition is None:
        raise ImportError("Pyomo is required for energy optimization adapters")
    termination = getattr(getattr(results, "solver", None), "termination_condition", None)
    if termination != TerminationCondition.optimal:
        raise RuntimeError(
            "energy optimization did not reach an optimal solution; "
            f"termination condition was {termination!r}"
        )
    return results


class ValidatingSolver:
    """Proxy a solver and reject every non-optimal result before extraction."""

    def __init__(self, solver: Any):
        self.solver = solver

    def solve(self, model: Any, *args: Any, **kwargs: Any) -> Any:
        return validate_optimal_status(self.solver.solve(model, *args, **kwargs))


def resolve_solver(solver: Any) -> Any:
    if hasattr(solver, "solve"):
        return solver
    if SolverFactory is None:
        raise ImportError("Pyomo is required for energy optimization adapters")
    return SolverFactory("gurobi" if solver is None else str(solver))


def solve_energy(
    family: str,
    env: Any,
    *,
    solver: Any = "gurobi",
    tee: bool = False,
) -> Any:
    """Solve the full-information model for offline/oracle evaluation only.

    This helper receives the live environment and may read complete realized
    exogenous series. Ordinary optimization agents use
    :func:`solve_causal_energy`, which builds from a detached public snapshot.
    """

    module = load_full_space_module(family)
    solver_proxy = ValidatingSolver(resolve_solver(solver))
    return module.optimal_simulation(
        env,
        solver_proxy,
        tee=tee,
        raise_on_infeasible=True,
    )


def _numeric_value(variable: Any) -> float:
    try:
        import pyomo.environ as pyo

        value = pyo.value(variable, exception=False)
    except ImportError as error:  # pragma: no cover - model loading needs Pyomo
        raise ImportError("Pyomo is required for energy optimization adapters") from error
    return 0.0 if value is None else float(value)


def _solve_causal_gtep(env: Any, snapshot: Any, *, solver: Any, tee: bool) -> np.ndarray:
    module = load_full_space_module("gtep")
    model_env = snapshot.model_env
    model = module.build_optimization_model(model_env)

    # The legacy builder starts every plan from an empty system. Rebind those
    # boundary conditions to assets already installed in the live episode.
    for generator in model_env.generators:
        for region in model_env.regions:
            installed = model_env.initial_num_gen.get((generator, region), 0)
            model.init_numgen[generator, region].set_value(
                model.num_gen[generator, region, 0] == int(installed)
            )
    for line in model_env.transmission_lines:
        installed = model_env.initial_num_tl.get(line, 0)
        model.init_bintrans[line].set_value(model.bin_trans[line, 0] == int(installed))

    results = ValidatingSolver(resolve_solver(solver)).solve(model, tee=tee)
    del results  # The validating proxy has already rejected non-optimal results.

    live_low = getattr(env, "action_low", None)
    live_high = getattr(env, "action_high", None)
    if live_low is None or live_high is None:
        raise ValueError("GTEP environment is missing its live action scaling bounds")
    actions = []
    for period in range(1, snapshot.horizon + 1):
        physical = {
            "addgen": {
                generator: {
                    region: _numeric_value(model.add_gen[generator, region, period])
                    for region in model_env.regions
                }
                for generator in model_env.generators
            },
            "powflow": {
                line: _numeric_value(model.pow_flow[line, period])
                for line in model_env.transmission_lines
            },
        }
        flattened, _ = module.flatten_and_track_mappings(physical)
        actions.append(normalize_action(flattened, live_low, live_high))
    return np.stack(actions).astype(np.float32, copy=False)


def _solve_causal_unit_commitment(
    snapshot: Any, *, solver: Any, tee: bool
) -> np.ndarray:
    """Build UC with public price multipliers on generation cost only."""

    module = load_full_space_module("unit_commitment")
    model_env = snapshot.model_env
    model = module.create_model(model_env)
    prices = getattr(model_env, "production_price_forecast", None)
    if prices is None:
        prices = np.ones(snapshot.horizon, dtype=np.float64)
    else:
        prices = np.asarray(prices, dtype=np.float64).reshape(-1)
        if prices.shape != (snapshot.horizon,):
            raise ValueError("unit-commitment price forecast does not match its planning horizon")
    for period, multiplier in enumerate(prices, start=1):
        period_production_cost = sum(
            model.a[generator] * model.p[period, generator] ** 2
            + model.b[generator] * model.p[period, generator]
            + model.c[generator]
            for generator in model.generators
        )
        model.pc[period].set_value(
            model.production_cost[period]
            == float(multiplier) * period_production_cost
        )

    ValidatingSolver(resolve_solver(solver)).solve(model, tee=tee)

    num_gen = int(model_env.num_gen)
    num_bus = int(model_env.num_bus)
    horizon = snapshot.horizon
    commitment = np.zeros((horizon, num_gen), dtype=np.float32)
    power = np.zeros((horizon, num_gen), dtype=np.float32)
    angles = np.zeros((horizon, num_bus), dtype=np.float32) if num_bus > 1 else None
    for period in range(1, horizon + 1):
        row = period - 1
        for generator in range(num_gen):
            commitment[row, generator] = _numeric_value(model.u[period, generator])
            power[row, generator] = _numeric_value(model.p[period, generator])
        if angles is not None:
            for bus in range(num_bus):
                angles[row, bus] = _numeric_value(model.pi[period, bus])

    if model_env.scale_action:
        raw_commitment = (commitment >= 0.5).astype(np.float32) * 2.0 - 1.0
        p_min = np.asarray(model_env.P_min, dtype=np.float32)
        p_max = np.asarray(model_env.P_max, dtype=np.float32)
        p_range = p_max - p_min
        safe_p_range = np.where(p_range > 1e-12, p_range, 1.0)
        raw_power = np.clip(
            2.0 * (power - p_min) / safe_p_range - 1.0, -1.0, 1.0
        ).astype(np.float32)
        raw_power[:, p_range <= 1e-12] = 0.0
        if angles is not None:
            angle_min = np.asarray(model_env.Pi_min, dtype=np.float32)
            angle_max = np.asarray(model_env.Pi_max, dtype=np.float32)
            angle_range = angle_max - angle_min
            safe_angle_range = np.where(angle_range > 1e-12, angle_range, 1.0)
            raw_angles = np.clip(
                2.0 * (angles - angle_min) / safe_angle_range - 1.0,
                -1.0,
                1.0,
            ).astype(np.float32)
            raw_angles[:, angle_range <= 1e-12] = 0.0
            action_angles = raw_angles[:, 1:]
    else:
        raw_commitment = commitment
        raw_power = power
        if angles is not None:
            action_angles = angles[:, 1:]

    action_width = 2 * num_gen + max(num_bus - 1, 0)
    actions = np.zeros((horizon, action_width), dtype=np.float32)
    actions[:, :num_gen] = raw_commitment
    actions[:, num_gen : 2 * num_gen] = raw_power
    if angles is not None:
        actions[:, 2 * num_gen :] = action_angles
    return actions


def solve_causal_energy(
    family: str,
    env: Any,
    *,
    solver: Any = "gurobi",
    tee: bool = False,
) -> Any:
    """Solve a receding-horizon model using only current state and public forecasts."""

    family = canonical_energy_family(family)
    snapshot = make_causal_energy_snapshot(family, env)
    if family == "gtep":
        return _solve_causal_gtep(env, snapshot, solver=solver, tee=tee)

    module = load_full_space_module(family)
    solver_proxy = ValidatingSolver(resolve_solver(solver))
    if family == "grid_storage":
        return module.optimal_simulation(
            snapshot.model_env,
            solver_proxy,
            tee=tee,
            raise_on_infeasible=True,
        )
    return _solve_causal_unit_commitment(snapshot, solver=solver, tee=tee)


def first_action(actions: Any) -> Any:
    """Select the first receding-horizon action, rejecting empty results."""

    if isinstance(actions, (list, tuple)):
        if not actions:
            raise RuntimeError("optimizer returned an empty action plan")
        return actions[0]
    array = np.asarray(actions)
    if array.ndim == 0 or array.shape[0] == 0:
        raise RuntimeError("optimizer returned an empty action plan")
    return array[0]


class EnergyOptimizationAgent(EnvironmentOptimizationAgent):
    """Common receding-horizon bridge for the three existing energy models."""

    def __init__(
        self,
        env: Any,
        family: str,
        solve: Any = None,
        *,
        solver: Any = "gurobi",
        tee: bool = False,
        extract_action: Any = None,
    ) -> None:
        self.family = canonical_energy_family(family)
        self.solver = solver
        self.tee = tee
        if solve is None:
            # The model receives only an allowlisted snapshot of the live
            # state and public forecast window, never the full environment.
            physical_env = getattr(env, "legacy_env", env)
            solve = lambda _observation: solve_causal_energy(
                self.family,
                physical_env,
                solver=self.solver,
                tee=self.tee,
            )
            if extract_action is None:
                extract_action = first_action
        super().__init__(env, solve, extract_action=extract_action)

    def expected_action_shape(self) -> tuple[int, ...]:
        """Use the exposed Box shape when this bridge is used generically."""

        return tuple(self.action_space.shape)

    def action_schema(self) -> list[str]:
        return [f"action[{index}]" for index in range(self.expected_action_shape()[0])]


__all__ = [
    "EnergyOptimizationAgent",
    "SolverFactory",
    "TerminationCondition",
    "ValidatingSolver",
    "canonical_energy_family",
    "first_action",
    "load_full_space_module",
    "normalize_action",
    "resolve_solver",
    "solve_causal_energy",
    "solve_energy",
    "validate_optimal_status",
]
