"""Forecast-bounded adapters for the verified network-family MILPs.

The native MILP engines are reused on a detached namespace.  That namespace
contains copied structural data, decision-time physical state, and only the
forecast values visible to the policy; it deliberately has no exogenous-data
object through which the oracle could recover realized future series.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np

from ..milp_agents import RTNMILPAgent, STNMILPAgent, SupplyChainMILPAgent
from .rtn_agent import RTNOptimizationAgent
from .stn_agent import STNOptimizationAgent
from .supply_chain_agent import SupplyChainOptimizationAgent


_AGENTS = {
    "rtn": (RTNMILPAgent, RTNOptimizationAgent),
    "stn": (STNMILPAgent, STNOptimizationAgent),
    "supply_chain": (SupplyChainMILPAgent, SupplyChainOptimizationAgent),
}

_RESOURCE_FIELDS = (
    "task_names",
    "resources",
    "materials",
    "reactants",
    "intermediates",
    "products",
    "equipments",
    "task_stoichs",
    "task_equipments",
    "task_utilities",
    "task_taus",
    "min_batch",
    "max_batch",
    "lower_bounds",
    "upper_bounds",
    "prods_dict",
    "raws_dict",
    "sanitization_cost_weight",
    "cost_coefficient",
    "action_space",
)

_SUPPLY_FIELDS = (
    "reordering_routes",
    "retailer_routes",
    "main_nodes",
    "reordering_route_capacity",
    "lead_times",
    "inv_capacity",
    "inventory_holding_cost",
    "material_holding_cost",
    "unit_price",
    "unfulfilled_utility_penalty",
    "raw_distributors",
    "operating_cost",
    "production_yield",
    "num_markets",
    "num_retailers",
    "j_out",
    "action_space",
)


def _copy_fields(env: Any, names: tuple[str, ...]) -> dict[str, Any]:
    copied = {}
    for name in names:
        if not hasattr(env, name):
            raise ValueError(f"network environment is missing required field {name!r}")
        copied[name] = deepcopy(getattr(env, name))
    return copied


def _numpy(value: Any, *, label: str) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    values = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"public {label} window contains non-finite values")
    return values


def _resource_forecast(
    env: Any, observation: Any
) -> tuple[int, dict[str, list[float]], dict[str, dict[str, float]]]:
    """Read demand and utility windows from the supplied public observation."""

    time_index = int(env.t)
    native_horizon = int(env.T)
    remaining = native_horizon - time_index
    configured_horizon = int(env.forecast_horizon)
    if remaining <= 0 or configured_horizon <= 0:
        raise ValueError("resource network has no visible remaining forecast period")
    horizon = min(remaining, configured_horizon)

    products = list(env.products)
    utilities = list(env.utility_costs)
    if isinstance(observation, Mapping):
        if "demand" not in observation or "utility_prices" not in observation:
            raise ValueError("resource-network observation is missing its public forecast fields")
        demand_window = _numpy(observation["demand"], label="demand")
        price_window = _numpy(observation["utility_prices"], label="utility-price")
    else:
        flat = _numpy(observation, label="observation").reshape(-1)
        inventory_size = len(env.resources)
        pending_size = int(env.max_tau) * len(env.pending_resources)
        demand_size = native_horizon * len(products)
        price_size = configured_horizon * len(utilities)
        expected = inventory_size + pending_size + demand_size + price_size
        if flat.size != expected:
            raise ValueError(
                f"resource-network observation has {flat.size} values; expected {expected}"
            )
        demand_start = inventory_size + pending_size
        price_start = demand_start + demand_size
        demand_window = flat[demand_start:price_start]
        price_window = flat[price_start:]

    demand_window = demand_window.reshape(-1)
    if demand_window.size != native_horizon * len(products):
        raise ValueError("public demand window does not match the native observation layout")
    demand_window = demand_window.reshape(native_horizon, len(products))[:horizon].copy()
    price_window = price_window.reshape(-1)
    if price_window.size != configured_horizon * len(utilities):
        raise ValueError("public utility-price window does not match the native observation layout")
    price_window = price_window.reshape(configured_horizon, len(utilities))[:horizon].copy()

    demand = {
        product: np.concatenate((np.zeros(time_index), demand_window[:, index])).tolist()
        for index, product in enumerate(products)
    }
    utility_costs = {}
    for index, utility in enumerate(utilities):
        utility_costs[utility] = {
            str(period + 1): 0.0 for period in range(time_index)
        }
        utility_costs[utility].update(
            {
                str(time_index + offset + 1): float(price_window[offset, index])
                for offset in range(horizon)
            }
        )
    return horizon, demand, utility_costs


def _resource_namespace(env: Any, observation: Any) -> SimpleNamespace:
    fields = _copy_fields(env, _RESOURCE_FIELDS)
    horizon, demand, utility_costs = _resource_forecast(env, observation)
    time_index = int(env.t)
    native_horizon = int(env.T)
    disposal_costs = getattr(env, "product_disposal_costs", None)
    if disposal_costs is None:
        disposal_costs = {
            product: (fields["prods_dict"].get(product, {}) or {}).get("disposal_cost", 0.0)
            for product in fields["products"]
        }
    fields["product_disposal_costs"] = deepcopy(disposal_costs)
    fields["episode_horizon"] = native_horizon
    resources = list(fields["resources"])
    pending_resources = list(env.pending_resources)
    pending_width = int(env.max_tau)

    if isinstance(observation, Mapping):
        if "inventory" not in observation or "pending_outputs" not in observation:
            raise ValueError("resource-network observation is missing its current physical state")
        inventory = _numpy(observation["inventory"], label="inventory").reshape(-1)
        pending = _numpy(observation["pending_outputs"], label="pending-output").reshape(-1)
    else:
        flat = _numpy(observation, label="observation").reshape(-1)
        pending_size = pending_width * len(pending_resources)
        inventory = flat[: len(resources)]
        pending = flat[len(resources) : len(resources) + pending_size]
    if inventory.shape != (len(resources),):
        raise ValueError("public inventory does not match the resource layout")
    if pending.size != pending_width * len(pending_resources):
        raise ValueError("public pending-output window does not match the resource layout")

    pending_queue: dict[int, list[tuple[Any, float]]] = {}
    for offset, row in enumerate(pending.reshape(pending_width, len(pending_resources)), start=1):
        arrivals = [
            (resource, float(quantity))
            for resource, quantity in zip(pending_resources, row)
            if abs(float(quantity)) > 1e-12
        ]
        if arrivals:
            pending_queue[time_index + offset] = arrivals

    fields.update(
        t=time_index,
        T=min(native_horizon, time_index + horizon),
        inventory=inventory.copy(),
        delayed_production_queue=pending_queue,
        demand=demand,
        utility_costs=utility_costs,
    )
    return SimpleNamespace(**fields)


def _supply_namespace(env: Any) -> SimpleNamespace:
    state = getattr(env, "state", None)
    if not isinstance(state, Mapping):
        raise ValueError("supply-chain environment has no materialized public state")
    for key in ("on_hand_inventory", "pipeline_inventory", "demand_window", "backlog"):
        if not isinstance(state.get(key), Mapping):
            raise ValueError(f"supply-chain public state is missing {key!r}")

    time_index = int(env.t)
    native_horizon = int(env.T)
    configured_horizon = int(env.lookahead_horizon)
    remaining = native_horizon - time_index
    if remaining <= 0 or configured_horizon <= 0:
        raise ValueError("supply chain has no visible remaining forecast period")
    horizon = min(remaining, configured_horizon)

    routes = list(env.retailer_routes)
    forecast_by_route = {}
    for route in routes:
        try:
            values = _numpy(state["demand_window"][route], label="demand").reshape(-1)
        except (KeyError, TypeError) as error:
            raise ValueError(f"public demand window is missing route {route!r}") from error
        if values.size < horizon:
            raise ValueError(f"public demand window for {route!r} is shorter than the planning horizon")
        forecast_by_route[route] = values[:horizon].copy()

    fields = _copy_fields(env, _SUPPLY_FIELDS)
    nodes = list(fields["main_nodes"])
    node_count = len(nodes)
    public_inventory = state["on_hand_inventory"]
    try:
        inventory_row = np.asarray(
            [float(public_inventory[node]) for node in nodes], dtype=np.float64
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("public on-hand inventory does not match the supply-chain node layout") from error
    if not np.all(np.isfinite(inventory_row)):
        raise ValueError("public on-hand inventory contains non-finite values")
    if inventory_row.size != node_count:
        raise ValueError("current inventory does not match the supply-chain node layout")

    # The verified engine indexes state arrays by the native observation clock.
    # Fill past slots with dummies and copy only current/past state, never later
    # entries from the simulator's episode arrays.
    inventory_history = np.zeros((time_index + 1, node_count), dtype=np.float64)
    inventory_history[time_index] = inventory_row
    pipeline_history = {}
    order_history = {}
    public_pipeline = state["pipeline_inventory"]
    for route in fields["reordering_routes"]:
        pipeline = np.zeros(time_index + 1, dtype=np.float64)
        try:
            visible_slots = _numpy(public_pipeline[route], label="pipeline").reshape(-1)
        except (KeyError, TypeError) as error:
            raise ValueError(f"public pipeline state is missing route {route!r}") from error
        if visible_slots.size != int(fields["lead_times"][route]):
            raise ValueError(f"public pipeline slots do not match lead time for route {route!r}")
        pipeline[time_index] = float(visible_slots.sum())
        pipeline_history[route] = pipeline
        orders = _numpy(env.R[route][: time_index + 1], label="historical orders").reshape(-1)
        if orders.size != time_index + 1:
            raise ValueError(f"historical orders for {route!r} are incomplete")
        order_history[route] = orders.copy()

    backlog_history = {
        route: np.zeros(time_index + 2, dtype=np.float64) for route in routes
    }
    for route in routes:
        try:
            backlog = float(state["backlog"][route])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"public backlog state is missing route {route!r}") from error
        if not np.isfinite(backlog):
            raise ValueError(f"public backlog for {route!r} is non-finite")
        backlog_history[route][time_index + 1] = backlog

    demand = {
        route: np.concatenate((np.zeros(time_index), forecast_by_route[route])).tolist()
        for route in routes
    }
    fields.update(
        t=time_index,
        T=min(native_horizon, time_index + horizon),
        episode_horizon=native_horizon,
        surplus_charge=float(getattr(env, "surplus_charge", 0.0)),
        I=inventory_history,
        Tt=pipeline_history,
        R=order_history,
        Bb=backlog_history,
        demand=demand,
    )
    return SimpleNamespace(**fields)


def make_network_forecast_optimization_agent(
    family: str,
    env: Any,
    solver: Any = "gurobi",
    *,
    tee: bool = False,
) -> Any:
    """Bind a network OptimizationAgent to its visible, bounded forecast.

    The returned family adapter stores each full solver result in
    ``agent.last_result.raw_result`` (also ``agent.last_forecast_result``).
    Its objective is optimal only for the reported bounded forecast model;
    it is not a certified bound on unrestricted realized episode return.
    """

    normalized = str(family).lower().replace("-", "_").replace(" ", "_")
    if normalized in {"supply", "supplychain", "inventory"}:
        normalized = "supply_chain"
    try:
        oracle_type, optimization_type = _AGENTS[normalized]
    except KeyError as error:
        raise ValueError(
            f"unsupported network family {family!r}; choose one of {tuple(_AGENTS)}"
        ) from error

    def solve(observation: Any):
        model_env = (
            _supply_namespace(env)
            if normalized == "supply_chain"
            else _resource_namespace(env, observation)
        )
        oracle = oracle_type(model_env, solver=solver, tee=tee)
        result = oracle.solve()
        metrics = {
            **dict(result.metrics),
            "uses_forecasts": True,
            "uses_actual_future_timeseries": False,
            "forecast_information_source": "public_forecast_window",
            "forecast_horizon": int(result.snapshot.horizon),
            "bounded_forecast_model_optimal": True,
            "universal_return_bound_certified": False,
            "upper_bound_reason": (
                "The objective is optimal for this bounded forecast model; it is not a "
                "universal bound on realized episode return."
            ),
        }
        forecast_result = replace(result, metrics=metrics, upper_bound_certified=False)
        agent.last_forecast_result = forecast_result
        return forecast_result

    agent = optimization_type(env, solve=solve)
    agent.solver = solver
    agent.tee = bool(tee)
    agent.uses_forecasts = True
    agent.uses_actual_future_timeseries = False
    agent.upper_bound_certified = False
    agent.last_forecast_result = None
    return agent


__all__ = ["make_network_forecast_optimization_agent"]
