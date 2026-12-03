"""Shared, live-state formulations for RTN and STN oracle agents.

The two simulators use different action layouts and processing-time rules, but
share the same inventory, delayed-output, utility, and sales accounting.  This
module normalizes those differences into decision records and keeps the MILP
independent of observations and forecasts.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from typing import Any

import numpy as np
import pyomo.environ as pyo

from environments.penalties import NETWORK_INVENTORY_ATOL, validate_penalty_threshold

from .base import (
    MILPCapabilities,
    MILPOracleAgent,
    MILPOracleError,
    MILPOracleResult,
    OracleSnapshot,
    UnsupportedMILPOracleError,
    objective_value,
    solve_to_global_optimality,
)

_ACTIVE_TOL = 1e-3
_ACTIVE_BATCH = 1.1e-3


def _is_terminal_horizon(data: dict[str, Any], horizon: int | None = None) -> bool:
    """Whether this particular planning window reaches the physical episode end."""

    active_horizon = int(data["horizon"] if horizon is None else horizon)
    episode_horizon = int(data.get("episode_horizon", int(data["time_index"]) + active_horizon))
    return int(data["time_index"]) + active_horizon == episode_horizon


def _product_disposal_costs(env: Any, products: list[str]) -> dict[str, float]:
    """Copy and validate optional per-product terminal disposal rates."""

    configured = getattr(env, "product_disposal_costs", None)
    if configured is None:
        product_data = getattr(env, "prods_dict", {})
        configured = {
            product: (product_data.get(product, {}) or {}).get("disposal_cost", 0.0)
            for product in products
        }
    if not isinstance(configured, Mapping):
        raise UnsupportedMILPOracleError("Product disposal costs must be a product-indexed mapping.")

    costs: dict[str, float] = {}
    for product in products:
        try:
            cost = validate_penalty_threshold(configured.get(product, 0.0))
        except ValueError as error:
            raise UnsupportedMILPOracleError(
                f"Product disposal cost for {product!r} must be finite and nonnegative."
            ) from error
        costs[product] = cost
    return costs


def _snap_inventory_roundoff(inventory: dict[str, float], data: dict[str, Any]) -> None:
    """Snap only nonreactant bound overshoots within the native inventory tolerance."""

    reactants = set(data["reactants"])
    for resource in data["resources"]:
        if resource in reactants:
            continue
        value = float(inventory[resource])
        lower = float(data["lower_bounds"][resource])
        upper = float(data["upper_bounds"][resource])
        if value < lower and lower - value <= NETWORK_INVENTORY_ATOL:
            inventory[resource] = lower
        elif value > upper and value - upper <= NETWORK_INVENTORY_ATOL:
            inventory[resource] = upper


def frozen_series_columns(env: Any, series_name: str) -> dict[Any, np.ndarray] | None:
    """Return copied truth-series columns named by the episode layout, if present.

    The immutable episode snapshot, rather than mutable configuration-like fields,
    is authoritative for an active episode.  ``None`` is reserved for legacy
    test doubles/environments that do not expose the shared exogenous API.
    """

    exogenous = getattr(env, "exogenous_data", None)
    snapshotter = getattr(exogenous, "oracle_snapshot", None)
    if not callable(snapshotter):
        return None
    snapshot = snapshotter()
    if not isinstance(snapshot, dict) or series_name not in snapshot:
        return None
    layout = getattr(env, "exogenous_series_layout", {})
    columns = layout.get(series_name) if isinstance(layout, dict) else None
    if columns is None:
        raise UnsupportedMILPOracleError(
            f"Frozen exogenous series {series_name!r} has no column layout."
        )
    columns = tuple(columns)
    values = np.asarray(snapshot[series_name], dtype=float)
    if values.ndim == 1 and len(columns) == 1:
        values = values.reshape(-1, 1)
    if values.ndim != 2 or values.shape[1] != len(columns):
        raise UnsupportedMILPOracleError(
            f"Frozen exogenous series {series_name!r} does not match its column layout."
        )
    expected_periods = int(getattr(env, "T", values.shape[0]))
    if values.shape[0] < expected_periods:
        raise UnsupportedMILPOracleError(
            f"Frozen exogenous series {series_name!r} does not cover all episode periods."
        )
    if not np.all(np.isfinite(values)):
        raise UnsupportedMILPOracleError(
            f"Frozen exogenous series {series_name!r} contains non-finite values."
        )
    return {name: values[:, index].copy() for index, name in enumerate(columns)}


def _resource_data(env: Any, family: str) -> tuple[OracleSnapshot, dict[str, Any]]:
    """Copy the actual remaining episode data and normalize action dimensions."""

    time_index = int(env.t)
    horizon = int(env.T) - time_index
    if horizon <= 0:
        raise UnsupportedMILPOracleError(f"{family.upper()} has no remaining action periods.")

    tasks = list(env.task_names)
    resources = list(env.resources)
    materials = list(env.materials)
    reactants = list(env.reactants)
    products = list(env.products)
    equipments = list(env.equipments)
    stoich = [dict(row) for row in env.task_stoichs]
    task_equipment = [list(row) for row in env.task_equipments]
    task_utilities = [dict(row) for row in env.task_utilities]
    raw_taus = list(env.task_taus)

    if family == "rtn":
        minimum = np.asarray(env.min_batch, dtype=float).reshape(-1)
        maximum = np.asarray(env.max_batch, dtype=float).reshape(-1)
        if minimum.shape != (len(tasks),) or maximum.shape != minimum.shape:
            raise UnsupportedMILPOracleError("RTN batch limits do not match the task layout.")
        decisions = [
            {"task": i, "equipment_index": None, "equipment": list(task_equipment[i])}
            for i in range(len(tasks))
        ]
        output_delays = [
            {resource: int(raw_taus[i]) for resource, value in stoich[i].items() if value > 0}
            for i in range(len(tasks))
        ]
        equipment_delays = [int(value) for value in raw_taus]
        action_shape = (len(tasks),)
    elif family == "stn":
        minimum = np.asarray(env.min_batch, dtype=float)
        maximum = np.asarray(env.max_batch, dtype=float)
        expected = (len(tasks), len(equipments))
        if minimum.shape != expected or maximum.shape != expected:
            raise UnsupportedMILPOracleError("STN batch limits do not match task/equipment layout.")
        decisions = []
        for i in range(len(tasks)):
            for e, equipment in enumerate(equipments):
                assigned = equipment in task_equipment[i] and maximum[i, e] > 0
                decisions.append(
                    {
                        "task": i,
                        "equipment_index": e,
                        "equipment": [equipment] if assigned else [],
                    }
                )
        minimum = minimum.reshape(-1)
        maximum = maximum.reshape(-1)
        output_delays = []
        equipment_delays = []
        for i, tau_map in enumerate(raw_taus):
            if not isinstance(tau_map, dict):
                raise UnsupportedMILPOracleError("STN processing times must be resource-indexed.")
            delays = {str(resource): int(delay) for resource, delay in tau_map.items()}
            missing = [
                resource
                for resource, value in stoich[i].items()
                if value > 0 and resource not in delays
            ]
            if missing:
                raise UnsupportedMILPOracleError(
                    f"STN task {tasks[i]!r} has no processing time for outputs {missing!r}."
                )
            output_delays.append(
                {resource: delays[resource] for resource, value in stoich[i].items() if value > 0}
            )
            equipment_delays.append(max(delays.values(), default=0))
        action_shape = (len(tasks) * len(equipments),)
    else:
        raise ValueError(f"unknown resource-network family {family!r}")

    if any(delay <= 0 for task_delays in output_delays for delay in task_delays.values()) or any(
        delay <= 0 for delay in equipment_delays
    ):
        raise UnsupportedMILPOracleError(
            f"{family.upper()} oracle requires strictly positive output and equipment-return delays."
        )

    if (
        not np.all(np.isfinite(minimum))
        or not np.all(np.isfinite(maximum))
        or np.any(minimum < 0)
        or np.any(maximum < minimum)
    ):
        raise UnsupportedMILPOracleError(f"{family.upper()} has invalid batch limits.")

    inventory_values = np.asarray(env.inventory, dtype=float).reshape(-1)
    lower_values = np.asarray(env.lower_bounds, dtype=float).reshape(-1)
    upper_values = np.asarray(env.upper_bounds, dtype=float).reshape(-1)
    if any(values.shape != (len(resources),) for values in (inventory_values, lower_values, upper_values)):
        raise UnsupportedMILPOracleError(f"{family.upper()} inventory and bounds do not align.")
    inventory = {name: float(inventory_values[i]) for i, name in enumerate(resources)}
    lower = {name: float(lower_values[i]) for i, name in enumerate(resources)}
    upper = {name: float(upper_values[i]) for i, name in enumerate(resources)}

    frozen_demand = frozen_series_columns(env, "demand")
    if frozen_demand is not None:
        missing_products = [product for product in products if product not in frozen_demand]
        if missing_products:
            raise UnsupportedMILPOracleError(
                f"Frozen demand truth is missing products {missing_products!r}."
            )
    demand = {}
    for product in products:
        if frozen_demand is not None and product in frozen_demand:
            series = frozen_demand[product]
            demand[product] = [
                float(series[period]) if period < len(series) else 0.0
                for period in range(time_index, int(env.T))
            ]
        else:
            legacy = env.demand.get(product, [])
            demand[product] = [
                float(legacy[period]) if period < len(legacy) else 0.0
                for period in range(time_index, int(env.T))
            ]

    frozen_prices = frozen_series_columns(env, "utility_prices")
    used_utilities = {
        utility for task_rates in task_utilities for utility in task_rates
    }
    if frozen_prices is not None:
        missing_utilities = sorted(used_utilities - set(frozen_prices))
        if missing_utilities:
            raise UnsupportedMILPOracleError(
                f"Frozen utility-price truth is missing utilities {missing_utilities!r}."
            )
    utility_prices = {}
    if frozen_prices is not None:
        for utility, series in frozen_prices.items():
            utility_prices[utility] = [
                float(series[period]) if period < len(series) else 0.0
                for period in range(time_index, int(env.T))
            ]
    else:
        for utility, series in env.utility_costs.items():
            utility_prices[utility] = [
                float(series.get(str(period + 1), 0.0))
                for period in range(time_index, int(env.T))
            ]

    pending: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for absolute_time, deliveries in env.delayed_production_queue.items():
        for resource, quantity in deliveries:
            pending[int(absolute_time)][resource] += float(quantity)

    episode_horizon = int(getattr(env, "episode_horizon", env.T))
    if episode_horizon < time_index + horizon:
        raise UnsupportedMILPOracleError(
            f"{family.upper()} planning horizon extends beyond the physical episode horizon."
        )
    disposal_costs = _product_disposal_costs(env, products)

    data = {
        "family": family,
        "time_index": time_index,
        "horizon": horizon,
        "episode_horizon": episode_horizon,
        "action_shape": action_shape,
        "resources": resources,
        "materials": materials,
        "reactants": reactants,
        "intermediates": list(env.intermediates),
        "products": products,
        "equipments": equipments,
        "task_names": tasks,
        "task_stoichs": stoich,
        "task_equipments": task_equipment,
        "task_utilities": task_utilities,
        "task_output_delays": output_delays,
        "task_equipment_return_taus": equipment_delays,
        "decisions": decisions,
        "min_batch": minimum.tolist(),
        "max_batch": maximum.tolist(),
        "inventory": inventory,
        "pending_deliveries": {t: dict(values) for t, values in pending.items()},
        "demand": demand,
        "utility_prices": utility_prices,
        "product_prices": {p: float(env.prods_dict[p]["cost"]) for p in products},
        "product_disposal_costs": disposal_costs,
        "reactant_costs": {r: float(env.raws_dict[r]["cost"]) for r in reactants},
        "lower_bounds": lower,
        "upper_bounds": upper,
        "sanitization_cost_weight": float(getattr(env, "sanitization_cost_weight", 1.0)),
        "cost_coefficient": float(getattr(env, "cost_coefficient", 1.0)),
    }
    return OracleSnapshot(family, time_index, horizon, data), data


def _build_resource_model(data: dict[str, Any]) -> tuple[pyo.ConcreteModel, dict[str, Any]]:
    """Build the exact delayed-flow MILP on the native feasible-inventory domain."""

    horizon = int(data["horizon"])
    decisions = data["decisions"]
    decision_count = len(decisions)
    tasks = data["task_names"]
    resources = data["resources"]
    materials = data["materials"]
    reactants = set(data["reactants"])
    products = set(data["products"])
    equipments = set(data["equipments"])
    min_batch = data["min_batch"]
    max_batch = data["max_batch"]
    stoich = data["task_stoichs"]
    output_delays = data["task_output_delays"]
    equipment_delays = data["task_equipment_return_taus"]
    decisions_by_task = {
        task: [d for d, decision in enumerate(decisions) if decision["task"] == task]
        for task in range(len(tasks))
    }

    m = pyo.ConcreteModel()
    m.D = pyo.RangeSet(0, decision_count - 1)
    m.K = pyo.RangeSet(0, horizon - 1)
    m.R = pyo.Set(initialize=resources, ordered=True)
    m.M = pyo.Set(initialize=materials, ordered=True)
    m.P = pyo.Set(initialize=data["products"], ordered=True)
    m.batch = pyo.Var(m.D, m.K, domain=pyo.NonNegativeReals)
    m.start = pyo.Var(m.D, m.K, domain=pyo.Binary)
    m.request = pyo.Var(m.D, m.K, domain=pyo.Binary)
    m.candidate = pyo.Var(m.D, m.K, domain=pyo.Binary)
    m.material_ok = pyo.Var(m.D, m.K, domain=pyo.Binary)
    m.inv_pre = pyo.Var(m.R, m.K, domain=pyo.NonNegativeReals)
    m.inv_end = pyo.Var(m.R, m.K, domain=pyo.NonNegativeReals)
    m.post_task = pyo.Var(m.M, m.K, domain=pyo.Reals)
    m.sales = pyo.Var(m.P, m.K, domain=pyo.Reals)
    m.unmet = pyo.Var(m.P, m.K, domain=pyo.NonNegativeReals)
    m.deficit = pyo.Var(list(reactants), m.K, domain=pyo.NonNegativeReals)
    m.reactant_positive = pyo.Var(list(reactants), m.K, domain=pyo.Binary)

    m.Flow = pyo.ConstraintList()
    m.Bounds = pyo.ConstraintList()
    m.Action = pyo.ConstraintList()
    m.EquipmentOrder = pyo.ConstraintList()
    m.MaterialEligibility = pyo.ConstraintList()
    m.Sales = pyo.ConstraintList()
    m.ReactantSplit = pyo.ConstraintList()

    # All equipment inventories in the native networks represent whole units.
    # This integrality is what makes the simulator's `inventory > 0` test equal
    # to the MILP's one-unit availability indicator.
    for equipment in equipments:
        values = [data["inventory"][equipment], data["lower_bounds"][equipment], data["upper_bounds"][equipment]]
        if any(abs(value - round(value)) > 1e-7 for value in values):
            raise UnsupportedMILPOracleError(
                f"Equipment {equipment!r} has fractional unit counts; its native `> 0` "
                "allocation rule is not represented by the whole-unit MILP."
            )
        for deliveries in data["pending_deliveries"].values():
            quantity = float(deliveries.get(equipment, 0.0))
            if abs(quantity - round(quantity)) > 1e-7:
                raise UnsupportedMILPOracleError(
                    f"Pending equipment return for {equipment!r} is fractional."
                )

    # Native sanitization visits task/action entries in this exact order.  A
    # positive minimum above the activation threshold cannot encode idle, so
    # every such entry is an attempt; accepted starts are the deterministic
    # earliest feasible uses of each available equipment unit.
    enough_keys = []
    for d, decision in enumerate(decisions):
        task = decision["task"]
        minimum = float(min_batch[d])
        mandatory = minimum > _ACTIVE_TOL
        if max_batch[d] <= _ACTIVE_TOL:
            for k in range(horizon):
                m.request[d, k].fix(0)
                m.material_ok[d, k].fix(1)
            continue
        for k in range(horizon):
            if mandatory:
                m.request[d, k].fix(1)
            if mandatory:
                consumed_resources = [
                    (resource, -float(value))
                    for resource, value in stoich[task].items()
                    if resource in materials
                    and resource not in reactants
                    and float(value) < 0
                ]
                for resource, _coefficient in consumed_resources:
                    enough_keys.append((d, resource, k))
                # A task with no non-reactant consumption is material-feasible.
                if not consumed_resources:
                    m.material_ok[d, k].fix(1)
            else:
                m.material_ok[d, k].fix(1)

    m.E = pyo.Set(dimen=3, initialize=enough_keys)
    m.enough = pyo.Var(m.E, domain=pyo.Binary)
    for d, resource, k in enough_keys:
        task = decisions[d]["task"]
        coefficient = -float(stoich[task][resource])
        threshold = coefficient * float(min_batch[d])
        available = m.inv_pre[resource, k] - data["lower_bounds"][resource]
        big_m = max(
            1.0,
            data["upper_bounds"][resource] - data["lower_bounds"][resource] + threshold + 1.0,
        )
        epsilon = 1e-7
        m.MaterialEligibility.add(available >= threshold - big_m * (1 - m.enough[d, resource, k]))
        m.MaterialEligibility.add(
            available <= threshold - epsilon + big_m * m.enough[d, resource, k]
        )

    for d, decision in enumerate(decisions):
        task = decision["task"]
        mandatory = float(min_batch[d]) > _ACTIVE_TOL
        for k in range(horizon):
            consumed_resources = [
                resource
                for resource, value in stoich[task].items()
                if resource in materials
                and resource not in reactants
                and float(value) < 0
            ] if mandatory else []
            if mandatory and consumed_resources:
                for resource in consumed_resources:
                    m.MaterialEligibility.add(m.material_ok[d, k] <= m.enough[d, resource, k])
                m.MaterialEligibility.add(
                    m.material_ok[d, k]
                    >= sum(m.enough[d, resource, k] for resource in consumed_resources)
                    - len(consumed_resources)
                    + 1
                )
            if mandatory:
                m.Action.add(m.candidate[d, k] == m.material_ok[d, k])
            else:
                m.Action.add(m.candidate[d, k] == m.request[d, k])

            equipment_indices = list(decision["equipment"])
            free_terms = []
            for equipment in equipment_indices:
                earlier = [
                    j
                    for j in range(d)
                    if equipment in decisions[j]["equipment"]
                ]
                remaining = m.inv_pre[equipment, k] - sum(m.start[j, k] for j in earlier)
                free = pyo.Var(domain=pyo.Binary)
                setattr(m, f"free_{d}_{k}_{resources.index(equipment)}", free)
                upper_units = max(1.0, data["upper_bounds"][equipment])
                m.EquipmentOrder.add(remaining >= free)
                m.EquipmentOrder.add(remaining <= upper_units * free)
                m.EquipmentOrder.add(remaining >= 0)
                free_terms.append(free)

            m.Action.add(m.start[d, k] <= m.candidate[d, k])
            for free in free_terms:
                m.Action.add(m.start[d, k] <= free)
            if free_terms:
                m.Action.add(
                    m.start[d, k] >= m.candidate[d, k] + sum(free_terms) - len(free_terms)
                )
            else:
                m.Action.add(m.start[d, k] == m.candidate[d, k])

            if float(max_batch[d]) <= _ACTIVE_TOL:
                m.Action.add(m.start[d, k] == 0)
                m.Action.add(m.batch[d, k] == 0)
            else:
                batch_minimum = (
                    float(min_batch[d])
                    if mandatory
                    else max(float(min_batch[d]), _ACTIVE_BATCH)
                )
                m.Action.add(m.batch[d, k] >= batch_minimum * m.start[d, k])
                m.Action.add(m.batch[d, k] <= float(max_batch[d]) * m.start[d, k])
                for resource, value in stoich[task].items():
                    if resource in materials and resource not in reactants and float(value) < 0:
                        available = m.inv_pre[resource, k] - data["lower_bounds"][resource]
                        m.Action.add(-float(value) * m.batch[d, k] <= available)

    # Inventory at each action time includes pending native deliveries and
    # outputs/equipment returns from previously accepted starts.
    for k in range(horizon):
        absolute_time = data["time_index"] + k
        for resource in resources:
            previous = data["inventory"][resource] if k == 0 else m.inv_end[resource, k - 1]
            pending = float(data["pending_deliveries"].get(absolute_time, {}).get(resource, 0.0))
            produced = []
            returned = []
            for d, decision in enumerate(decisions):
                task = decision["task"]
                for output, delay in output_delays[task].items():
                    if output == resource and delay > 0 and k - delay >= 0:
                        produced.append(float(stoich[task][resource]) * m.batch[d, k - delay])
                if resource in decision["equipment"]:
                    delay = int(equipment_delays[task])
                    if delay > 0 and k - delay >= 0:
                        returned.append(m.start[d, k - delay])
            m.Flow.add(
                m.inv_pre[resource, k]
                == previous + pending + sum(produced) + sum(returned)
            )

            lo = float(data["lower_bounds"][resource])
            hi = float(data["upper_bounds"][resource])
            # Due deliveries are incorporated before the action at this
            # boundary.  They must fit even when the action later consumes or
            # sells some of the arriving inventory.
            if resource not in reactants:
                m.Bounds.add(m.inv_pre[resource, k] >= lo)
                m.Bounds.add(m.inv_pre[resource, k] <= hi)
            if resource in equipments:
                m.Flow.add(
                    m.inv_end[resource, k]
                    == m.inv_pre[resource, k]
                    - sum(m.start[d, k] for d, decision in enumerate(decisions) if resource in decision["equipment"])
                )
            elif resource in materials:
                consumption = sum(
                    max(-float(stoich[task][resource]), 0.0)
                    * sum(m.batch[d, k] for d in decisions_by_task[task])
                    for task in range(len(tasks))
                )
                m.Flow.add(m.post_task[resource, k] == m.inv_pre[resource, k] - consumption)
                if resource in reactants:
                    max_consumption = sum(
                        max(-float(stoich[task][resource]), 0.0)
                        * sum(float(max_batch[d]) for d in decisions_by_task[task])
                        for task in range(len(tasks))
                    )
                    max_positive = (
                        max(data["inventory"][resource], 0.0)
                        + sum(
                            float(deliveries.get(resource, 0.0))
                            for deliveries in data["pending_deliveries"].values()
                        )
                        + horizon
                        * sum(
                            max(float(stoich[task][resource]), 0.0)
                            * sum(float(max_batch[d]) for d in decisions_by_task[task])
                            for task in range(len(tasks))
                        )
                    )
                    big_m = max(1.0, max_consumption + max_positive + 1.0)
                    m.ReactantSplit.add(
                        m.inv_end[resource, k] - m.deficit[resource, k]
                        == m.post_task[resource, k]
                    )
                    m.ReactantSplit.add(
                        m.inv_end[resource, k]
                        <= max_positive * m.reactant_positive[resource, k]
                    )
                    m.ReactantSplit.add(
                        m.deficit[resource, k]
                        <= big_m * (1 - m.reactant_positive[resource, k])
                    )
                else:
                    m.Bounds.add(m.post_task[resource, k] >= lo)
                    m.Bounds.add(m.post_task[resource, k] <= hi)
                    if resource in products:
                        demand = float(data["demand"].get(resource, [0.0] * horizon)[k])
                        if demand <= 0:
                            needed = -demand
                            m.Sales.add(m.sales[resource, k] + m.unmet[resource, k] == needed)
                            m.Sales.add(m.sales[resource, k] >= 0)
                            m.Sales.add(m.sales[resource, k] <= m.post_task[resource, k] - lo)
                        else:
                            m.Sales.add(m.sales[resource, k] == -demand)
                            m.Sales.add(m.unmet[resource, k] == 0)
                        m.Flow.add(
                            m.inv_end[resource, k]
                            == m.post_task[resource, k] - m.sales[resource, k]
                        )
                    else:
                        m.Flow.add(m.inv_end[resource, k] == m.post_task[resource, k])
            else:
                m.Flow.add(m.inv_end[resource, k] == m.inv_pre[resource, k])
            if resource not in reactants:
                m.Bounds.add(m.inv_end[resource, k] >= lo)
                m.Bounds.add(m.inv_end[resource, k] <= hi)

    # The terminal state is published after deliveries due at T.  It has no
    # action or reward accounting, but its physical inventory must still be
    # within bounds (including delayed outputs and equipment returns generated
    # by this plan).
    terminal_time = int(data["time_index"]) + horizon
    terminal_pending = data["pending_deliveries"].get(terminal_time, {})
    terminal_inventory_by_resource = {}
    for resource in resources:
        if resource in reactants:
            continue
        terminal_arrivals = [float(terminal_pending.get(resource, 0.0))]
        for d, decision in enumerate(decisions):
            task = decision["task"]
            for output, delay in output_delays[task].items():
                if output != resource or int(delay) <= 0:
                    continue
                for k in range(horizon):
                    due_time = int(data["time_index"]) + k + int(delay)
                    if due_time == terminal_time:
                        terminal_arrivals.append(float(stoich[task][resource]) * m.batch[d, k])
            if resource in decision["equipment"]:
                delay = int(equipment_delays[task])
                if delay > 0:
                    for k in range(horizon):
                        due_time = int(data["time_index"]) + k + delay
                        if due_time == terminal_time:
                            terminal_arrivals.append(m.start[d, k])

        terminal_inventory = (
            m.inv_end[resource, horizon - 1] + sum(terminal_arrivals)
        )
        terminal_inventory_by_resource[resource] = terminal_inventory
        m.Bounds.add(terminal_inventory >= float(data["lower_bounds"][resource]))
        m.Bounds.add(terminal_inventory <= float(data["upper_bounds"][resource]))

    terminal_disposal = 0.0
    if _is_terminal_horizon(data, horizon):
        m.nonnegative_terminal_stock = pyo.Var(pyo.Any, domain=pyo.NonNegativeReals)
        for product in data["products"]:
            rate = float(data.get("product_disposal_costs", {}).get(product, 0.0))
            if rate <= 0.0:
                continue
            future_pipeline = [
                max(float(amount), 0.0)
                for due_time, deliveries in data["pending_deliveries"].items()
                if int(due_time) > terminal_time
                for resource, amount in deliveries.items()
                if resource == product
            ]
            future_pipeline.extend(
                max(float(stoich[decision["task"]].get(product, 0.0)), 0.0) * m.batch[d, k]
                for d, decision in enumerate(decisions)
                for k in range(horizon)
                if int(data["time_index"])
                + k
                + int(output_delays[decision["task"]].get(product, 0))
                > terminal_time
            )
            on_hand = terminal_inventory_by_resource[product]
            if data["lower_bounds"][product] < 0.0:
                nonnegative_stock = m.nonnegative_terminal_stock[product]
                m.Bounds.add(nonnegative_stock >= on_hand)
                on_hand = nonnegative_stock
            terminal_disposal += rate * (on_hand + sum(future_pipeline))

    utility_cost = 0.0
    for k in range(horizon):
        for d, decision in enumerate(decisions):
            task = decision["task"]
            for utility, rate in data["task_utilities"][task].items():
                prices = data["utility_prices"].get(utility, [])
                price = float(prices[k]) if k < len(prices) else 0.0
                utility_cost += float(rate) * price * m.batch[d, k]

    revenue = sum(
        float(data["product_prices"][product]) * m.sales[product, k]
        for product in products
        for k in range(horizon)
    )
    unmet_penalty = 1.5 * sum(
        float(data["product_prices"][product]) * m.unmet[product, k]
        for product in products
        for k in range(horizon)
    )
    reactant_credit = sum(
        float(data["reactant_costs"][resource]) * m.deficit[resource, k]
        for resource in reactants
        for k in range(horizon)
    )
    safety_cost = 0.0
    cost_scale = data["cost_coefficient"] * data["sanitization_cost_weight"]
    for d in range(decision_count):
        minimum = float(min_batch[d])
        mandatory = minimum > _ACTIVE_TOL
        for k in range(horizon):
            if mandatory:
                safety_cost += cost_scale * (1 - m.start[d, k])
            elif data["family"] == "rtn" and 1e-4 < minimum <= _ACTIVE_TOL:
                # RTN compares the unthresholded scaled action against its
                # sanitized value, so a positive sub-threshold minimum still
                # incurs one native sanitization count when idle.
                safety_cost += cost_scale * (1 - m.start[d, k])
            else:
                safety_cost += cost_scale * (m.candidate[d, k] - m.start[d, k])

    reward_expression = (
        revenue
        - unmet_penalty
        - utility_cost
        + reactant_credit
        - terminal_disposal
    )
    m.operating_reward = pyo.Expression(expr=reward_expression)
    m.terminal_disposal_cost = pyo.Expression(expr=terminal_disposal)
    m.safety_cost = pyo.Expression(expr=safety_cost)
    m.obj = pyo.Objective(expr=m.operating_reward - m.safety_cost, sense=pyo.maximize)
    return m, {"decisions_by_task": decisions_by_task}


def _encode_plan(data: dict[str, Any], model: pyo.ConcreteModel) -> np.ndarray:
    """Convert optimized physical starts/batches to native normalized actions."""

    horizon = int(data["horizon"])
    plan = np.full((horizon, len(data["decisions"])), -1.0, dtype=np.float32)
    for d in range(len(data["decisions"])):
        lo = float(data["min_batch"][d])
        hi = float(data["max_batch"][d])
        for k in range(horizon):
            if float(pyo.value(model.start[d, k])) < 0.5:
                continue
            batch = float(pyo.value(model.batch[d, k]))
            if hi > lo + 1e-12:
                plan[k, d] = np.float32(np.clip(2.0 * (batch - lo) / (hi - lo) - 1.0, -1.0, 1.0))
    return plan


def _score_resource_plan(data: dict[str, Any], plan: np.ndarray) -> tuple[float, float, dict[str, Any]]:
    """Replay normalized actions in a pure simulator matching the native code."""

    inventory = dict(data["inventory"])
    pending: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for absolute_time, deliveries in data["pending_deliveries"].items():
        for resource, quantity in deliveries.items():
            pending[int(absolute_time)][resource] += float(quantity)

    decisions = data["decisions"]
    task_names = data["task_names"]
    resources = data["resources"]
    materials = set(data["materials"])
    reactants = set(data["reactants"])
    products = set(data["products"])
    equipments = set(data["equipments"])
    stoich = data["task_stoichs"]
    normalized_min = np.asarray(data["min_batch"], dtype=float)
    normalized_max = np.asarray(data["max_batch"], dtype=float)
    total_reward = total_cost = revenue_total = utility_total = unmet_total = reactant_total = 0.0
    sanitizer_count = inventory_violation_count = arrival_violation_count = 0.0
    terminal_arrival_violation_count = 0.0
    batch_plan = np.zeros((int(data["horizon"]), len(decisions)), dtype=float)

    for k, raw_row in enumerate(np.asarray(plan, dtype=float)):
        absolute_time = int(data["time_index"]) + k

        scaled = 0.5 * (np.clip(raw_row, -1.0, 1.0) + 1.0) * (normalized_max - normalized_min) + normalized_min
        candi = scaled.copy()
        candi[scaled <= _ACTIVE_TOL] = 0.0
        for d, decision in enumerate(decisions):
            if candi[d] <= 1e-3:
                continue
            task = int(decision["task"])
            max_feasible = float("inf")
            for resource in materials:
                coefficient = float(stoich[task].get(resource, 0.0))
                if resource in reactants or coefficient >= 0:
                    continue
                available = max(inventory[resource] - data["lower_bounds"][resource], 0.0)
                max_feasible = min(max_feasible, available / abs(coefficient))
            if max_feasible < candi[d]:
                if max_feasible < normalized_min[d]:
                    candi[d] = 0.0
                else:
                    candi[d] = max_feasible

        sanitized = np.zeros_like(candi)
        equipment_inventory = dict(inventory)
        for d, decision in enumerate(decisions):
            if candi[d] <= 1e-8:
                continue
            required = decision["equipment"]
            if any(equipment_inventory[equipment] <= 0 for equipment in required):
                continue
            sanitized[d] = candi[d]
            for equipment in required:
                equipment_inventory[equipment] -= 1.0
        comparison_scaled = scaled.copy()
        if data["family"] == "stn":
            comparison_scaled[comparison_scaled <= _ACTIVE_TOL] = 0.0
        sanitizer_count += float(np.sum(np.abs(comparison_scaled - sanitized) > 1e-4))
        batch_plan[k] = sanitized

        new_inventory = dict(inventory)
        task_batches = defaultdict(float)
        for d, batch in enumerate(sanitized):
            if batch <= 0:
                continue
            task = int(decisions[d]["task"])
            task_batches[task] += float(batch)
            for resource, coefficient in stoich[task].items():
                if float(coefficient) > 0:
                    delay = int(data["task_output_delays"][task][resource])
                    pending[absolute_time + delay][resource] += float(coefficient) * float(batch)
        for task, batch in task_batches.items():
            for resource in materials:
                coefficient = min(float(stoich[task].get(resource, 0.0)), 0.0)
                new_inventory[resource] += coefficient * batch

        _snap_inventory_roundoff(new_inventory, data)

        bad = []
        for resource in resources:
            if resource in reactants:
                continue
            if (
                new_inventory[resource] < data["lower_bounds"][resource]
                or new_inventory[resource] > data["upper_bounds"][resource]
            ):
                bad.append(resource)

        step_safety_cost = float(len(bad))
        if bad:
            inventory_violation_count += float(len(bad))
        else:
            for d, batch in enumerate(sanitized):
                if batch <= 0:
                    continue
                task = int(decisions[d]["task"])
                for equipment in decisions[d]["equipment"]:
                    new_inventory[equipment] -= 1.0
                    delay = int(data["task_equipment_return_taus"][task])
                    pending[absolute_time + delay][equipment] += 1.0

        step_revenue = step_unmet = step_utility = step_reactant = 0.0
        demand_index = k
        for product in data["products"]:
            signed_demand = float(data["demand"].get(product, [0.0] * data["horizon"])[demand_index])
            available = max(new_inventory[product] - data["lower_bounds"][product], 0.0)
            sold = min(available, -signed_demand)
            step_revenue += sold * float(data["product_prices"][product])
            unmet = -signed_demand - min(-signed_demand, available)
            step_unmet += 1.5 * unmet * float(data["product_prices"][product])
            new_inventory[product] -= sold
        for resource in data["reactants"]:
            deficit = max(-new_inventory[resource], 0.0)
            step_reactant += deficit * float(data["reactant_costs"][resource])
            new_inventory[resource] = max(new_inventory[resource], 0.0)
        for d, batch in enumerate(sanitized):
            task = int(decisions[d]["task"])
            prices = data["utility_prices"]
            for utility, rate in data["task_utilities"][task].items():
                series = prices.get(utility, [])
                utility_price = float(series[k]) if k < len(series) else 0.0
                step_utility += float(rate) * utility_price * float(batch)

        # Native RTN/STN transitions publish the next state after applying
        # deliveries due at that boundary.  Charge only resources newly pushed
        # out of bounds; a resource already charged by the action-boundary
        # check must not be charged a second time for the same transition.
        next_time = absolute_time + 1
        already_violating = set(bad)
        _snap_inventory_roundoff(new_inventory, data)
        for resource in resources:
            if resource in reactants:
                continue
            if (
                new_inventory[resource] < data["lower_bounds"][resource]
                or new_inventory[resource] > data["upper_bounds"][resource]
            ):
                already_violating.add(resource)
        for resource, amount in pending.pop(next_time, {}).items():
            new_inventory[resource] += amount
        _snap_inventory_roundoff(new_inventory, data)
        newly_violating = []
        for resource in resources:
            if resource in reactants or resource in already_violating:
                continue
            if (
                new_inventory[resource] < data["lower_bounds"][resource]
                or new_inventory[resource] > data["upper_bounds"][resource]
            ):
                newly_violating.append(resource)
        arrival_violation_count += float(len(newly_violating))
        step_safety_cost += float(len(newly_violating))
        if next_time == int(data["time_index"]) + int(data["horizon"]):
            terminal_arrival_violation_count += float(len(newly_violating))

        step_reward = step_revenue - step_unmet - step_utility + step_reactant
        step_cost = data["cost_coefficient"] * (
            step_safety_cost + data["sanitization_cost_weight"] * float(
                np.sum(np.abs(comparison_scaled - sanitized) > 1e-4)
            )
        )
        total_reward += step_reward
        total_cost += step_cost
        revenue_total += step_revenue
        utility_total += step_utility
        unmet_total += step_unmet
        reactant_total += step_reactant
        inventory = new_inventory

    terminal_disposal_cost = 0.0
    if _is_terminal_horizon(data, int(data["horizon"])):
        terminal_time = int(data["time_index"]) + int(data["horizon"])
        disposal_costs = data.get("product_disposal_costs", {})
        for product in data["products"]:
            rate = float(disposal_costs.get(product, 0.0))
            if rate <= 0.0:
                continue
            on_hand = max(float(inventory[product]), 0.0)
            outstanding = sum(
                max(float(amount), 0.0)
                for due_time, deliveries in pending.items()
                if int(due_time) > terminal_time
                for resource, amount in deliveries.items()
                if resource == product
            )
            terminal_disposal_cost += rate * (on_hand + outstanding)
        total_reward -= terminal_disposal_cost

    return total_reward, total_cost, {
        "revenue": revenue_total,
        "utility_cost": utility_total,
        "unmet_demand_penalty": unmet_total,
        "reactant_deficit_reward": reactant_total,
        "terminal_disposal_cost": terminal_disposal_cost,
        "sanitization_cost": data["cost_coefficient"] * data["sanitization_cost_weight"] * sanitizer_count,
        "inventory_violation_cost": data["cost_coefficient"]
        * (inventory_violation_count + arrival_violation_count),
        "arrival_inventory_violation_cost": data["cost_coefficient"] * arrival_violation_count,
        "terminal_arrival_inventory_violation_cost": data["cost_coefficient"]
        * terminal_arrival_violation_count,
        "physical_batch_plan": batch_plan.tolist(),
    }


class ResourceNetworkMILPAgent(MILPOracleAgent):
    """Shared oracle implementation for live-state RTN and STN models."""

    family = "resource_network"
    capabilities = MILPCapabilities(
        family="resource_network",
        supported=True,
        problem_class="MILP",
        uses_actual_future_timeseries=True,
        upper_bound_certified=False,
        reason=(
            "Uses copied actual demand, utility prices, live inventory, and pending "
            "deliveries. It optimizes native penalized return over trajectories with "
            "no physical inventory violations; no unrestricted-return bound is claimed."
        ),
    )

    def solve(self) -> MILPOracleResult:
        snapshot, data = _resource_data(self.env, self.family)
        model, _ = _build_resource_model(data)
        results = solve_to_global_optimality(
            model, self.solver, tee=self.tee, problem_class=f"{self.family.upper()} MILP"
        )
        value = objective_value(model)
        plan = _encode_plan(data, model)
        predicted_reward, predicted_cost, reward_metrics = _score_resource_plan(data, plan)
        predicted_return = predicted_reward - predicted_cost
        if not np.isclose(value, predicted_return, rtol=1e-6, atol=1e-5):
            raise MILPOracleError(
                f"{self.family.upper()} model objective disagrees with independent native-rule "
                f"scoring: {value} versus {predicted_return}."
            )
        if predicted_cost - reward_metrics["sanitization_cost"] > 1e-6:
            raise MILPOracleError(
                f"{self.family.upper()} plan incurred an unmodeled physical inventory cost."
            )
        action = self._validate_action(plan[0].reshape(data["action_shape"]))
        result = MILPOracleResult(
            family=self.family,
            action=action,
            plan=plan.reshape((data["horizon"],) + data["action_shape"]),
            objective_value=value,
            objective_sense="maximize",
            problem_class="MILP",
            solver_status=str(results.solver.status),
            termination_condition=str(results.solver.termination_condition),
            snapshot=snapshot,
            realized_reward=None,
            realized_return=None,
            realized_cost=None,
            upper_bound_certified=False,
            objective_metric="penalized_return",
            safety_budget=None,
            metrics={
                **reward_metrics,
                "periods_solved": data["horizon"],
                "predicted_reward": predicted_reward,
                "predicted_cost": predicted_cost,
                "predicted_return": predicted_return,
                "predicted_return_independently_scored": True,
                "planning_domain": "zero physical inventory violations; native action sanitization is costed",
                "upper_bound_reason": (
                    "The model is restricted to physically inventory-feasible trajectories and "
                    "scores native action-sanitization costs; it is not an unrestricted-return bound."
                ),
            },
        )
        self.last_result = result
        return result


__all__ = ["ResourceNetworkMILPAgent"]
