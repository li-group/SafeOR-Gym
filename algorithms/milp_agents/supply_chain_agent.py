"""Full-remaining-horizon MILP oracle for the multi-echelon supply chain."""

from __future__ import annotations

from typing import Any

import numpy as np
import pyomo.environ as pyo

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
from .network_common import frozen_series_columns
from environments.penalties import NETWORK_INVENTORY_ATOL

_ACTION_EPS = 1e-3


def _supply_objective_tolerance(model_value: float, replay_value: float, scale: float) -> float:
    """Allow tight absolute error plus relative error for cancellation-heavy scores."""

    objective_scale = max(
        1.0, abs(float(model_value)), abs(float(replay_value)), abs(float(scale))
    )
    # The independent scorer encodes orders through the simulator's float32 action space.
    return 2e-5 + 2 * np.finfo(np.float32).eps * objective_scale


def _supply_data(env: Any) -> tuple[OracleSnapshot, dict[str, Any]]:
    """Copy live state, pending flows, and immutable actual demand truth."""

    current = int(env.t)
    horizon = int(env.T) - current
    if horizon <= 0:
        raise UnsupportedMILPOracleError("Supply Chain has no remaining action periods.")
    episode_horizon = int(env.T)
    true_episode_horizon = int(getattr(env, "episode_horizon", episode_horizon))
    surplus_charge = float(getattr(env, "surplus_charge", 0.0))
    if not np.isfinite(surplus_charge) or surplus_charge < 0:
        raise UnsupportedMILPOracleError(
            "Supply Chain surplus charge must be finite and nonnegative."
        )
    routes = [tuple(route) for route in env.reordering_routes]
    retail_routes = [tuple(route) for route in env.retailer_routes]
    # The native main-node inventory vector excludes raw distributors. Their
    # order routes are external supply (capacity/procurement constrained), not
    # conserved on-hand stock, so no raw-node inventory equation is introduced.
    nodes = [int(node) for node in env.main_nodes]
    route_index = {route: i for i, route in enumerate(routes)}
    node_index = {node: i for i, node in enumerate(nodes)}
    if len(route_index) != len(routes) or len(node_index) != len(nodes):
        raise UnsupportedMILPOracleError("Supply Chain route/node identifiers are not unique.")

    start = current + 1
    demand_columns = frozen_series_columns(env, "demand")
    if demand_columns is None:
        demand_columns = {
            route: np.asarray(env.demand.get(route, []), dtype=float).copy()
            for route in retail_routes
        }
    demand = {}
    for route in retail_routes:
        if route not in demand_columns:
            raise UnsupportedMILPOracleError(f"No demand truth is available for {route!r}.")
        values = np.asarray(demand_columns[route], dtype=float).reshape(-1)
        if len(values) < int(env.T) or not np.all(np.isfinite(values[: int(env.T)])):
            raise UnsupportedMILPOracleError(f"Demand truth for {route!r} is incomplete/non-finite.")
        remaining = values[current : int(env.T)].copy()
        if np.any(remaining < -1e-9):
            raise UnsupportedMILPOracleError(
                "Negative demand is outside the verified zero-safety Supply Chain domain."
            )
        demand[route] = np.maximum(remaining, 0.0).tolist()

    inventory = np.asarray(env.I, dtype=float)
    initial_inventory = {
        node: float(inventory[current, node_index[node]]) for node in nodes
    }
    for node, stock in initial_inventory.items():
        if -NETWORK_INVENTORY_ATOL <= stock < 0.0:
            initial_inventory[node] = 0.0
    initial_pipeline = {route: float(env.Tt[route][current]) for route in routes}
    historical_orders = {
        route: np.asarray(env.R[route], dtype=float)[: current + 1].copy() for route in routes
    }
    # Inventory and pipeline are snapshotted after arrivals due at ``start``:
    # those quantities are already on hand, and are no longer in Tt[current].
    # Bb[start] is the backlog entering the next native action period.
    initial_backlog = {route: float(env.Bb[route][start]) for route in retail_routes}
    capacities = {route: float(env.reordering_route_capacity[route]) for route in routes}
    lead_times = {route: int(env.lead_times[route]) for route in routes}
    if any(value < 0 for value in lead_times.values()):
        raise UnsupportedMILPOracleError("Negative lead times are not supported.")
    if any(not np.isfinite(value) or value < 0 for value in capacities.values()):
        raise UnsupportedMILPOracleError("Route capacities must be finite and nonnegative.")

    inventory_capacity = {node: float(env.inv_capacity.get(node, np.inf)) for node in nodes}
    if any(value < 0 for value in inventory_capacity.values()):
        raise UnsupportedMILPOracleError("Negative inventory capacities are not supported.")
    inventory_holding = {node: float(env.inventory_holding_cost.get(node, 0.0)) for node in nodes}
    material_holding = {route: float(env.material_holding_cost.get(route, 0.0)) for route in routes}
    unit_price = {
        route: float(env.unit_price.get(route, 0.0)) for route in set(routes) | set(retail_routes)
    }
    backlog_penalty = {
        route: float(env.unfulfilled_utility_penalty.get(route, 0.0)) for route in retail_routes
    }
    raw_distributors = sorted(set(int(node) for node in env.raw_distributors))
    operating_cost = {int(node): float(value) for node, value in env.operating_cost.items()}
    production_yield = {int(node): float(value) for node, value in env.production_yield.items()}
    if any(value <= 0 for value in production_yield.values()):
        raise UnsupportedMILPOracleError("Producer yields must be strictly positive.")

    retailers = list(range(int(env.num_markets), int(env.num_markets + env.num_retailers)))
    retail_set = set(retail_routes)
    retail_routes_by_node = {
        node: [
            (node, destination)
            for destination in env.j_out.get(node, [])
            if (node, destination) in retail_set
        ]
        for node in nodes
    }
    if any(route[0] not in node_index or route[1] not in range(int(env.num_markets))
           for route in retail_routes):
        raise UnsupportedMILPOracleError("Retailer routes do not match the native node layout.")

    data = {
        "time_index": current,
        "start_period": start,
        "horizon": horizon,
        "episode_horizon": episode_horizon,
        "true_episode_horizon": true_episode_horizon,
        "terminal_charge_enabled": episode_horizon >= true_episode_horizon,
        "routes": routes,
        "retail_routes": retail_routes,
        "main_nodes": nodes,
        "route_index": route_index,
        "node_index": node_index,
        "retailers": retailers,
        "retailer_routes_by_node": retail_routes_by_node,
        "raw_distributors": raw_distributors,
        "demand": demand,
        "initial_inventory": initial_inventory,
        "initial_pipeline": initial_pipeline,
        "historical_orders": historical_orders,
        "initial_backlog": initial_backlog,
        "capacities": capacities,
        "lead_times": lead_times,
        "inventory_capacity": inventory_capacity,
        "inventory_holding_cost": inventory_holding,
        "material_holding_cost": material_holding,
        "unit_price": unit_price,
        "backlog_penalty": backlog_penalty,
        "surplus_charge": surplus_charge,
        "operating_cost": operating_cost,
        "production_yield": production_yield,
    }
    return OracleSnapshot("supply_chain", current, horizon, data), data


def _build_supply_model(data: dict[str, Any]) -> pyo.ConcreteModel:
    """Encode native order, lead-time, inventory, sales, and backlog equations."""

    routes = data["routes"]
    retail_routes = data["retail_routes"]
    nodes = data["main_nodes"]
    route_index = data["route_index"]
    periods = range(data["start_period"], data["episode_horizon"] + 1)
    start = data["start_period"]
    final = data["episode_horizon"]
    m = pyo.ConcreteModel(name="SupplyChainNativeRewardOracle")
    m.R = pyo.Set(initialize=range(len(routes)), ordered=True)
    m.Retail = pyo.Set(initialize=range(len(retail_routes)), ordered=True)
    m.N = pyo.Set(initialize=range(len(nodes)), ordered=True)
    m.P = pyo.RangeSet(start, final)
    m.Order = pyo.Var(m.R, m.P, domain=pyo.NonNegativeReals)
    m.OrderActive = pyo.Var(m.R, m.P, domain=pyo.Binary)
    m.Inventory = pyo.Var(m.N, m.P, domain=pyo.NonNegativeReals)
    m.Pipeline = pyo.Var(m.R, m.P, domain=pyo.NonNegativeReals)
    m.Sales = pyo.Var(m.Retail, m.P, domain=pyo.NonNegativeReals)
    m.Backlog = pyo.Var(m.Retail, m.P, domain=pyo.NonNegativeReals)
    m.SalesBranch = pyo.Var(m.Retail, m.P, domain=pyo.Binary)
    m.ActionDomain = pyo.ConstraintList()
    m.Flows = pyo.ConstraintList()
    m.SalesLogic = pyo.ConstraintList()
    m.Safety = pyo.ConstraintList()

    def add_inventory_bounds(expression, capacity: float) -> None:
        """Bound stock without passing a constant bool to Pyomo."""

        value = pyo.value(expression, exception=False)
        if value is None:
            m.Safety.add(expression >= 0.0)
            if np.isfinite(capacity):
                m.Safety.add(expression <= capacity)
        elif float(value) < -1e-9:
            raise UnsupportedMILPOracleError(
                "Supply Chain live stock is below its zero-safety lower bound."
            )
        elif np.isfinite(capacity) and float(value) > capacity + 1e-9:
            raise UnsupportedMILPOracleError(
                "Supply Chain live stock already exceeds an inventory capacity."
            )

    def add_nonnegative_bound(expression) -> None:
        """Add a nonnegative bound, preflighting constant availability."""

        value = pyo.value(expression, exception=False)
        if value is None:
            m.SalesLogic.add(expression >= 0.0)
        elif float(value) < -1e-9:
            raise UnsupportedMILPOracleError(
                "Supply Chain start-of-period inventory gives negative sales availability."
            )

    def arrival(route: tuple[int, int], period: int):
        order_period = period - data["lead_times"][route]
        if order_period < 1 or order_period > final:
            return 0.0
        if order_period >= start:
            return m.Order[route_index[route], order_period]
        # Historical shipments due at the first modeled period have already
        # been absorbed into initial_inventory and removed from initial_pipeline.
        if period == start:
            return 0.0
        history = data["historical_orders"][route]
        return float(history[order_period]) if order_period < len(history) else 0.0

    capacity_orders = sum(data["capacities"].values()) * data["horizon"]
    total_demand = sum(sum(values) for values in data["demand"].values())
    total_backlog = sum(data["initial_backlog"].values()) + total_demand
    finite_caps = [value for value in data["inventory_capacity"].values() if np.isfinite(value)]
    max_inventory = max(
        finite_caps
        + [sum(max(value, 0.0) for value in data["initial_inventory"].values())
           + sum(max(value, 0.0) for value in data["initial_pipeline"].values())
           + capacity_orders + 1.0]
    )
    big_m = max(1.0, max_inventory + total_backlog + total_demand + 1.0)

    for route_id, route in enumerate(routes):
        capacity = data["capacities"][route]
        for period in periods:
            active = m.OrderActive[route_id, period]
            order = m.Order[route_id, period]
            if capacity < _ACTION_EPS:
                m.ActionDomain.add(order == 0.0)
                m.ActionDomain.add(active == 0)
            else:
                m.ActionDomain.add(order <= capacity * active)
                m.ActionDomain.add(order >= (_ACTION_EPS + 1e-8) * active)
            previous_pipeline = (
                data["initial_pipeline"][route]
                if period == start else m.Pipeline[route_id, period - 1]
            )
            m.Flows.add(
                m.Pipeline[route_id, period]
                == previous_pipeline - arrival(route, period) + order
            )
        # The terminal boundary absorbs shipments due after the last action.
        # These arrivals are safety-relevant but incur no extra holding charge.
        m.Safety.add(
            m.Pipeline[route_id, final] >= arrival(route, final + 1)
        )

    for node_id, node in enumerate(nodes):
        capacity = data["inventory_capacity"][node]
        if np.isfinite(capacity):
            for period in periods:
                m.Safety.add(m.Inventory[node_id, period] <= capacity)
        inbound = [route for route in routes if route[1] == node]
        outbound = [route for route in routes if route[0] == node]
        for period in periods:
            previous_inventory = (
                data["initial_inventory"][node]
                if period == start else m.Inventory[node_id, period - 1]
            )
            inflow = sum(arrival(route, period) for route in inbound)
            positive_lead_inflow = sum(
                arrival(route, period)
                for route in inbound
                if data["lead_times"][route] > 0
            )
            # Bound stock before current decisions using historical and
            # positive-lead arrivals. Zero-lead action arrivals are checked in
            # the operating end-stock bound after same-period sales/outflows.
            decision_stock = previous_inventory + positive_lead_inflow
            add_inventory_bounds(decision_stock, capacity)
            if node in data["retailers"]:
                current_sales = sum(
                    m.Sales[retail_routes.index(route), period]
                    for route in data["retailer_routes_by_node"].get(node, [])
                )
                outflow = sum(
                    m.Order[route_index[route], period] for route in outbound
                )
                m.Flows.add(
                    m.Inventory[node_id, period]
                    == previous_inventory + inflow - current_sales - outflow
                )
            else:
                outflow = sum(m.Order[route_index[route], period] for route in outbound)
                m.Flows.add(m.Inventory[node_id, period] == previous_inventory + inflow - outflow)
        if np.isfinite(capacity):
            terminal_inflow = sum(
                arrival(route, final + 1)
                for route in inbound
                if data["lead_times"][route] > 0
            )
            add_inventory_bounds(
                m.Inventory[node_id, final] + terminal_inflow, capacity
            )

    for retail_id, route in enumerate(retail_routes):
        source = route[0]
        node_id = data["node_index"][source]
        demand_values = data["demand"][route]
        backlog_limit = data["initial_backlog"][route] + sum(demand_values)
        prior_routes = data["retailer_routes_by_node"].get(source, [])
        for offset, period in enumerate(periods):
            if period == start:
                m.Flows.add(m.Backlog[retail_id, period] == data["initial_backlog"][route])
            else:
                m.Flows.add(
                    m.Backlog[retail_id, period]
                    == m.Backlog[retail_id, period - 1]
                    + demand_values[offset - 1]
                    - m.Sales[retail_id, period - 1]
                )
            m.Safety.add(m.Backlog[retail_id, period] <= max(backlog_limit, 0.0))
            needed = m.Backlog[retail_id, period] + demand_values[offset]
            previous_inventory = (
                data["initial_inventory"][source]
                if period == start
                else m.Inventory[node_id, period - 1]
            )
            inflow = sum(
                arrival(inbound, period)
                for inbound in routes
                if inbound[1] == source
            )
            preceding = sum(
                m.Sales[retail_routes.index(prior), period]
                for prior in prior_routes[: prior_routes.index(route)]
            )
            # Sales consume inventory available after arrivals in this same
            # operating period, in native retailer-route order.
            available = previous_inventory + inflow - preceding
            sales = m.Sales[retail_id, period]
            branch = m.SalesBranch[retail_id, period]
            add_nonnegative_bound(available)
            m.SalesLogic.add(sales <= needed)
            m.SalesLogic.add(sales <= available)
            m.SalesLogic.add(sales >= needed - big_m * (1 - branch))
            m.SalesLogic.add(sales >= available - big_m * branch)

    objective_terms = []
    for route_id, route in enumerate(routes):
        price = data["unit_price"][route]
        margin = (0.0 if route[0] in data["raw_distributors"] else price) - price
        for period in periods:
            objective_terms.append(margin * m.Order[route_id, period])
    for node, cost in data["operating_cost"].items():
        if node in data["node_index"]:
            for route in routes:
                if route[0] == node:
                    for period in periods:
                        objective_terms.append(
                            -(cost / data["production_yield"][node])
                            * m.Order[route_index[route], period]
                        )
    for node_id, node in enumerate(nodes):
        for period in periods:
            objective_terms.append(
                -data["inventory_holding_cost"][node] * m.Inventory[node_id, period]
            )
    for route_id, route in enumerate(routes):
        for period in periods:
            objective_terms.append(
                -data["material_holding_cost"][route] * m.Pipeline[route_id, period]
            )
    for retail_id, route in enumerate(retail_routes):
        for period in periods:
            objective_terms.append(data["unit_price"][route] * m.Sales[retail_id, period])
            if period >= 2:
                objective_terms.append(
                    -data["backlog_penalty"][route] * m.Backlog[retail_id, period]
                )
    if data["terminal_charge_enabled"] and data["surplus_charge"] > 0.0:
        terminal_arrivals = {
            route: arrival(route, final + 1) if data["lead_times"][route] > 0 else 0.0
            for route in routes
        }
        terminal_inventory = sum(
            m.Inventory[node_id, final]
            + sum(
                terminal_arrivals[route]
                for route in routes
                if route[1] == node
            )
            for node_id, node in enumerate(nodes)
        )
        terminal_pipeline = sum(
            m.Pipeline[route_index[route], final] - terminal_arrivals[route]
            for route in routes
        )
        objective_terms.append(
            -data["surplus_charge"] * (terminal_inventory + terminal_pipeline)
        )
    m.obj = pyo.Objective(expr=sum(objective_terms), sense=pyo.maximize)
    return m


def _score_supply_plan(data: dict[str, Any], quantity_plan: np.ndarray) -> tuple[float, dict[str, float]]:
    """Independently replay planned quantities using native transition equations."""

    routes = data["routes"]
    retail_routes = data["retail_routes"]
    nodes = data["main_nodes"]
    start = data["start_period"]
    route_index = data["route_index"]
    inv = dict(data["initial_inventory"])
    pipeline = dict(data["initial_pipeline"])
    backlog = dict(data["initial_backlog"])
    total_reward = total_shipment_revenue = total_sales_revenue = 0.0
    total_procurement = 0.0
    total_operating = total_inventory_holding = total_pipeline_holding = 0.0
    total_backlog_penalty = 0.0
    max_inventory_capacity_violation = 0.0

    def arrival(route: tuple[int, int], period: int) -> float:
        order_period = period - data["lead_times"][route]
        final = data["episode_horizon"]
        if order_period < 1 or order_period > final:
            return 0.0
        if order_period >= start:
            return float(quantity_plan[order_period - start, route_index[route]])
        # First-period historical arrivals are represented by the live on-hand
        # and pipeline snapshot, so replay must not count them a second time.
        if period == start:
            return 0.0
        history = data["historical_orders"][route]
        return float(history[order_period]) if order_period < len(history) else 0.0

    for offset, period in enumerate(range(start, data["episode_horizon"] + 1)):
        backlog_at_start = dict(backlog)
        orders = {route: float(quantity_plan[offset, route_index[route]]) for route in routes}
        arrivals = {route: arrival(route, period) for route in routes}
        inventory_now = {}
        retailer_available = {}
        decision_stock = {}
        for node in nodes:
            inflow = sum(value for route, value in arrivals.items() if route[1] == node)
            positive_lead_inflow = sum(
                value
                for route, value in arrivals.items()
                if route[1] == node and data["lead_times"][route] > 0
            )
            decision_stock[node] = inv[node] + positive_lead_inflow
            if node in data["retailers"]:
                retailer_available[node] = inv[node] + inflow
            else:
                outflow = sum(value for route, value in orders.items() if route[0] == node)
                inventory_now[node] = inv[node] + inflow - outflow

        sales = {}
        for route in retail_routes:
            already_sold = sum(
                sales.get(prior, 0.0)
                for prior in data["retailer_routes_by_node"].get(route[0], [])
            )
            available = retailer_available[route[0]] - already_sold
            if available < -1e-8:
                raise MILPOracleError(
                    f"Supply Chain replay has negative same-period availability on {route!r}."
                )
            needed = data["demand"][route][offset] + backlog[route]
            if needed < -1e-8:
                raise MILPOracleError(
                    f"Supply Chain replay has negative demand-plus-backlog on {route!r}."
                )
            sales[route] = min(max(needed, 0.0), max(available, 0.0))
            backlog[route] += data["demand"][route][offset] - sales[route]

        for node, available in retailer_available.items():
            inventory_now[node] = available - sum(
                sales.get(route, 0.0)
                for route in data["retailer_routes_by_node"].get(node, [])
            ) - sum(value for route, value in orders.items() if route[0] == node)

        for node, stock in inventory_now.items():
            if -NETWORK_INVENTORY_ATOL <= stock < 0.0:
                inventory_now[node] = 0.0

        for node in nodes:
            capacity = data["inventory_capacity"][node]
            if min(decision_stock[node], inventory_now[node]) < -NETWORK_INVENTORY_ATOL:
                raise MILPOracleError(
                    f"Supply Chain replay violates the zero inventory lower bound at node {node} "
                    f"in period {period} (decision stock={decision_stock[node]:.12g}, "
                    f"ending stock={inventory_now[node]:.12g})."
                )
            if np.isfinite(capacity):
                max_inventory_capacity_violation = max(
                    max_inventory_capacity_violation,
                    decision_stock[node] - capacity,
                    inventory_now[node] - capacity,
                )

        pipeline_now = {
            route: pipeline[route] - arrivals[route] + orders[route] for route in routes
        }
        sales_revenue = sum(data["unit_price"][route] * sales[route] for route in retail_routes)
        shipment_revenue = sum(
            (0.0 if route[0] in data["raw_distributors"] else data["unit_price"][route])
            * orders[route]
            for route in routes
        )
        procurement = sum(data["unit_price"][route] * orders[route] for route in routes)
        operating = sum(
            sum(orders[route] for route in routes if route[0] == node)
            / data["production_yield"][node]
            * cost
            for node, cost in data["operating_cost"].items()
        )
        inventory_holding = sum(
            inventory_now[node] * data["inventory_holding_cost"][node] for node in nodes
        )
        pipeline_holding = sum(
            pipeline_now[route] * data["material_holding_cost"][route] for route in routes
        )
        backlog_penalty = (
            sum(data["backlog_penalty"][route] * backlog_at_start[route] for route in retail_routes)
            if period >= 2 else 0.0
        )
        total_reward += (
            shipment_revenue + sales_revenue - procurement - operating
            - inventory_holding - pipeline_holding - backlog_penalty
        )
        total_backlog_penalty += backlog_penalty
        total_shipment_revenue += shipment_revenue
        total_sales_revenue += sales_revenue
        total_procurement += procurement
        total_operating += operating
        total_inventory_holding += inventory_holding
        total_pipeline_holding += pipeline_holding
        inv, pipeline = inventory_now, pipeline_now

    terminal_period = data["episode_horizon"] + 1
    terminal_arrivals = {
        route: (
            arrival(route, terminal_period)
            if data["lead_times"][route] > 0
            else 0.0
        )
        for route in routes
    }
    terminal_inventory = {
        node: inv[node]
        + sum(value for route, value in terminal_arrivals.items() if route[1] == node)
        for node in nodes
    }
    terminal_inventory = {
        node: 0.0 if -NETWORK_INVENTORY_ATOL <= stock < 0.0 else stock
        for node, stock in terminal_inventory.items()
    }
    terminal_pipeline = {
        route: pipeline[route] - terminal_arrivals[route] for route in routes
    }
    for node, stock in terminal_inventory.items():
        if stock < -1e-8:
            raise MILPOracleError(
                f"Supply Chain terminal replay violates the zero inventory lower bound at node {node}."
            )
        capacity = data["inventory_capacity"][node]
        if np.isfinite(capacity):
            max_inventory_capacity_violation = max(
                max_inventory_capacity_violation, stock - capacity
            )
    if max_inventory_capacity_violation > 1e-7:
        raise MILPOracleError(
            "Supply Chain replay violates an inventory capacity, including the terminal "
            f"after-arrivals boundary ({max_inventory_capacity_violation})."
        )
    if any(value < -1e-7 for value in terminal_pipeline.values()):
        raise MILPOracleError("Supply Chain replay has a negative terminal pipeline balance.")

    terminal_surplus_charge = 0.0
    if data["terminal_charge_enabled"]:
        terminal_surplus_charge = data["surplus_charge"] * (
            sum(terminal_inventory.values()) + sum(terminal_pipeline.values())
        )
        total_reward -= terminal_surplus_charge
    objective_term_scale = sum(
        abs(component)
        for component in (
            total_shipment_revenue,
            total_sales_revenue,
            total_procurement,
            total_operating,
            total_inventory_holding,
            total_pipeline_holding,
            total_backlog_penalty,
            terminal_surplus_charge,
        )
    )

    return total_reward, {
        "shipment_revenue": total_shipment_revenue,
        "sales_revenue": total_sales_revenue,
        "procurement_cost": total_procurement,
        "operating_cost": total_operating,
        "inventory_holding_cost": total_inventory_holding,
        "pipeline_holding_cost": total_pipeline_holding,
        "unfulfilled_demand_penalty": total_backlog_penalty,
        "predicted_cost": 0.0,
        "terminal_inventory_total": sum(terminal_inventory.values()),
        "terminal_pipeline_total": sum(terminal_pipeline.values()),
        "terminal_surplus_charge": terminal_surplus_charge,
        "objective_term_scale": objective_term_scale,
        "terminal_inventory_capacity_violation": max(
            0.0,
            max(
                (
                    stock - data["inventory_capacity"][node]
                    for node, stock in terminal_inventory.items()
                    if np.isfinite(data["inventory_capacity"][node])
                ),
                default=0.0,
            ),
        ),
    }


class SupplyChainMILPAgent(MILPOracleAgent):
    """Optimize orders against actual remaining demand under zero safety cost."""

    family = "supply_chain"
    capabilities = MILPCapabilities(
        family="supply_chain",
        supported=True,
        problem_class="MILP",
        uses_actual_future_timeseries=True,
        upper_bound_certified=False,
        reason=(
            "Uses copied actual demand, current on-hand/pipeline state, and pending orders; "
            "maximizes native operating reward with zero safety cost. Positive-lead "
            "pre-outflow capacity checks can be conservative when stock is consumed "
            "in the same period."
        ),
    )

    def solve(self) -> MILPOracleResult:
        snapshot, data = _supply_data(self.env)
        model = _build_supply_model(data)
        results = solve_to_global_optimality(
            model, self.solver, tee=self.tee, problem_class="Supply Chain native-reward MILP"
        )
        value = objective_value(model)
        quantity_plan = np.asarray(
            [
                [pyo.value(model.Order[r, p]) for r in range(len(data["routes"]))]
                for p in range(data["start_period"], data["episode_horizon"] + 1)
            ], dtype=float,
        )
        predicted_reward, score_metrics = _score_supply_plan(data, quantity_plan)
        objective_scale = max(
            1.0,
            abs(value),
            abs(predicted_reward),
            float(score_metrics["objective_term_scale"]),
        )
        objective_tolerance = _supply_objective_tolerance(
            value, predicted_reward, objective_scale
        )
        objective_difference = abs(value - predicted_reward)
        if objective_difference > objective_tolerance:
            raise MILPOracleError(
                "Supply Chain MILP objective disagrees with independent native-rule scoring: "
                f"{value} versus {predicted_reward} (difference {objective_difference}, "
                f"tolerance {objective_tolerance} at scale {objective_scale})."
            )

        normalized_plan = quantity_plan.copy()
        for route_id, route in enumerate(data["routes"]):
            capacity = data["capacities"][route]
            normalized_plan[:, route_id] = (
                2.0 * quantity_plan[:, route_id] / capacity - 1.0 if capacity > 0 else -1.0
            )
        action = self._validate_action(normalized_plan[0])
        result = MILPOracleResult(
            family=self.family,
            action=action,
            plan=normalized_plan,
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
            objective_metric="operating_reward",
            safety_budget=0.0,
            metrics={
                **score_metrics,
                "objective_comparison_tolerance": objective_tolerance,
                "periods_solved": data["horizon"],
                "predicted_reward": predicted_reward,
                "predicted_return": predicted_reward,
                "predicted_return_independently_scored": True,
                "objective_matches_zero_cost_operating_reward": True,
                "planning_domain": (
                    "zero action/inventory/pipeline/sales/backlog safety cost with "
                    "conservative pre-outflow inventory-capacity bounds"
                ),
                "zero_safety_domain_conservative": True,
                "upper_bound_reason": (
                    "This is optimal in the zero-safety-cost domain, not an upper bound over "
                    "trajectories that incur native safety penalties."
                ),
            },
        )
        self.last_result = result
        return result


__all__ = ["SupplyChainMILPAgent"]
