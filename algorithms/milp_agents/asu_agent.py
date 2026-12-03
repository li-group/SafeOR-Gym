"""Full-remaining-horizon, zero-safety-cost oracle for the liquid ASU."""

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
from .process_common import (
    exogenous_series,
    finite_array,
    global_solver,
    time_major_vector,
)


class ASUMILPAgent(MILPOracleAgent):
    """Optimize native ASU production against the episode's actual profiles.

    The action is either the all-zero idle vector or a normalized convex
    combination of the native liquid-production extreme points. The model
    enforces exact shipments at the native shipping times and tank capacities,
    which is the oracle's zero-safety-cost convention.
    """

    family = "asu"
    capabilities = MILPCapabilities(
        family="asu",
        supported=True,
        problem_class="MILP",
        uses_actual_future_timeseries=True,
        upper_bound_certified=False,
        reason=(
            "Maximizes native operating reward over the remaining true price and "
            "demand trajectory, subject to zero native safety cost."
        ),
    )

    def _capture_snapshot(self) -> tuple[OracleSnapshot, dict[str, Any]]:
        env = self.env
        products = list(env.products)
        vertices = finite_array(env.extreme_points_liqp, "ASU production vertices", ndim=2)
        if vertices.shape != (int(env.row_liqprod), 3) or len(products) != 3:
            raise UnsupportedMILPOracleError(
                "The native ASU action decoder produces exactly three product quantities."
            )

        benchmark = bool(getattr(env, "_benchmark_mode", False))
        hour = int(getattr(env, "current_hour", 0))
        day = int(getattr(env, "current_day", 0))
        time_index = hour if benchmark else day * 24 + hour
        horizon = int(env.T) - hour if benchmark else int(env.T) - time_index
        if horizon <= 0:
            raise UnsupportedMILPOracleError("ASU has no remaining action periods.")

        actual = exogenous_series(
            env, "demand", "production_price_profile", "electricity_price", "price"
        )
        legacy_prices = None
        if "demand" in actual:
            demand_array = finite_array(actual["demand"], "ASU actual demand")
            if demand_array.ndim != 2:
                raise UnsupportedMILPOracleError("ASU truth demand must be a time-by-product matrix.")
            if demand_array.shape[1] != len(products):
                raise UnsupportedMILPOracleError("ASU truth demand does not match product order.")
            demand = demand_array[time_index : time_index + horizon].copy()
        elif benchmark:
            profile = getattr(env, "benchmark_config", {})
            demand_truth = profile.get("demand_profile", None)
            if demand_truth is None:
                raise UnsupportedMILPOracleError(
                    "ASU requires stored actual benchmark demand; forecast windows are not oracle truth."
                )
            demand = np.asarray(
                [[demand_truth[p][t] for p in products] for t in range(time_index, time_index + horizon)],
                dtype=np.float64,
            )
        else:
            demand = np.zeros((horizon, len(products)), dtype=np.float64)
            legacy_prices = []
            for k in range(horizon):
                absolute_hour = time_index + k
                current_day = absolute_hour // 24
                current_hour = absolute_hour % 24
                day_key = current_day + 1
                if current_day + 1 not in env.dict_demand:
                    raise UnsupportedMILPOracleError("ASU actual demand table ends before its episode.")
                if current_hour == 23:
                    demand[k] = [
                        float(env.dict_demand[day_key].get(product, 0.0))
                        for product in products
                    ]
                day_prices = env.dict_prices.get(day_key)
                if day_prices is None or current_hour + 1 not in day_prices:
                    raise UnsupportedMILPOracleError("ASU actual price table ends before its episode.")
                legacy_prices.append(float(day_prices[current_hour + 1]))

        if "production_price_profile" in actual:
            all_prices = time_major_vector(
                actual["production_price_profile"], "ASU actual prices"
            )
            prices = all_prices[time_index : time_index + horizon]
        elif "electricity_price" in actual:
            all_prices = time_major_vector(actual["electricity_price"], "ASU actual prices")
            prices = all_prices[time_index : time_index + horizon]
        elif "price" in actual:
            all_prices = time_major_vector(actual["price"], "ASU actual prices")
            prices = all_prices[time_index : time_index + horizon]
        elif benchmark:
            profile = getattr(env, "benchmark_config", {})
            price_truth = profile.get("price_profile", getattr(env, "_benchmark_prices", None))
            if price_truth is None:
                raise UnsupportedMILPOracleError(
                    "ASU requires stored actual benchmark prices; forecast windows are not oracle truth."
                )
            prices = time_major_vector(price_truth, "ASU actual prices")[
                time_index : time_index + horizon
            ]
        elif legacy_prices is not None:
            prices = np.asarray(legacy_prices, dtype=np.float64)
        elif not benchmark:
            # Demand may come from the shared truth holder while legacy ASU
            # prices remain in the native day/hour tables. Read only the
            # remaining absolute periods; never re-slice this array by t.
            prices = np.empty(horizon, dtype=np.float64)
            for k in range(horizon):
                absolute_hour = time_index + k
                day_key = absolute_hour // 24 + 1
                hour_key = absolute_hour % 24 + 1
                day_prices = env.dict_prices.get(day_key)
                if day_prices is None or hour_key not in day_prices:
                    raise UnsupportedMILPOracleError(
                        "ASU actual price table ends before its episode."
                    )
                prices[k] = float(day_prices[hour_key])
        else:
            raise UnsupportedMILPOracleError("ASU has no stored actual price trajectory.")
        if demand.shape != (horizon, len(products)) or prices.shape != (horizon,):
            raise UnsupportedMILPOracleError("ASU actual profiles are shorter than the remaining episode.")
        if np.any(demand < 0.0):
            raise UnsupportedMILPOracleError("ASU zero-cost shipments require nonnegative demand.")

        if benchmark:
            shipping = np.ones(horizon, dtype=bool)
        else:
            shipping = np.asarray(
                [((time_index + k) % 24) == 23 for k in range(horizon)], dtype=bool
            )
            demand[~shipping] = 0.0

        inventory = finite_array(env.IV, "ASU live inventory", ndim=1)
        capacity = finite_array([env.IV_u[p] for p in products], "ASU tank capacities", ndim=1)
        if inventory.shape != capacity.shape or np.any(inventory < -1e-8):
            raise UnsupportedMILPOracleError("ASU live inventory does not match its product tanks.")
        if np.any(inventory > capacity + 1e-8):
            raise UnsupportedMILPOracleError("ASU initial inventory already violates a tank capacity.")

        data = {
            "time_index": time_index,
            "horizon": horizon,
            "uses_forecasts": False,
            "surplus_charge": (
                float(getattr(env, "surplus_charge", 0.0))
                if bool(getattr(env, "_terminal_surplus_charge_enabled", True))
                else 0.0
            ),
            "products": products,
            "prices": prices.tolist(),
            "demand": demand.tolist(),
            "shipping_periods": shipping.tolist(),
            "initial_inventory": inventory.tolist(),
            "inventory_capacity": capacity.tolist(),
            "production_vertices": vertices.tolist(),
            "fixed_cost": float(env.fixed_cost),
            "dynamic_cost": float(env.unit_prod_cost),
        }
        return OracleSnapshot(self.family, time_index, horizon, data), data

    @staticmethod
    def _build_model(data: dict[str, Any]) -> pyo.ConcreteModel:
        horizon = int(data["horizon"])
        product_count = len(data["products"])
        vertex_count = len(data["production_vertices"])
        vertices = np.asarray(data["production_vertices"], dtype=float)
        model = pyo.ConcreteModel()
        model.K = pyo.RangeSet(0, horizon - 1)
        model.P = pyo.RangeSet(0, product_count - 1)
        model.V = pyo.RangeSet(0, vertex_count - 1)
        model.on = pyo.Var(model.K, domain=pyo.Binary)
        model.mix = pyo.Var(model.V, model.K, domain=pyo.NonNegativeReals, bounds=(0.0, 1.0))
        model.inventory = pyo.Var(
            model.P,
            pyo.RangeSet(0, horizon),
            domain=pyo.NonNegativeReals,
        )
        model.ship = pyo.Var(model.P, model.K, domain=pyo.NonNegativeReals)

        model.InitialInventory = pyo.ConstraintList()
        model.ProductionMix = pyo.ConstraintList()
        model.Shipment = pyo.ConstraintList()
        model.InventoryBalance = pyo.ConstraintList()
        model.InventoryCapacity = pyo.ConstraintList()
        for p in range(product_count):
            model.InitialInventory.add(
                model.inventory[p, 0] == float(data["initial_inventory"][p])
            )
        for k in range(horizon):
            model.ProductionMix.add(sum(model.mix[v, k] for v in range(vertex_count)) == model.on[k])
            for p in range(product_count):
                production = sum(float(vertices[v, p]) * model.mix[v, k] for v in range(vertex_count))
                demand = float(data["demand"][k][p])
                model.Shipment.add(model.ship[p, k] == demand)
                model.Shipment.add(model.ship[p, k] <= model.inventory[p, k] + production)
                model.InventoryBalance.add(
                    model.inventory[p, k + 1]
                    == model.inventory[p, k] + production - model.ship[p, k]
                )
                model.InventoryCapacity.add(
                    model.inventory[p, k + 1] <= float(data["inventory_capacity"][p])
                )
        model.obj = pyo.Objective(
            expr=-sum(
                float(data["prices"][k])
                * (
                    float(data["fixed_cost"]) * model.on[k]
                    + float(data["dynamic_cost"])
                    * sum(
                        float(vertices[v, p]) * model.mix[v, k]
                        for v in range(vertex_count)
                        for p in range(product_count)
                    )
                )
                for k in range(horizon)
            )
            - float(data.get("surplus_charge", 0.0))
            * sum(model.inventory[p, horizon] for p in range(product_count)),
            sense=pyo.maximize,
        )
        return model

    def solve(self) -> MILPOracleResult:
        snapshot, data = self._capture_snapshot()
        model = self._build_model(data)
        opt = global_solver(self.solver)
        results = solve_to_global_optimality(
            model, opt, tee=self.tee, problem_class="ASU MILP"
        )
        value = objective_value(model)
        plan = np.asarray(
            [
                [float(pyo.value(model.mix[v, k])) for v in model.V]
                for k in model.K
            ],
            dtype=np.float32,
        )
        operating_cost = 0.0
        inventory = np.asarray(data["initial_inventory"], dtype=float).copy()
        vertices = np.asarray(data["production_vertices"], dtype=float)
        for k, weights in enumerate(plan):
            active = float(weights.sum()) > 0.5
            normalized = weights / weights.sum() if active else np.zeros_like(weights)
            production = normalized @ vertices
            operating_cost += float(data["prices"][k]) * (
                float(data["fixed_cost"]) * float(active)
                + float(data["dynamic_cost"]) * float(production.sum())
            )
            inventory += production - np.asarray(data["demand"][k], dtype=float)
            if np.any(inventory < -1e-5) or np.any(
                inventory > np.asarray(data["inventory_capacity"]) + 1e-5
            ):
                raise MILPOracleError("ASU solution failed independent inventory/safety scoring.")
        surplus_amount = (
            float(data.get("surplus_charge", 0.0)) * float(inventory.sum())
        )
        operating_cost += surplus_amount
        reward = -operating_cost
        if not np.isclose(value, reward, rtol=1e-7, atol=1e-5):
            raise MILPOracleError(
                f"ASU model reward disagrees with independent native scoring: {value} versus {reward}."
            )
        action = self._validate_action(plan[0])
        result = MILPOracleResult(
            family=self.family,
            action=action,
            plan=plan,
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
            metrics={
                "periods_solved": snapshot.horizon,
                "predicted_reward": reward,
                "predicted_operating_cost": operating_cost,
                "predicted_surplus_charge": surplus_amount,
                "predicted_cost": 0.0,
                "predicted_safety_cost": 0.0,
                "uses_forecasts": False,
                "predicted_reward_independently_scored": True,
                "safety_budget_satisfied": True,
            },
            objective_metric="operating_reward",
            safety_budget=0.0,
        )
        self.last_result = result
        return result


__all__ = ["ASUMILPAgent"]
