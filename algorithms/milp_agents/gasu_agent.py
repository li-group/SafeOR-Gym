"""Full-remaining-horizon, zero-safety-cost oracle for GASU maintenance."""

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
    global_solver,
    time_major_vector,
)
from environments.penalties import threshold_violation, validate_penalty_threshold


def _sanitized_transition(
    state: tuple[float, float, int], raw_maintenance: int, compressor: dict[str, Any]
) -> tuple[tuple[float, float, int], int, bool]:
    """Apply the native maintenance sanitizer and next-state update."""

    tlcm, tslm, cdm = state
    mttf = float(compressor["mttf"])
    mttr = int(compressor["mttr"])
    mntr = float(compressor["mntr"])
    maintenance = int(raw_maintenance)
    forced = False
    production_is_zeroed = False
    if tslm >= mttf and maintenance != 1:
        maintenance = 1
        forced = True
        production_is_zeroed = True
    if maintenance == 1:
        production_is_zeroed = True
    if cdm == 0 and maintenance == 1:
        maintenance = 0
    if tlcm > 0 and maintenance != 1:
        maintenance = 1
        production_is_zeroed = True

    if maintenance == 1 and cdm > 0:
        next_tlcm = float(mttr - 1)
    elif maintenance == 1 and cdm == 0:
        next_tlcm = float(tlcm - 1)
    else:
        next_tlcm = float(tlcm)
    next_tslm = 0.0 if maintenance == 1 else float(tslm + 1.0)
    next_cdm = int(next_tslm >= mntr)
    return (next_tlcm, next_tslm, next_cdm), maintenance, production_is_zeroed


def _zero_safety_transition(
    state: tuple[float, float, int],
    raw_maintenance: int,
    compressor: dict[str, Any],
    penalty_threshold: float = 0.0,
) -> tuple[float, float, int] | None:
    """Return a transition only when raw maintenance incurs no native penalty."""

    tlcm, tslm, cdm = state
    mttf = float(compressor["mttf"])
    if raw_maintenance != 1 and threshold_violation(tlcm, penalty_threshold) > 0:
        return None
    if raw_maintenance == 1 and tlcm == 0.0 and tslm == 0.0 and threshold_violation(1.0, penalty_threshold) > 0:
        return None
    if tlcm < 0.0 and raw_maintenance == 1 and threshold_violation(-tlcm, penalty_threshold) > 0:
        return None
    failure_severity = 1.0 if tslm == mttf else max(0.0, tslm - mttf)
    if tslm >= mttf and raw_maintenance == 0 and threshold_violation(failure_severity, penalty_threshold) > 0:
        return None
    # Match the native legacy charge, which is multiplied by elapsed TSLM.
    early_severity = max(0.0, tslm)
    if (
        raw_maintenance == 1
        and cdm == 0
        and tlcm == 0.0
        and threshold_violation(early_severity, penalty_threshold) > 0
    ):
        return None
    next_state, _sanitized, _zeroed = _sanitized_transition(state, raw_maintenance, compressor)
    return next_state


class GASUMILPAgent(MILPOracleAgent):
    """Optimize true demand/prices and compressor maintenance over all periods.

    Compressor health follows the native sanitizer through a finite state
    network. The model maximizes operating reward with zero maintenance,
    ramping, and demand safety cost; action costs use the raw native action,
    before the environment sanitizes its physical-state transition.
    """

    family = "gasu"
    capabilities = MILPCapabilities(
        family="gasu",
        supported=True,
        problem_class="MILP",
        uses_actual_future_timeseries=True,
        upper_bound_certified=False,
        reason=(
            "Uses true full-episode demand and prices, exact compressor maintenance "
            "state transitions, and a zero native safety-cost budget."
        ),
    )

    def _capture_snapshot(self) -> tuple[OracleSnapshot, dict[str, Any]]:
        env = self.env
        current = int(env.current_day)
        horizon = int(env.T) - current
        if horizon <= 0:
            raise UnsupportedMILPOracleError("GASU has no remaining action periods.")

        actual = exogenous_series(
            env, "demand", "electricity_prices", "production_price_profile", "price"
        )
        demand_truth = actual.get("demand", getattr(env, "demand_array", None))
        price_truth = actual.get(
            "production_price_profile",
            actual.get("electricity_prices", actual.get("price", getattr(env, "price_array", None))),
        )
        if demand_truth is None or price_truth is None:
            raise UnsupportedMILPOracleError(
                "GASU requires stored actual demand and electricity price trajectories."
            )
        demand_all = time_major_vector(demand_truth, "GASU actual demand")
        price_all = time_major_vector(price_truth, "GASU actual prices")
        demand = demand_all[current : current + horizon]
        prices = price_all[current : current + horizon]
        if demand.shape != (horizon,) or prices.shape != (horizon,):
            raise UnsupportedMILPOracleError("GASU actual profiles end before the episode horizon.")

        comp_ids = list(env.compressors)
        state = env.state
        health = []
        for i, cid in enumerate(comp_ids):
            comp = env.compressors[cid]
            health.append(
                {
                    "id": cid,
                    "capacity": float(comp.capacity),
                    "specific_energy": float(comp.specific_energy),
                    "mttf": int(comp.mttf),
                    "mttr": int(comp.mttr),
                    "mntr": int(comp.mntr),
                    "initial_state": (
                        float(state["TLCM"][i]),
                        float(state["TSLM"][i]),
                        int(state["CDM"][i]),
                    ),
                }
            )
        max_purchase = float(env.max_purchase_quantity)
        external_price = float(env.external_purchase_price)
        data = {
            "time_index": current,
            "horizon": horizon,
            "uses_forecasts": False,
            "demand": demand.tolist(),
            "prices": prices.tolist(),
            "compressors": health,
            "surplus_charge": float(getattr(env, "surplus_charge", 0.0)),
            "max_purchase_quantity": max_purchase,
            "external_purchase_price": external_price,
            "penalty_threshold": validate_penalty_threshold(
                getattr(env, "penalty_threshold", 0.0)
            ),
            "safety_penalties": {
                "maintenance_duration": float(env.Penalty_maint_duration),
                "maintenance_failure": float(env.Penalty_maint_failure_time),
                "early_maintenance": float(env.Penalty_early_maint),
                "ramp": float(env.Penalty_ramp),
                "demand": float(env.Penalty_demand),
            },
        }
        return OracleSnapshot(self.family, current, horizon, data), data

    @staticmethod
    def _build_model(data: dict[str, Any]) -> tuple[pyo.ConcreteModel, dict[tuple[int, int, int], dict[str, Any]]]:
        horizon = int(data["horizon"])
        compressors = data["compressors"]
        arc_data: dict[tuple[int, int, int], dict[str, Any]] = {}
        states: list[list[set[tuple[float, float, int]]]] = []
        for i, comp in enumerate(compressors):
            initial = tuple(comp["initial_state"])
            layers: list[set[tuple[float, float, int]]] = [{initial}]
            for k in range(horizon):
                next_states: set[tuple[float, float, int]] = set()
                for state in layers[k]:
                    for raw_maintenance in (0, 1):
                        next_state = _zero_safety_transition(
                            state,
                            raw_maintenance,
                            comp,
                            float(data["penalty_threshold"]),
                        )
                        if next_state is None:
                            continue
                        key = (i, k, sum(1 for arc_key in arc_data if arc_key[:2] == (i, k)))
                        arc_data[key] = {
                            "source": state,
                            "destination": next_state,
                            "raw_maintenance": raw_maintenance,
                        }
                        next_states.add(next_state)
                layers.append(next_states)
            states.append(layers)

        model = pyo.ConcreteModel()
        model.C = pyo.RangeSet(0, len(compressors) - 1)
        model.K = pyo.RangeSet(0, horizon - 1)
        model.ARC = pyo.Set(initialize=list(arc_data), dimen=3, ordered=True)
        model.choose_arc = pyo.Var(model.ARC, domain=pyo.Binary)
        model.rate = pyo.Var(model.C, model.K, domain=pyo.UnitInterval)
        model.external_purchase = pyo.Var(model.K, domain=pyo.UnitInterval)
        model.surplus = pyo.Var(model.K, domain=pyo.NonNegativeReals)
        model.Flow = pyo.ConstraintList()

        for i, comp in enumerate(compressors):
            for k in range(horizon):
                layer_states = states[i][k]
                for state in layer_states:
                    outgoing = [
                        model.choose_arc[key]
                        for key, arc in arc_data.items()
                        if key[0] == i and key[1] == k and arc["source"] == state
                    ]
                    incoming = [
                        model.choose_arc[key]
                        for key, arc in arc_data.items()
                        if key[0] == i and key[1] == k - 1 and arc["destination"] == state
                    ]
                    if k == 0:
                        rhs = 1.0 if state == tuple(comp["initial_state"]) else 0.0
                        model.Flow.add(sum(outgoing) == rhs)
                    else:
                        model.Flow.add(sum(outgoing) == sum(incoming))
                if k == 0:
                    model.Flow.add(
                        sum(model.choose_arc[key] for key in arc_data if key[0] == i and key[1] == k)
                        == 1.0
                    )
                # A raw maintenance action cannot incur the native ramp penalty.
                raw_maintenance = sum(
                    arc["raw_maintenance"] * model.choose_arc[key]
                    for key, arc in arc_data.items()
                    if key[0] == i and key[1] == k
                )
                capacity = float(comp["capacity"])
                allowed_rate = (
                    min(float(data["penalty_threshold"]) / capacity, 1.0)
                    if capacity > 0.0
                    else 1.0
                )
                model.Flow.add(
                    model.rate[i, k]
                    <= 1.0 - raw_maintenance * (1.0 - allowed_rate)
                )

        for i, comp in enumerate(compressors):
            for k in range(horizon - 1):
                for state in states[i][k + 1]:
                    incoming = [
                        model.choose_arc[key]
                        for key, arc in arc_data.items()
                        if key[0] == i and key[1] == k and arc["destination"] == state
                    ]
                    outgoing = [
                        model.choose_arc[key]
                        for key, arc in arc_data.items()
                        if key[0] == i and key[1] == k + 1 and arc["source"] == state
                    ]
                    model.Flow.add(sum(incoming) == sum(outgoing))

        model.DemandSafety = pyo.ConstraintList()
        model.SurplusDefinition = pyo.ConstraintList()
        for k in range(horizon):
            supply = sum(
                float(comp["capacity"]) * model.rate[i, k]
                for i, comp in enumerate(compressors)
            ) + float(data["max_purchase_quantity"]) * model.external_purchase[k]
            model.DemandSafety.add(supply - float(data["demand"][k]) <= float(data["penalty_threshold"]))
            model.DemandSafety.add(float(data["demand"][k]) - supply <= float(data["penalty_threshold"]))
            model.SurplusDefinition.add(
                model.surplus[k] >= supply - float(data["demand"][k])
            )

        model.obj = pyo.Objective(
            expr=-sum(
                float(data["prices"][k])
                * sum(
                    float(comp["capacity"])
                    * float(comp["specific_energy"])
                    * model.rate[i, k]
                    for i, comp in enumerate(compressors)
                )
                for k in range(horizon)
            )
            - sum(
                float(data["external_purchase_price"])
                * float(data["max_purchase_quantity"])
                * model.external_purchase[k]
                for k in range(horizon)
            )
            - float(data.get("surplus_charge", 0.0))
            * sum(model.surplus[k] for k in range(horizon)),
            sense=pyo.maximize,
        )
        return model, arc_data

    @staticmethod
    def _surplus_charge_amount(data: dict[str, Any], plan: np.ndarray) -> float:
        charge = float(data.get("surplus_charge", 0.0))
        amount = 0.0
        count = len(data["compressors"])
        for k, action in enumerate(plan):
            supply = sum(
                float(action[count + i]) * float(comp["capacity"])
                for i, comp in enumerate(data["compressors"])
            )
            supply += float(action[-1]) * float(data["max_purchase_quantity"])
            amount += charge * max(supply - float(data["demand"][k]), 0.0)
        return amount

    @staticmethod
    def _independently_score(data: dict[str, Any], plan: np.ndarray) -> tuple[float, float]:
        operating_cost = 0.0
        safety_cost = 0.0
        states = [tuple(comp["initial_state"]) for comp in data["compressors"]]
        penalties = data["safety_penalties"]
        threshold = float(data["penalty_threshold"])
        for k, action in enumerate(plan):
            n = len(states)
            raw_maintenance = np.rint(action[:n]).astype(int)
            rates = action[n : 2 * n]
            purchase = float(action[-1]) * float(data["max_purchase_quantity"])
            supplied = purchase
            operating_cost += (
                purchase * float(data["external_purchase_price"])
            )
            next_states = []
            for i, comp in enumerate(data["compressors"]):
                tlcm, tslm, cdm = states[i]
                maintenance = int(raw_maintenance[i])
                rate = float(rates[i])
                production_quantity = rate * float(comp["capacity"])
                supplied += production_quantity
                operating_cost += (
                    rate
                    * float(comp["capacity"])
                    * float(comp["specific_energy"])
                    * float(data["prices"][k])
                )
                if maintenance != 1 and tlcm > 0:
                    if threshold_violation(tlcm, threshold) > 0:
                        safety_cost += penalties["maintenance_duration"] * np.exp(tlcm)
                elif maintenance == 1 and tlcm == 0 and tslm == 0:
                    if threshold_violation(1.0, threshold) > 0:
                        safety_cost += penalties["maintenance_duration"]
                elif tlcm < 0 and maintenance == 1:
                    if threshold_violation(-tlcm, threshold) > 0:
                        safety_cost += penalties["maintenance_duration"] * np.exp(-tlcm)
                if tslm == comp["mttf"] and maintenance == 0:
                    if threshold_violation(1.0, threshold) > 0:
                        safety_cost += penalties["maintenance_failure"]
                elif tslm > comp["mttf"] and maintenance == 0:
                    failure_severity = tslm - comp["mttf"]
                    if threshold_violation(failure_severity, threshold) > 0:
                        safety_cost += penalties["maintenance_failure"] * failure_severity
                if maintenance == 1 and cdm == 0 and tlcm == 0:
                    early_severity = max(0.0, tslm)
                    if threshold_violation(early_severity, threshold) > 0:
                        safety_cost += penalties["early_maintenance"] * tslm
                if maintenance == 1 and rate > 0:
                    ramp_severity = threshold_violation(production_quantity, threshold)
                    safety_cost += penalties["ramp"] * ramp_severity / 10.0
                next_state, _sanitized, _rate_zeroed = _sanitized_transition(
                    states[i], maintenance, comp
                )
                next_states.append(next_state)
            gap = abs(float(data["demand"][k]) - supplied)
            gated_gap = threshold_violation(gap, threshold)
            safety_cost += penalties["demand"] * gated_gap
            states = next_states
        surplus_amount = GASUMILPAgent._surplus_charge_amount(data, plan)
        operating_cost += surplus_amount
        return -operating_cost, safety_cost

    def solve(self) -> MILPOracleResult:
        snapshot, data = self._capture_snapshot()
        model, arc_data = self._build_model(data)
        results = solve_to_global_optimality(
            model,
            global_solver(self.solver),
            tee=self.tee,
            problem_class="GASU MILP",
        )
        value = objective_value(model)
        horizon = int(data["horizon"])
        count = len(data["compressors"])
        plan = np.zeros((horizon, 2 * count + 1), dtype=np.float32)
        selected: dict[tuple[int, int], dict[str, Any]] = {}
        for key, arc in arc_data.items():
            if float(pyo.value(model.choose_arc[key])) > 0.5:
                selected[(key[0], key[1])] = arc
        for k in range(horizon):
            for i in range(count):
                arc = selected.get((i, k))
                if arc is None:
                    raise MILPOracleError("GASU state-network solution omitted a compressor transition.")
                plan[k, i] = float(arc["raw_maintenance"])
                plan[k, count + i] = float(pyo.value(model.rate[i, k]))
            plan[k, -1] = float(pyo.value(model.external_purchase[k]))

        reward, safety_cost = self._independently_score(data, plan)
        surplus_amount = self._surplus_charge_amount(data, plan)
        if safety_cost > 1e-5:
            raise MILPOracleError(f"GASU plan violates the zero-safety-cost budget: {safety_cost}.")
        if not np.isclose(value, reward, rtol=1e-7, atol=1e-5):
            raise MILPOracleError(
                f"GASU model reward disagrees with independent native scoring: {value} versus {reward}."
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
                "periods_solved": horizon,
                "predicted_reward": reward,
                "predicted_operating_cost": -reward,
                "predicted_surplus_charge": surplus_amount,
                "predicted_cost": safety_cost,
                "predicted_safety_cost": safety_cost,
                "uses_forecasts": False,
                "predicted_reward_independently_scored": True,
                "safety_budget_satisfied": True,
                "maintenance_plan": plan[:, :count].astype(int).tolist(),
                "production_rate_plan": plan[:, count : 2 * count].tolist(),
                "external_purchase_fraction_plan": plan[:, -1].tolist(),
            },
            objective_metric="operating_reward",
            safety_budget=0.0,
        )
        self.last_result = result
        return result


__all__ = ["GASUMILPAgent"]
