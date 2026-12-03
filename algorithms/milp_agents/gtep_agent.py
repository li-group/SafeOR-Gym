"""Full-information GTEP oracle built from the executed world transitions."""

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


class GTEPMILPAgent(MILPOracleAgent):
    """Optimize remaining GTEP build and flow actions using true demand.

    Generator builds are integer and cumulative; a transmission line is
    installed on the first period whose sanitized flow is nonzero. Regional
    shortage penalties reproduce the simulator's quadratic-plus-fixed cost.
    Forecast arrays are deliberately excluded from the snapshot.
    """

    family = "gtep"
    capabilities = MILPCapabilities(
        family="gtep",
        supported=True,
        problem_class="MIQP",
        uses_actual_future_timeseries=True,
        upper_bound_certified=False,
        reason=(
            "Optimizes the executed GTEP transitions and shortage penalties. "
            "The objective maximizes reward minus simulator safety cost; it is "
            "not a zero-safety-cost constrained policy."
        ),
    )

    def _capture_snapshot(self) -> dict[str, Any]:
        env = self.env
        t = int(getattr(env, "t", 0))
        horizon = int(env.T) - t
        if t < 0 or horizon <= 0:
            raise UnsupportedMILPOracleError("GTEP oracle requires an active episode period.")

        regions = list(env.regions)
        generators = list(env.generators)
        lines = list(env.transmission_lines)
        current = env.state
        initial_gen = {
            (g, r): int(current["num_gen"][(g, r)])
            for g in generators
            for r in regions
        }
        maximum_gen = {
            (g, r): int(env.maxgen[g][r])
            for g in generators
            for r in regions
        }
        if any(initial_gen[key] < 0 or initial_gen[key] > maximum_gen[key] for key in initial_gen):
            raise UnsupportedMILPOracleError("GTEP initial generator counts must satisfy configured bounds.")
        initial_lines = {line: int(current["num_tl"][line]) for line in lines}

        # Demand is the simulator's source of truth. At each reset the
        # simulator's first forecast entry equals this profile; later forecast
        # corruption has no effect on the oracle input.
        truth = getattr(env, "actual_truth", None)
        if truth is None and hasattr(getattr(env, "exogenous", None), "oracle_snapshot"):
            truth = env.exogenous.oracle_snapshot().get("demand")
        if truth is None:
            truth = np.column_stack(
                [
                    [float(env.demand[r].get(str(period + 1), 0.0)) for period in range(int(env.T))]
                    for r in regions
                ]
            )
        truth = np.asarray(truth, dtype=float)
        if truth.shape != (int(env.T), len(regions)):
            raise UnsupportedMILPOracleError("GTEP stored demand truth must have shape (T, regions).")
        demand = {
            region: truth[t:, index].astype(float).tolist()
            for index, region in enumerate(regions)
        }
        if any(not np.all(np.isfinite(values)) or np.any(np.asarray(values) < 0) for values in demand.values()):
            raise UnsupportedMILPOracleError("GTEP truth demand must be finite and nonnegative.")

        line_ends = {}
        line_capacity = {}
        for line in lines:
            parts = tuple(str(line).split("_"))
            # This matches the simulator's powflow_tup construction exactly.
            if len(parts) != 2:
                raise UnsupportedMILPOracleError(
                    f"GTEP line {line!r} does not map to a two-region flow key."
                )
            line_ends[line] = parts
            line_capacity[line] = float(env.tlcap[line])
            if line_capacity[line] < 0 or not np.isfinite(line_capacity[line]):
                raise UnsupportedMILPOracleError("GTEP line capacities must be finite and nonnegative.")

        penalty_quadratic = float(env.D)
        penalty_fixed = float(env.P)
        if penalty_quadratic < 0 or penalty_fixed < 0:
            raise UnsupportedMILPOracleError("Negative GTEP shortage penalties are not supported.")
        return {
            "time_index": t,
            "horizon": horizon,
            "regions": regions,
            "generators": generators,
            "lines": lines,
            "demand": demand,
            "initial_gen": initial_gen,
            "maximum_gen": maximum_gen,
            "initial_lines": initial_lines,
            "generator_capacity": {g: float(env.gencap[g]) for g in generators},
            "generator_install_cost": {g: float(env.installcost["generators"][g]) for g in generators},
            "line_ends": line_ends,
            "line_capacity": line_capacity,
            "line_install_cost": {
                line: float(env.installcost["transmission"][line]) for line in lines
            },
            "shortage_quadratic_penalty": penalty_quadratic,
            "shortage_fixed_penalty": penalty_fixed,
            "surplus_charge": float(getattr(env, "surplus_charge", 0.0)),
            "flow_zero_tolerance": float(getattr(env, "eps", 1e-3)),
            "uses_forecasts": False,
        }

    @staticmethod
    def _build_model(data: dict[str, Any]) -> pyo.ConcreteModel:
        horizon = int(data["horizon"])
        regions = data["regions"]
        generators = data["generators"]
        lines = data["lines"]
        model = pyo.ConcreteModel()
        model.K = pyo.RangeSet(0, horizon - 1)
        model.R = pyo.RangeSet(0, len(regions) - 1)
        model.G = pyo.RangeSet(0, len(generators) - 1)
        model.L = pyo.RangeSet(0, len(lines) - 1)

        r_index = {region: i for i, region in enumerate(regions)}
        g_index = {generator: i for i, generator in enumerate(generators)}
        l_index = {line: i for i, line in enumerate(lines)}
        model.addgen = pyo.Var(
            model.K,
            model.G,
            model.R,
            domain=pyo.NonNegativeIntegers,
        )
        model.num_gen = pyo.Var(model.K, model.G, model.R, domain=pyo.NonNegativeIntegers)
        model.flow_pos = pyo.Var(model.K, model.L, domain=pyo.NonNegativeReals)
        model.flow_neg = pyo.Var(model.K, model.L, domain=pyo.NonNegativeReals)
        model.flow_pos_on = pyo.Var(model.K, model.L, domain=pyo.Binary)
        model.flow_neg_on = pyo.Var(model.K, model.L, domain=pyo.Binary)
        model.flow_on = pyo.Var(model.K, model.L, domain=pyo.Binary)
        model.line_built = pyo.Var(model.K, model.L, domain=pyo.Binary)
        model.shortage = pyo.Var(model.K, model.R, domain=pyo.NonNegativeReals)
        model.shortage_on = pyo.Var(model.K, model.R, domain=pyo.Binary)
        model.surplus = pyo.Var(model.K, model.R, domain=pyo.NonNegativeReals)

        model.build_constraints = pyo.ConstraintList()
        model.flow_constraints = pyo.ConstraintList()
        model.shortage_constraints = pyo.ConstraintList()
        model.surplus_constraints = pyo.ConstraintList()
        eps = max(float(data["flow_zero_tolerance"]), 0.0)
        for k in range(horizon):
            for generator in generators:
                gi = g_index[generator]
                for region in regions:
                    ri = r_index[region]
                    key = (generator, region)
                    previous = float(data["initial_gen"][key]) if k == 0 else model.num_gen[k - 1, gi, ri]
                    model.build_constraints.add(model.num_gen[k, gi, ri] == previous + model.addgen[k, gi, ri])
                    model.build_constraints.add(
                        model.num_gen[k, gi, ri] <= int(data["maximum_gen"][key])
                    )
                    model.build_constraints.add(
                        model.addgen[k, gi, ri] <= int(data["maximum_gen"][key]) - int(data["initial_gen"][key])
                    )
            for line in lines:
                li = l_index[line]
                cap = float(data["line_capacity"][line])
                pos_on = model.flow_pos_on[k, li]
                neg_on = model.flow_neg_on[k, li]
                model.flow_constraints.add(pos_on + neg_on <= 1)
                if cap <= eps or cap <= 0:
                    model.flow_constraints.add(pos_on == 0)
                    model.flow_constraints.add(neg_on == 0)
                else:
                    model.flow_constraints.add(model.flow_pos[k, li] <= cap * pos_on)
                    model.flow_constraints.add(model.flow_neg[k, li] <= cap * neg_on)
                    model.flow_constraints.add(model.flow_pos[k, li] >= eps * pos_on)
                    model.flow_constraints.add(model.flow_neg[k, li] >= eps * neg_on)
                model.flow_constraints.add(model.flow_on[k, li] == pos_on + neg_on)
                previous_built = int(data["initial_lines"][line]) if k == 0 else model.line_built[k - 1, li]
                model.flow_constraints.add(model.line_built[k, li] >= previous_built)
                model.flow_constraints.add(model.line_built[k, li] >= model.flow_on[k, li])
                model.flow_constraints.add(model.line_built[k, li] <= previous_built + model.flow_on[k, li])

            for region in regions:
                ri = r_index[region]
                incident_capacity = sum(
                    float(data["line_capacity"][line])
                    for line in lines
                    if region in data["line_ends"][line]
                )
                for g in generators:
                    incident_capacity += (
                        int(data["maximum_gen"][(g, region)])
                        * float(data["generator_capacity"][g])
                    )
                for k_demand, demand in enumerate(data["demand"][region]):
                    if k_demand != k:
                        continue
                    big_m = max(float(demand) + incident_capacity, 1.0)
                    supply_terms = []
                    for generator in generators:
                        gi = g_index[generator]
                        supply_terms.append(
                            float(data["generator_capacity"][generator]) * model.num_gen[k, gi, ri]
                        )
                    for line in lines:
                        li = l_index[line]
                        source, destination = data["line_ends"][line]
                        coefficient = 1.0 if destination == region else -1.0 if source == region else 0.0
                        if coefficient:
                            supply_terms.append(
                                coefficient * (model.flow_pos[k, li] - model.flow_neg[k, li])
                            )
                    supply = sum(supply_terms)
                    model.shortage_constraints.add(model.shortage[k, ri] >= float(demand) - supply)
                    model.shortage_constraints.add(model.shortage[k, ri] <= big_m * model.shortage_on[k, ri])
                    model.surplus_constraints.add(
                        model.surplus[k, ri] >= supply - float(demand)
                    )

        gen_cost = sum(
            float(data["generator_install_cost"][generator])
            * model.addgen[k, g_index[generator], r_index[region]]
            for k in range(horizon)
            for generator in generators
            for region in regions
        )
        line_cost_terms = []
        for k in range(horizon):
            for line in lines:
                li = l_index[line]
                previous_built = int(data["initial_lines"][line]) if k == 0 else model.line_built[k - 1, li]
                line_cost_terms.append(
                    float(data["line_install_cost"][line]) * (model.line_built[k, li] - previous_built)
                )
        shortage_cost = sum(
            float(data["shortage_quadratic_penalty"]) * model.shortage[k, ri] ** 2
            + float(data["shortage_fixed_penalty"]) * model.shortage_on[k, ri]
            for k in range(horizon)
            for ri in range(len(regions))
        )
        surplus_cost = float(data["surplus_charge"]) * sum(
            model.surplus[k, ri]
            for k in range(horizon)
            for ri in range(len(regions))
        )
        model.obj = pyo.Objective(
            expr=gen_cost + sum(line_cost_terms) + shortage_cost + surplus_cost,
            sense=pyo.minimize,
        )
        return model

    @staticmethod
    def _score_plan(data: dict[str, Any], model: pyo.ConcreteModel) -> tuple[float, float, float, float, float, float]:
        g_index = {generator: i for i, generator in enumerate(data["generators"])}
        r_index = {region: i for i, region in enumerate(data["regions"])}
        l_index = {line: i for i, line in enumerate(data["lines"])}
        install_generators = 0.0
        install_lines = 0.0
        shortage_cost = 0.0
        surplus_cost = 0.0
        unused_available_capacity = 0.0
        for k in range(int(data["horizon"])):
            for generator in data["generators"]:
                for region in data["regions"]:
                    install_generators += (
                        float(data["generator_install_cost"][generator])
                        * float(pyo.value(model.addgen[k, g_index[generator], r_index[region]]))
                    )
            for line in data["lines"]:
                li = l_index[line]
                previous = int(data["initial_lines"][line]) if k == 0 else float(pyo.value(model.line_built[k - 1, li]))
                current = float(pyo.value(model.line_built[k, li]))
                install_lines += float(data["line_install_cost"][line]) * (current - previous)
            for region in data["regions"]:
                ri = r_index[region]
                demand = float(data["demand"][region][k])
                available = sum(
                    float(data["generator_capacity"][generator])
                    * float(pyo.value(model.num_gen[k, g_index[generator], ri]))
                    for generator in data["generators"]
                )
                for line in data["lines"]:
                    source, destination = data["line_ends"][line]
                    flow = float(pyo.value(model.flow_pos[k, l_index[line]])) - float(
                        pyo.value(model.flow_neg[k, l_index[line]])
                    )
                    if destination == region:
                        available += flow
                    elif source == region:
                        available -= flow
                shortage = max(demand - available, 0.0)
                surplus = max(available - demand, 0.0)
                unused_available_capacity += surplus
                shortage_cost += float(data["shortage_quadratic_penalty"]) * shortage**2
                shortage_cost += float(data["shortage_fixed_penalty"]) * float(
                    pyo.value(model.shortage_on[k, ri])
                )
                surplus_cost += float(data["surplus_charge"]) * surplus
        return (
            -(install_generators + install_lines + shortage_cost + surplus_cost),
            install_generators,
            install_lines,
            shortage_cost,
            surplus_cost,
            unused_available_capacity,
        )

    def _action_plan(self, data: dict[str, Any], model: pyo.ConcreteModel) -> np.ndarray:
        env = self.env
        mapping = list(env.mapping_act)
        index_by_key = {tuple(value): int(index) for index, value in mapping}
        plan = np.full((int(data["horizon"]), len(mapping)), -1.0, dtype=np.float32)
        g_index = {generator: i for i, generator in enumerate(data["generators"])}
        r_index = {region: i for i, region in enumerate(data["regions"])}
        l_index = {line: i for i, line in enumerate(data["lines"])}
        for k in range(int(data["horizon"])):
            for generator in data["generators"]:
                for region in data["regions"]:
                    amount = float(pyo.value(model.addgen[k, g_index[generator], r_index[region]]))
                    key = ("addgen", generator, region)
                    index = index_by_key[key]
                    maximum = float(env.action_high[index])
                    plan[k, index] = -1.0 if maximum <= 0 else 2.0 * amount / maximum - 1.0
            for line in data["lines"]:
                index = index_by_key[("powflow", line)]
                flow = float(pyo.value(model.flow_pos[k, l_index[line]])) - float(
                    pyo.value(model.flow_neg[k, l_index[line]])
                )
                cap = float(data["line_capacity"][line])
                plan[k, index] = 0.0 if cap <= 0 else flow / cap
        return np.stack([self._validate_action(action) for action in plan], axis=0)

    def solve(self) -> MILPOracleResult:
        data = self._capture_snapshot()
        snapshot = OracleSnapshot(
            self.family,
            int(data["time_index"]),
            int(data["horizon"]),
            data,
        )
        model = self._build_model(data)
        results = solve_to_global_optimality(model, self.solver, tee=self.tee, problem_class="GTEP MIQP")
        objective = objective_value(model)
        (
            predicted_return,
            generator_cost,
            line_cost,
            shortage_cost,
            surplus_cost,
            unused_available_capacity,
        ) = self._score_plan(data, model)
        if not np.isclose(objective, -predicted_return, rtol=1e-7, atol=1e-5):
            raise MILPOracleError(
                f"GTEP objective/return mismatch: model={objective}, independent score={predicted_return}."
            )
        predicted_reward = -(generator_cost + line_cost + surplus_cost)
        plan = self._action_plan(data, model)
        action = self._validate_action(plan[0])
        result = MILPOracleResult(
            family=self.family,
            action=action,
            plan=plan,
            objective_value=objective,
            objective_sense="minimize",
            problem_class="MIQP",
            solver_status=str(results.solver.status),
            termination_condition=str(results.solver.termination_condition),
            snapshot=snapshot,
            realized_reward=None,
            realized_return=None,
            realized_cost=None,
            upper_bound_certified=False,
            objective_metric="penalized_cost",
            safety_budget=None,
            metrics={
                "periods_solved": int(data["horizon"]),
                "predicted_reward": predicted_reward,
                "predicted_operating_reward": -(generator_cost + line_cost),
                "predicted_surplus_charge": surplus_cost,
                "predicted_unused_available_capacity": unused_available_capacity,
                "predicted_cost": shortage_cost,
                "predicted_return": predicted_return,
                "predicted_penalized_return": predicted_return,
                "predicted_generator_install_cost": generator_cost,
                "predicted_line_install_cost": line_cost,
                "predicted_shortage_cost": shortage_cost,
                "uses_forecasts": False,
                "predicted_metrics_are_model_estimates": True,
                "upper_bound_reason": "The model objective includes simulator shortage cost; no CMDP zero-cost feasibility certificate is claimed.",
            },
        )
        self.last_result = result
        return result


__all__ = ["GTEPMILPAgent"]
