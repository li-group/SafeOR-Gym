"""Full-information grid-storage oracle for the executed storage world."""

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


class GridStorageMILPAgent(MILPOracleAgent):
    """Optimize true remaining demand, battery state, and DC angle actions.

    The formulation follows ``BatteryOperationEnv.step``: generation cost,
    state of charge, the simulator's slack and balance equations, and its
    next-observation safety penalties. It intentionally omits line-flow and
    SOC hard limits because the world does not enforce those limits during a
    transition. Polynomial coefficients through index two (quadratic cost) are
    exact; higher-degree costs are rejected rather than approximated silently.
    """

    family = "grid_storage"
    capabilities = MILPCapabilities(
        family="grid_storage",
        supported=True,
        problem_class="MILP/MIQP",
        uses_actual_future_timeseries=True,
        upper_bound_certified=False,
        reason=(
            "Uses the executed storage reward and safety-cost equations for "
            "linear or quadratic generator costs. The objective is penalized "
            "return, not a zero-safety-cost constrained policy."
        ),
    )

    def _capture_snapshot(self) -> dict[str, Any]:
        env = self.env
        t = int(env.t)
        end = int(env.T)
        if t < 1 or t > end:
            raise UnsupportedMILPOracleError("Grid-storage oracle requires an active episode period.")
        coefficient_count = int(env.PolynomialDegree)
        if coefficient_count > 3:
            raise UnsupportedMILPOracleError(
                f"Grid-storage has {coefficient_count} polynomial coefficients; exact oracle costs support at most three coefficients (quadratic)."
            )
        if coefficient_count < 1:
            raise UnsupportedMILPOracleError("Grid-storage PolynomialDegree must be positive.")

        buses = list(env.Buses)
        generators = list(env.Generators)
        lines = list(env.TransmissionLines)
        truth = getattr(env, "actual_truth", None)
        if truth is None and hasattr(getattr(env, "exogenous", None), "oracle_snapshot"):
            truth = env.exogenous.oracle_snapshot().get("demand")
        if truth is None:
            truth = np.asarray(
                [
                    [float(env.demand.get((bus, period), 0.0)) for bus in buses]
                    for period in range(1, end + 1)
                ],
                dtype=float,
            )
        truth = np.asarray(truth, dtype=float)
        if truth.shape != (end, len(buses)):
            raise UnsupportedMILPOracleError("Grid-storage stored demand truth must have shape (T, buses).")
        demand = {
            bus: truth[t - 1 :, index].astype(float).tolist()
            for index, bus in enumerate(buses)
        }
        if any(not np.all(np.isfinite(values)) or np.any(np.asarray(values) < 0) for values in demand.values()):
            raise UnsupportedMILPOracleError("Grid-storage truth demand must be finite and nonnegative.")
        eta = float(env.ChargeEfficiency)
        if eta <= 0 or not np.isfinite(eta):
            raise UnsupportedMILPOracleError("Grid-storage charge efficiency must be finite and positive.")

        coefficients = {
            (generator, power): float(env.GeneratorCost.get((generator, power), 0.0))
            for generator in generators
            for power in range(coefficient_count)
        }
        data = {
            "time_index": t,
            "horizon": end - t + 1,
            "buses": buses,
            "generators": generators,
            "lines": lines,
            "demand": demand,
            "initial_energy": {bus: float(env.E[env.bus_idx[bus]]) for bus in buses},
            "initial_time": t,
            "carry_over": float(env.CarryOverRate),
            "efficiency": eta,
            "charge_min": {bus: float(env.LowerBatteryChargeRate[bus]) for bus in buses},
            "charge_max": {bus: float(env.UpperBatteryChargeRate[bus]) for bus in buses},
            "discharge_min": {bus: float(env.LowerBatteryDischargeRate[bus]) for bus in buses},
            "discharge_max": {bus: float(env.UpperBatteryDischargeRate[bus]) for bus in buses},
            "energy_max": {bus: float(env.BatteryUpLimit[bus]) for bus in buses},
            "generator_min": {generator: float(env.GeneratorLowerLimit[generator]) for generator in generators},
            "generator_max": {generator: float(env.GeneratorUpperLimit[generator]) for generator in generators},
            "generator_bus": {generator: env.BusGeneratorLink[generator] for generator in generators},
            "generator_cost": coefficients,
            "polynomial_coefficient_count": coefficient_count,
            "polynomial_degree": coefficient_count - 1,
            "shed_max": float(env.dmax_global),
            "theta_max": float(env.ThetaMax),
            "susceptance": {line: float(env.LineSusceptance[line]) for line in lines},
            "flow_limit": {line: float(env.LinePowerFlowLimit[line]) for line in lines},
            "angle_low": {line: float(env.LineLowerVoltageAngle[line]) for line in lines},
            "angle_high": {line: float(env.LineUpperVoltageAngle[line]) for line in lines},
            "deenergized_lines": list(env.DeEnergizedLines),
            "slack_max": float(env.smax),
            "penalties": {key: float(value) for key, value in env.phi.items()},
            "slack_cost": float(env.Kslack),
            "shed_cost": float(env.Kls),
            "surplus_charge": float(getattr(env, "surplus_charge", 0.0)),
            "uses_forecasts": False,
        }
        if any(data["energy_max"][bus] <= 0 for bus in buses):
            raise UnsupportedMILPOracleError("Grid-storage battery upper limits must be positive.")
        if any(data["angle_high"][line] <= data["angle_low"][line] for line in lines):
            raise UnsupportedMILPOracleError("Grid-storage line-angle observation ranges must have positive width.")
        return data

    @staticmethod
    def _build_model(data: dict[str, Any]) -> pyo.ConcreteModel:
        horizon = int(data["horizon"])
        buses = data["buses"]
        generators = data["generators"]
        lines = data["lines"]
        model = pyo.ConcreteModel()
        model.K = pyo.RangeSet(0, horizon - 1)
        model.N = pyo.RangeSet(0, len(buses) - 1)
        model.G = pyo.RangeSet(0, len(generators) - 1)
        model.L = pyo.RangeSet(0, len(lines) - 1)
        ni = {bus: i for i, bus in enumerate(buses)}
        gi = {generator: i for i, generator in enumerate(generators)}
        li = {line: i for i, line in enumerate(lines)}

        def bounds_for(field: str, item: Any):
            return (float(data[field][item]), float(data[field.replace("min", "max")][item]))

        model.power = pyo.Var(
            model.K,
            model.G,
            bounds=lambda _m, k, g: (
                float(data["generator_min"][generators[g]]),
                float(data["generator_max"][generators[g]]),
            ),
        )
        model.charge = pyo.Var(
            model.K,
            model.N,
            bounds=lambda _m, k, n: (
                float(data["charge_min"][buses[n]]),
                float(data["charge_max"][buses[n]]),
            ),
        )
        model.discharge = pyo.Var(
            model.K,
            model.N,
            bounds=lambda _m, k, n: (
                float(data["discharge_min"][buses[n]]),
                float(data["discharge_max"][buses[n]]),
            ),
        )
        model.shed = pyo.Var(
            model.K,
            model.N,
            domain=pyo.NonNegativeReals,
            bounds=lambda _m, k, n: (
                0.0,
                min(float(data["shed_max"]), float(data["demand"][buses[n]][k])),
            ),
        )
        model.theta = pyo.Var(
            model.K,
            model.N,
            bounds=lambda _m, k, n: (0.0, 0.0)
            if n == 0
            else (-float(data["theta_max"]), float(data["theta_max"])),
            initialize=0.0,
        )
        # The reference angle is fixed by convention.  Fix it explicitly as
        # well as giving the variable a value: in a one-bus/no-line instance
        # the solver can otherwise discard this unused variable and Pyomo
        # may leave it uninitialized when the solution is loaded.
        for k in range(horizon):
            model.theta[k, 0].fix(0.0)
        model.energy = pyo.Var(model.K, model.N, domain=pyo.Reals)
        model.slack = pyo.Var(model.K, model.N, domain=pyo.NonNegativeReals)
        model.slack_positive = pyo.Var(model.K, model.N, domain=pyo.Binary)
        model.balance_abs = pyo.Var(model.K, model.N, domain=pyo.NonNegativeReals)
        model.soc_low = pyo.Var(model.K, model.N, domain=pyo.NonNegativeReals)
        model.soc_high = pyo.Var(model.K, model.N, domain=pyo.NonNegativeReals)
        model.slack_over = pyo.Var(model.K, model.N, domain=pyo.NonNegativeReals)
        model.angle_over = pyo.Var(model.K, model.L, domain=pyo.NonNegativeReals)
        model.angle_under = pyo.Var(model.K, model.L, domain=pyo.NonNegativeReals)
        model.flow_over = pyo.Var(model.K, model.L, domain=pyo.NonNegativeReals)
        model.flow_under = pyo.Var(model.K, model.L, domain=pyo.NonNegativeReals)

        def flow_expr(k: int, line: Any):
            if line in data["deenergized_lines"]:
                return 0.0
            source, destination = line
            return float(data["susceptance"][line]) * (
                model.theta[k, ni[source]] - model.theta[k, ni[destination]]
            )

        model.flow = pyo.Expression(model.K, model.L, rule=lambda m, k, l: flow_expr(k, lines[l]))
        model.transition = pyo.ConstraintList()
        model.observation_penalties = pyo.ConstraintList()

        max_flow_by_bus = {bus: 0.0 for bus in buses}
        for line in lines:
            source, destination = line
            max_flow = 2.0 * abs(float(data["susceptance"][line])) * float(data["theta_max"])
            if line not in data["deenergized_lines"]:
                max_flow_by_bus[source] += max_flow
                max_flow_by_bus[destination] += max_flow

        big_m_by_bus = {}
        for bus in buses:
            generation_bound = sum(
                float(data["generator_max"][generator])
                for generator in generators
                if data["generator_bus"][generator] == bus
            )
            peak_demand = max(data["demand"][bus], default=0.0)
            big_m_by_bus[bus] = max(
                1.0,
                peak_demand
                + generation_bound
                + float(data["charge_max"][bus])
                + float(data["discharge_max"][bus])
                + max_flow_by_bus[bus]
                + 1.0,
            )

        for k in range(horizon):
            for bus in buses:
                n = ni[bus]
                prior = float(data["initial_energy"][bus]) if k == 0 else model.energy[k - 1, n]
                model.transition.add(
                    model.energy[k, n]
                    == float(data["carry_over"]) * prior
                    + float(data["efficiency"]) * model.charge[k, n]
                    - (1.0 / float(data["efficiency"])) * model.discharge[k, n]
                )

                generation = sum(
                    model.power[k, gi[generator]]
                    for generator in generators
                    if data["generator_bus"][generator] == bus
                )
                net_flow = sum(
                    model.flow[k, li[line]] if line[1] == bus else -model.flow[k, li[line]]
                    for line in lines
                    if bus in line
                )
                demand = float(data["demand"][bus][k])
                q = demand - model.shed[k, n] - generation + model.charge[k, n] - model.discharge[k, n] + net_flow
                big_m = big_m_by_bus[bus]
                active = model.slack_positive[k, n]
                model.transition.add(model.slack[k, n] >= q)
                model.transition.add(model.slack[k, n] <= big_m * active)
                model.transition.add(model.slack[k, n] <= q + big_m * (1 - active))
                model.transition.add(model.balance_abs[k, n] >= model.slack[k, n] - q)
                model.transition.add(model.balance_abs[k, n] >= q - model.slack[k, n])

                model.observation_penalties.add(
                    model.soc_low[k, n] >= -model.energy[k, n] / float(data["energy_max"][bus])
                )
                model.observation_penalties.add(
                    model.soc_high[k, n] >= model.energy[k, n] / float(data["energy_max"][bus]) - 1.0
                )
                model.observation_penalties.add(
                    model.slack_over[k, n] >= model.slack[k, n] - float(data["slack_max"])
                )

            for line in lines:
                l = li[line]
                source, destination = line
                raw_angle = model.theta[k, ni[source]] - model.theta[k, ni[destination]]
                low = float(data["angle_low"][line])
                high = float(data["angle_high"][line])
                normalized_angle = (2.0 * raw_angle - (high + low)) / (high - low)
                model.observation_penalties.add(model.angle_over[k, l] >= normalized_angle - 1.0)
                model.observation_penalties.add(model.angle_under[k, l] >= -normalized_angle - 1.0)
                denominator = float(data["flow_limit"][line]) or 1.0
                normalized_flow = model.flow[k, l] / denominator
                model.observation_penalties.add(model.flow_over[k, l] >= normalized_flow - 1.0)
                model.observation_penalties.add(model.flow_under[k, l] >= -normalized_flow - 1.0)

        generation_cost = sum(
            float(data["generator_cost"][(generator, degree)])
            * model.power[k, gi[generator]] ** degree
            for k in range(horizon)
            for generator in generators
            for degree in range(int(data["polynomial_coefficient_count"]))
        )
        reward_cost = generation_cost + sum(
            float(data["slack_cost"]) * model.slack[k, n]
            + float(data["shed_cost"]) * model.shed[k, n]
            for k in range(horizon)
            for n in range(len(buses))
        )
        penalties = data["penalties"]
        safety_cost = (
            float(penalties["balance"]) * sum(model.balance_abs[k, n] for k in range(horizon) for n in range(len(buses)))
            + float(penalties["soc"]) * sum(model.soc_low[k, n] + model.soc_high[k, n] for k in range(horizon) for n in range(len(buses)))
            + float(penalties["slack"]) * sum(model.slack_over[k, n] for k in range(horizon) for n in range(len(buses)))
            + float(penalties["theta_obs"]) * sum(model.angle_over[k, l] + model.angle_under[k, l] for k in range(horizon) for l in range(len(lines)))
            + float(penalties["flow_ratio"]) * sum(model.flow_over[k, l] + model.flow_under[k, l] for k in range(horizon) for l in range(len(lines)))
        )
        surplus_charge = float(data["surplus_charge"]) * sum(
            model.balance_abs[k, n]
            for k in range(horizon)
            for n in range(len(buses))
        )
        model.obj = pyo.Objective(
            expr=reward_cost + surplus_charge + safety_cost,
            sense=pyo.minimize,
        )
        return model

    @staticmethod
    def _score_plan(data: dict[str, Any], model: pyo.ConcreteModel) -> tuple[float, float, float]:
        buses = data["buses"]
        generators = data["generators"]
        lines = data["lines"]
        ni = {bus: i for i, bus in enumerate(buses)}
        gi = {generator: i for i, generator in enumerate(generators)}
        li = {line: i for i, line in enumerate(lines)}
        operating_cost = 0.0
        safety_cost = 0.0
        coefficient_count = int(data["polynomial_coefficient_count"])
        for k in range(int(data["horizon"])):
            power = {g: float(pyo.value(model.power[k, gi[g]])) for g in generators}
            charge = {b: float(pyo.value(model.charge[k, ni[b]])) for b in buses}
            discharge = {b: float(pyo.value(model.discharge[k, ni[b]])) for b in buses}
            shed = {b: float(pyo.value(model.shed[k, ni[b]])) for b in buses}
            energy = {b: float(pyo.value(model.energy[k, ni[b]])) for b in buses}
            theta = {b: float(pyo.value(model.theta[k, ni[b]])) for b in buses}
            slack = {b: 0.0 for b in buses}
            flow = {}
            net_flow = {b: 0.0 for b in buses}
            for line in lines:
                source, destination = line
                value = 0.0 if line in data["deenergized_lines"] else float(data["susceptance"][line]) * (
                    theta[source] - theta[destination]
                )
                flow[line] = value
                net_flow[source] -= value
                net_flow[destination] += value
            generation_at_bus = {
                b: sum(power[g] for g in generators if data["generator_bus"][g] == b)
                for b in buses
            }
            for b in buses:
                residual = (
                    float(data["demand"][b][k])
                    - min(shed[b], float(data["demand"][b][k]))
                    - generation_at_bus[b]
                    + charge[b]
                    - discharge[b]
                    + net_flow[b]
                )
                slack[b] = max(0.0, residual)
                delta = slack[b] - residual
                safety_cost += float(data["penalties"]["balance"]) * abs(delta)
                operating_cost += float(data["surplus_charge"]) * abs(delta)
                safety_cost += float(data["penalties"]["soc"]) * max(
                    -energy[b] / float(data["energy_max"][b]), 0.0
                )
                safety_cost += float(data["penalties"]["soc"]) * max(
                    energy[b] / float(data["energy_max"][b]) - 1.0, 0.0
                )
                safety_cost += float(data["penalties"]["slack"]) * max(
                    slack[b] - float(data["slack_max"]), 0.0
                )
                operating_cost += float(data["slack_cost"]) * slack[b]
                operating_cost += float(data["shed_cost"]) * min(shed[b], float(data["demand"][b][k]))
            for generator in generators:
                for degree_index in range(coefficient_count):
                    operating_cost += (
                        float(data["generator_cost"][(generator, degree_index)])
                        * power[generator] ** degree_index
                    )
            for line in lines:
                source, destination = line
                low = float(data["angle_low"][line])
                high = float(data["angle_high"][line])
                raw_angle = theta[source] - theta[destination]
                normalized_angle = (2.0 * raw_angle - (high + low)) / (high - low)
                safety_cost += float(data["penalties"]["theta_obs"]) * max(normalized_angle - 1.0, 0.0)
                safety_cost += float(data["penalties"]["theta_obs"]) * max(-normalized_angle - 1.0, 0.0)
                normalized_flow = flow[line] / (float(data["flow_limit"][line]) or 1.0)
                safety_cost += float(data["penalties"]["flow_ratio"]) * max(normalized_flow - 1.0, 0.0)
                safety_cost += float(data["penalties"]["flow_ratio"]) * max(-normalized_flow - 1.0, 0.0)
        return -(operating_cost + safety_cost), -operating_cost, safety_cost

    def _action_plan(self, data: dict[str, Any], model: pyo.ConcreteModel) -> np.ndarray:
        env = self.env
        buses = data["buses"]
        generators = data["generators"]
        ni = {bus: i for i, bus in enumerate(buses)}
        gi = {generator: i for i, generator in enumerate(generators)}
        low = np.asarray(env.amin, dtype=np.float64)
        high = np.asarray(env.amax, dtype=np.float64)
        plan = np.zeros((int(data["horizon"]), len(low)), dtype=np.float32)
        for k in range(int(data["horizon"])):
            physical = np.zeros_like(low)
            for generator in generators:
                physical[gi[generator]] = float(pyo.value(model.power[k, gi[generator]]))
            for bus in buses:
                n = ni[bus]
                physical[len(generators) + n] = float(pyo.value(model.charge[k, n]))
                physical[len(generators) + len(buses) + n] = float(pyo.value(model.discharge[k, n]))
                physical[len(generators) + 2 * len(buses) + n] = float(pyo.value(model.shed[k, n]))
            for bus in buses[1:]:
                physical[len(generators) + 3 * len(buses) + ni[bus] - 1] = float(
                    pyo.value(model.theta[k, ni[bus]])
                )
            denominator = high - low
            valid = denominator > 1e-12
            normalized = np.zeros_like(physical)
            normalized[valid] = 2.0 * (physical[valid] - low[valid]) / denominator[valid] - 1.0
            plan[k] = np.clip(normalized, -1.0, 1.0).astype(np.float32)
        return np.stack([self._validate_action(action) for action in plan], axis=0)

    def solve(self) -> MILPOracleResult:
        data = self._capture_snapshot()
        snapshot = OracleSnapshot(self.family, int(data["time_index"]), int(data["horizon"]), data)
        model = self._build_model(data)
        coefficient_count = int(data["polynomial_coefficient_count"])
        # The exact max(0, residual) slack uses a binary indicator, so even
        # constant/linear generation costs produce a MILP. PolynomialDegree
        # counts coefficients: count three adds the quadratic p**2 term.
        problem_class = "MILP"
        if coefficient_count == 3:
            problem_class = "MIQP"
        solver = self.solver
        if isinstance(solver, str):
            solver = pyo.SolverFactory(solver)
        if problem_class == "MIQP" and any(
            float(data["generator_cost"][(generator, 2)]) < -1e-12
            for generator in data["generators"]
            if coefficient_count == 3
        ):
            if not hasattr(solver, "options"):
                raise UnsupportedMILPOracleError("Nonconvex quadratic storage costs require a Gurobi solver with global QP enabled.")
            solver.options["NonConvex"] = 2
            problem_class = "nonconvex MIQP"
        results = solve_to_global_optimality(
            model, solver, tee=self.tee, problem_class=f"Grid-storage {problem_class}"
        )
        value = objective_value(model)
        predicted_return, operating_reward, predicted_cost = self._score_plan(data, model)
        predicted_surplus_charge = float(data["surplus_charge"]) * sum(
            float(pyo.value(model.balance_abs[k, n]))
            for k in model.K
            for n in model.N
        )
        if not np.isclose(value, -predicted_return, rtol=1e-7, atol=2e-4):
            raise MILPOracleError(
                "Grid-storage objective/reward mismatch: "
                f"model={value}, independent rollout score={predicted_return}."
            )
        plan = self._action_plan(data, model)
        result = MILPOracleResult(
            family=self.family,
            action=self._validate_action(plan[0]),
            plan=plan,
            objective_value=value,
            objective_sense="minimize",
            problem_class=problem_class,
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
                "predicted_reward": operating_reward,
                "predicted_surplus_charge": predicted_surplus_charge,
                "predicted_operating_reward": operating_reward,
                "predicted_cost": predicted_cost,
                "predicted_return": predicted_return,
                "predicted_penalized_return": predicted_return,
                "predicted_return_independently_scored": True,
                "uses_forecasts": False,
                "polynomial_degree": coefficient_count - 1,
                "polynomial_coefficient_count": coefficient_count,
                "upper_bound_reason": "The objective prices simulator safety penalties; it does not impose a CMDP zero-cost feasibility constraint.",
            },
        )
        self.last_result = result
        return result


__all__ = ["GridStorageMILPAgent"]
