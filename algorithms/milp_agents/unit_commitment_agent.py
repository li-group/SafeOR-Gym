"""Whole-horizon unit-commitment MILP/MIQP oracle using the native constraints."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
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


_NATIVE_PATH = (
    Path(__file__).resolve().parents[2]
    / "environments"
    / "envs"
    / "UnitCommitment"
    / "full_space_opt.py"
)


def _native_uc_module() -> Any:
    name = "_safeor_milp_native_unit_commitment"
    existing = __import__("sys").modules.get(name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(name, _NATIVE_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load the native UC model at {_NATIVE_PATH}.")
    module = importlib.util.module_from_spec(spec)
    __import__("sys").modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        __import__("sys").modules.pop(name, None)
        raise
    return module


class UnitCommitmentMILPAgent(MILPOracleAgent):
    """Solve the actual deterministic UC horizon as MILP or explicit MIQP.

    The native full-space constraints are retained. Its auxiliary quadratic
    cost equalities are replaced by the equivalent direct objective, making
    the quadratic case a genuine MIQP instead of an MIQCP mislabeled as MILP.
    Only an episode-start solve is supported: later commitment-history state
    is not reconstructed from the native builder's static initial conditions.
    """

    family = "unit_commitment"
    capabilities = MILPCapabilities(
        family="unit_commitment",
        supported=True,
        problem_class="MIQP",
        uses_actual_future_timeseries=True,
        upper_bound_certified=False,
        reason=(
            "Uses reset-captured episode demand and optional production-price "
            "truth with native physical constraints; only episode-start solves "
            "are currently supported."
        ),
    )

    def capability_report(self) -> MILPCapabilities:
        if int(getattr(self.env, "t", 0)) != 0 and self.last_result is None:
            return MILPCapabilities(
                family=self.family,
                supported=False,
                problem_class=self.capabilities.problem_class,
                uses_actual_future_timeseries=True,
                upper_bound_certified=False,
                reason=(
                    "UC solves are supported only at t=0; current commitment, "
                    "ramp, and minimum-time history are not reconstructed later."
                ),
            )
        if (
            getattr(self.env, "forecast_mode", None) is None
            and getattr(self.env, "model_type", None) == "normal"
            and self._actual_demand_profile(self.env) is None
        ):
            return MILPCapabilities(
                family=self.family,
                supported=False,
                problem_class=self.capabilities.problem_class,
                uses_actual_future_timeseries=False,
                upper_bound_certified=False,
                reason=(
                    "Legacy UC normal mode is supported only when reset has "
                    "stored its actual episode demand profile."
                ),
            )
        return self.capabilities

    @staticmethod
    def _exogenous_truth(env: Any) -> dict[str, Any]:
        """Read the optional shared episode-truth API without using forecasts."""

        for name in ("episode_exogenous_data", "exogenous_data", "exogenous"):
            source = getattr(env, name, None)
            if source is None:
                continue
            if hasattr(source, "oracle_snapshot"):
                return dict(source.oracle_snapshot())
            if isinstance(source, dict):
                return source
        return {}

    @classmethod
    def _actual_demand_profile(cls, env: Any) -> np.ndarray | None:
        """Return the fixed episode truth, with deterministic data as fallback."""

        for name in ("actual_truth", "actual_demand", "actual_demand_profile", "demand_truth"):
            profile = getattr(env, name, None)
            if profile is not None:
                return np.asarray(profile, dtype=float).copy()
        exogenous = cls._exogenous_truth(env)
        if "demand" in exogenous:
            return np.asarray(exogenous["demand"], dtype=float).copy()
        if getattr(env, "model_type", None) != "normal":
            profile = getattr(env, "deterministic_demand", None)
            if profile is not None:
                return np.asarray(profile, dtype=float).copy()
        return None

    @classmethod
    def _production_price_profile(cls, env: Any) -> np.ndarray | None:
        """Return realized production prices; forecast-state values are ignored."""

        profile = getattr(env, "production_price_profile", None)
        if profile is None:
            profile = cls._exogenous_truth(env).get("production_price_profile")
        if profile is None:
            return None
        values = np.asarray(profile, dtype=float)
        if values.size == 0:
            # An absent legacy profile means the simulator's multiplier is 1.
            return None
        if values.ndim == 0:
            values = np.full(int(env.T), float(values), dtype=float)
        return values.copy()

    def act(self, observation: Any) -> np.ndarray:
        """Solve at t=0, then execute the offline plan; reset means a fresh solve."""
        del observation
        time_index = int(self.env.t)
        if time_index == 0:
            result = self.solve()
        else:
            result = self.last_result
            if result is None:
                raise UnsupportedMILPOracleError("UC plan must be solved at t=0 before replay.")
        if time_index < 0 or time_index >= len(result.plan):
            raise UnsupportedMILPOracleError("UC has no remaining action periods in its plan.")
        if len(result.plan) != int(self.env.T):
            raise UnsupportedMILPOracleError("UC horizon changed; reset and solve a new plan.")
        actual_demand = self._actual_demand_profile(self.env)
        if actual_demand is None:
            raise UnsupportedMILPOracleError("UC episode has no stored actual demand profile.")
        planned_demand = np.asarray(result.snapshot.data["actual_demand"], dtype=float)
        if not np.array_equal(actual_demand, planned_demand):
            raise UnsupportedMILPOracleError("UC actual demand changed; reset and solve a new plan.")
        actual_price = self._production_price_profile(self.env)
        planned_price = result.snapshot.data.get("production_price_profile")
        if (actual_price is None) != (planned_price is None) or (
            actual_price is not None
            and not np.array_equal(actual_price, np.asarray(planned_price, dtype=float))
        ):
            raise UnsupportedMILPOracleError("UC production price truth changed; reset and solve a new plan.")
        return self._validate_action(result.plan[time_index])

    def _capture_snapshot(self) -> tuple[OracleSnapshot, np.ndarray, np.ndarray | None]:
        env = self.env
        if int(getattr(env, "t", 0)) != 0:
            raise UnsupportedMILPOracleError("UC solves are supported only at t=0; use act to replay an existing plan.")
        capability = self.capability_report()
        if not capability.supported:
            raise UnsupportedMILPOracleError(capability.reason)
        horizon = int(env.T)
        demand = self._actual_demand_profile(env)
        if demand is None:
            raise UnsupportedMILPOracleError(
                "UC requires the actual episode demand profile captured at reset."
            )
        if demand.ndim != 2 or demand.shape != (horizon, int(env.num_bus)) or not np.all(np.isfinite(demand)):
            raise UnsupportedMILPOracleError(
                "UC deterministic_demand must contain the actual full episode horizon."
            )
        price = self._production_price_profile(env)
        if price is not None:
            if price.ndim != 1 or price.shape[0] != horizon:
                raise UnsupportedMILPOracleError(
                    "UC production_price_profile must contain one multiplier per period."
                )
            if not np.all(np.isfinite(price)) or np.any(price < 0.0):
                raise UnsupportedMILPOracleError("UC production price multipliers must be finite and nonnegative.")
        data = {
            "actual_demand": demand.tolist(),
            # Kept for existing serialized reports and consumers of the
            # original deterministic-only snapshot schema.
            "actual_deterministic_demand": demand.tolist(),
            "actual_demand_source": (
                "stored_episode_truth"
                if getattr(env, "model_type", None) == "normal"
                or getattr(env, "actual_truth", None) is not None
                or getattr(env, "actual_demand", None) is not None
                or getattr(env, "actual_demand_profile", None) is not None
                else "deterministic_profile"
            ),
            "production_price_profile": None if price is None else price.tolist(),
            "surplus_charge": float(getattr(env, "surplus_charge", 0.0)),
            "uses_forecasts": False,
            "initial_commitment": np.asarray(env.u0, dtype=float).tolist(),
            "initial_power": np.asarray(env.p0, dtype=float).tolist(),
            "initial_angles": np.asarray(env.pi0, dtype=float).tolist(),
            "quadratic_cost_coefficients": np.asarray(env.a, dtype=float).tolist(),
            "time_index": 0,
            "horizon": horizon,
        }
        parameter_names = (
            "num_gen", "num_bus", "num_line", "gen_bus", "bus_gen", "line_bus",
            "B", "F_max", "F_min", "Pi_max", "Pi_min", "P_max", "P_min",
            "a", "b", "c", "UT", "DT", "RU", "RD", "SU", "SD",
            "hot_cost", "cold_cost", "cold_hrs", "C_SD", "C_LS", "C_RP", "R",
            "u0_seq", "u0", "p0", "pi0", "scale_action",
        )
        data["model_parameters"] = {
            name: copy.deepcopy(getattr(env, name)) for name in parameter_names
        }
        return OracleSnapshot(self.family, 0, horizon, data), demand, price

    @staticmethod
    def _replace_cost_equalities_with_objective(
        model: Any,
        production_price_profile: np.ndarray | None = None,
        surplus_charge: float = 0.0,
    ) -> str:
        """Keep the native linear constraints and make the objective direct."""

        for name in ("pc", "suc", "sdc", "lsc", "rpc", "tc"):
            getattr(model, name).deactivate()

        production = sum(
            (1.0 if production_price_profile is None else float(production_price_profile[int(t) - 1]))
            * (
                model.a[i] * model.p[t, i] ** 2
                + model.b[i] * model.p[t, i]
                + model.c[i]
            )
            for t in model.T_set
            for i in model.generators
        )
        startup = sum(
            model.hot_cost[i] * model.v[t, i]
            for t in model.T_set
            for i in model.generators
        )
        shutdown = sum(
            model.C_SD[i] * model.w[t, i]
            for t in model.T_set
            for i in model.generators
        )
        load_shedding = sum(
            model.C_LS * model.s_pos[t, n]
            for t in model.T_set
            for n in model.buses
        )
        reserve_penalty = sum(model.C_RP * model.sr[t] for t in model.T_set)
        surplus = float(surplus_charge) * sum(
            model.s_neg[t, n] for t in model.T_set for n in model.buses
        )
        model.obj.set_value(
            production + startup + shutdown + load_shedding + reserve_penalty + surplus
        )
        return "MIQP" if any(abs(float(model.a[i])) > 1e-12 for i in model.generators) else "MILP"

    @staticmethod
    def _score_reward(
        model: Any,
        production_price_profile: np.ndarray | None = None,
        surplus_charge: float = 0.0,
    ) -> float:
        """Recompute the native reward components from the solved schedule."""

        total_cost = 0.0
        for t in model.T_set:
            production_cost = 0.0
            for i in model.generators:
                power = float(pyo.value(model.p[t, i]))
                started = float(pyo.value(model.v[t, i]))
                stopped = float(pyo.value(model.w[t, i]))
                production_cost += (
                    float(model.a[i]) * power**2
                    + float(model.b[i]) * power
                    + float(model.c[i])
                )
                total_cost += float(model.hot_cost[i]) * started
                total_cost += float(model.C_SD[i]) * stopped
            multiplier = (
                1.0
                if production_price_profile is None
                else float(production_price_profile[int(t) - 1])
            )
            total_cost += multiplier * production_cost
            total_cost += sum(
                float(model.C_LS) * float(pyo.value(model.s_pos[t, n]))
                for n in model.buses
            )
            total_cost += float(model.C_RP) * float(pyo.value(model.sr[t]))
            for n in model.buses:
                generation = sum(
                    float(pyo.value(model.p[t, i])) for i in model.bus_gen[n]
                )
                flow_in = sum(
                    float(pyo.value(model.f[t, line]))
                    for line in model.to_bus_lines[n]
                )
                flow_out = sum(
                    float(pyo.value(model.f[t, line]))
                    for line in model.from_bus_lines[n]
                )
                demand = float(pyo.value(model.demand[t, n]))
                surplus = max(generation + flow_in - flow_out - demand, 0.0)
                total_cost += float(surplus_charge) * surplus
        return -total_cost

    def _action_plan(self, env: Any, model: Any) -> np.ndarray:
        horizon = int(env.T)
        num_gen = int(env.num_gen)
        num_bus = int(env.num_bus)
        include_angle = num_bus > 1
        u = np.array(
            [[float(pyo.value(model.u[t, i])) for i in range(num_gen)] for t in range(1, horizon + 1)],
            dtype=np.float64,
        )
        power = np.array(
            [[float(pyo.value(model.p[t, i])) for i in range(num_gen)] for t in range(1, horizon + 1)],
            dtype=np.float64,
        )
        angle = np.array(
            [
                [float(pyo.value(model.pi[t, n])) for n in range(1, num_bus)]
                for t in range(1, horizon + 1)
            ],
            dtype=np.float64,
        ) if include_angle else np.zeros((horizon, 0), dtype=np.float64)

        if bool(env.scale_action):
            pmin = np.asarray(env.P_min, dtype=float)
            pmax = np.asarray(env.P_max, dtype=float)
            pden = pmax - pmin
            p_action = np.zeros_like(power)
            valid = pden > 1e-12
            p_action[:, valid] = 2.0 * (power[:, valid] - pmin[valid]) / pden[valid] - 1.0
            p_action[:, valid] = np.clip(p_action[:, valid], -1.0, 1.0)
            u_action = 2.0 * u - 1.0
            if include_angle:
                amin = np.asarray(env.Pi_min, dtype=float)[1:]
                amax = np.asarray(env.Pi_max, dtype=float)[1:]
                aden = amax - amin
                angle_action = np.zeros_like(angle)
                valid_angle = aden > 1e-12
                angle_action[:, valid_angle] = (
                    2.0 * (angle[:, valid_angle] - amin[valid_angle])
                    / aden[valid_angle]
                    - 1.0
                )
                angle_action[:, valid_angle] = np.clip(angle_action[:, valid_angle], -1.0, 1.0)
            else:
                angle_action = angle
        else:
            u_action, p_action, angle_action = u, power, angle
        return np.concatenate((u_action, p_action, angle_action), axis=1).astype(np.float32)

    def solve(self) -> MILPOracleResult:
        snapshot, demand, price = self._capture_snapshot()
        native_env = copy.copy(self.env)
        native_env.T = snapshot.horizon
        native_env.deterministic_demand = demand.copy()
        model = _native_uc_module().create_model(native_env)
        surplus_charge = float(snapshot.data["surplus_charge"])
        problem_class = self._replace_cost_equalities_with_objective(
            model, price, surplus_charge
        )

        opt = self.solver
        if problem_class == "MIQP" and isinstance(opt, str) and opt.lower() in {"gurobi", "gurobi_direct", "gurobi_persistent"}:
            opt_solver = pyo.SolverFactory(opt)
            # Permit global spatial branch-and-bound when the supplied
            # quadratic objective is nonconvex; convex MIQP remains MIQP.
            opt_solver.options["NonConvex"] = 2
            opt = opt_solver
        results = solve_to_global_optimality(
            model, opt, tee=self.tee, problem_class=f"UC {problem_class}"
        )
        value = objective_value(model)
        reward = self._score_reward(model, price, surplus_charge)
        predicted_surplus_charge = surplus_charge * sum(
            max(float(pyo.value(model.s_neg[t, n])), 0.0)
            for t in model.T_set for n in model.buses
        )
        if not np.isclose(reward, -value, rtol=1e-7, atol=1e-5):
            raise MILPOracleError(
                f"UC objective/reward mismatch: objective={value}, reward={reward}."
            )
        plan = self._action_plan(self.env, model)
        action = self._validate_action(plan[0])
        result = MILPOracleResult(
            family=self.family,
            action=action,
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
            objective_metric="operating_cost",
            safety_budget=0.0,
            metrics={
                "periods_solved": snapshot.horizon,
                "predicted_reward": reward,
                "predicted_surplus_charge": predicted_surplus_charge,
                "predicted_cost": 0.0,
                "predicted_reward_independently_scored": True,
                "uses_forecasts": False,
                "quadratic_cost_coefficients": snapshot.data["quadratic_cost_coefficients"],
                "production_price_profile": snapshot.data["production_price_profile"],
                "upper_bound_reason": (
                    "The native objective and reward components agree; a formal "
                    "upper-bound certificate against every environment repair and "
                    "safety-cost path has not been established."
                ),
            },
        )
        self.last_result = result
        return result


__all__ = ["UnitCommitmentMILPAgent"]
