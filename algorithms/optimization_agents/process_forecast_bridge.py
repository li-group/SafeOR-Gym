"""Forecast-bounded callback adapters for ASU and GASU process scheduling.

The verified process MILP formulations are reused on small detached namespaces.
Those namespaces are built from public decision-time observations and static
model structure only; no simulator truth holder or future realization array is
copied into the optimization engine.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np

from ..milp_agents import ASUMILPAgent, GASUMILPAgent
from ..milp_agents.base import OracleSnapshot
from .asu_agent import ASUOptimizationAgent
from .gasu_agent import GASUOptimizationAgent


def _validate_asu_clock(env: Any) -> None:
    profile = getattr(env, "benchmark_config", None)
    period_indexed = (
        bool(getattr(env, "_benchmark_mode", False))
        and isinstance(profile, Mapping)
        and profile.get("period_hours") == 1
        and "episode_horizon" in profile
        and "forecast_horizon" in profile
    )
    if not period_indexed:
        raise ValueError(
            "ASU forecast optimization supports only the generated, "
            "period-indexed benchmark world; legacy day/hour scheduling "
            "is not supported by this bridge"
        )


def _as_numpy(value: Any, *, label: str) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    values = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"public {label} contains non-finite values")
    return values


def _asu_public_state(env: Any, observation: Any) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray]:
    """Decode ASU public prices, product-major demand, and current IV."""

    _validate_asu_clock(env)
    time_index = int(env.current_hour)
    native_horizon = int(env.T)
    configured_window = int(env.forecast_horizon)
    remaining = native_horizon - time_index
    if remaining <= 0 or configured_window <= 0:
        raise ValueError("ASU has no visible remaining forecast period")
    horizon = min(remaining, configured_window)
    products = list(env.products)
    count = len(products)

    if isinstance(observation, Mapping):
        required = ("electricity_prices", "demand", "IV")
        if any(key not in observation for key in required):
            raise ValueError("ASU observation is missing public prices, demand, or IV")
        prices = _as_numpy(observation["electricity_prices"], label="ASU prices").reshape(-1)
        demand = _as_numpy(observation["demand"], label="ASU demand")
        inventory = _as_numpy(observation["IV"], label="ASU inventory").reshape(-1)
    else:
        flat = _as_numpy(observation, label="ASU observation").reshape(-1)
        expected = configured_window + count * configured_window + count
        if flat.size != expected:
            raise ValueError(
                f"ASU observation has {flat.size} values; expected {expected}"
            )
        prices = flat[:configured_window]
        demand_start = configured_window
        demand = flat[demand_start : demand_start + count * configured_window].reshape(
            count, configured_window
        )
        inventory = flat[-count:]

    if prices.size != configured_window:
        raise ValueError("ASU public price window has the wrong length")
    if demand.shape != (count, configured_window):
        raise ValueError("ASU public demand must follow the native product-major layout")
    if inventory.shape != (count,):
        raise ValueError("ASU public IV does not match the product layout")
    return time_index, horizon, prices[:horizon].copy(), demand[:, :horizon].T.copy(), inventory.copy()


def _asu_namespace(env: Any, observation: Any) -> SimpleNamespace:
    time_index, horizon, prices, demand, inventory = _asu_public_state(env, observation)
    products = deepcopy(list(env.products))
    profile_demand = {
        product: np.concatenate((np.zeros(time_index), demand[:, index])).tolist()
        for index, product in enumerate(products)
    }
    profile_prices = np.concatenate((np.zeros(time_index), prices)).tolist()

    # ASUMILPAgent's benchmark fallback reads these synthesized public series.
    # The namespace intentionally has no exogenous_data or episode-truth fields.
    return SimpleNamespace(
        products=products,
        extreme_points_liqp=deepcopy(env.extreme_points_liqp),
        row_liqprod=int(env.row_liqprod),
        IV_u=deepcopy(env.IV_u),
        fixed_cost=deepcopy(env.fixed_cost),
        unit_prod_cost=deepcopy(env.unit_prod_cost),
        surplus_charge=float(getattr(env, "surplus_charge", 0.0)),
        _terminal_surplus_charge_enabled=(time_index + horizon >= int(env.T)),
        IV=inventory,
        action_space=deepcopy(env.action_space),
        _benchmark_mode=True,
        current_hour=time_index,
        current_day=time_index,
        T=time_index + horizon,
        benchmark_config={
            "demand_profile": profile_demand,
            "price_profile": profile_prices,
        },
    )


def _gasu_public_state(
    env: Any, observation: Any
) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decode GASU public demand/prices and observed compressor health."""

    time_index = int(env.current_day)
    native_horizon = int(env.T)
    configured_window = int(env.state_horizon)
    remaining = native_horizon - time_index
    if remaining <= 0 or configured_window <= 0:
        raise ValueError("GASU has no visible remaining forecast period")
    horizon = min(remaining, configured_window)
    compressor_count = len(env.compressors)

    if isinstance(observation, Mapping):
        required = ("demand", "electricity_price", "TLCM", "TSLM", "CDM")
        if any(key not in observation for key in required):
            raise ValueError("GASU observation is missing public forecast or health fields")
        demand = _as_numpy(observation["demand"], label="GASU demand").reshape(-1)
        prices = _as_numpy(
            observation["electricity_price"], label="GASU prices"
        ).reshape(-1)
        tlcm = _as_numpy(observation["TLCM"], label="GASU TLCM").reshape(-1)
        tslm = _as_numpy(observation["TSLM"], label="GASU TSLM").reshape(-1)
        cdm = _as_numpy(observation["CDM"], label="GASU CDM").reshape(-1)
    else:
        flat = _as_numpy(observation, label="GASU observation").reshape(-1)
        expected = 2 * configured_window + 3 * compressor_count
        if flat.size != expected:
            raise ValueError(
                f"GASU observation has {flat.size} values; expected {expected}"
            )
        demand = flat[:configured_window]
        prices = flat[configured_window : 2 * configured_window]
        health_start = 2 * configured_window
        tlcm = flat[health_start : health_start + compressor_count]
        tslm = flat[health_start + compressor_count : health_start + 2 * compressor_count]
        cdm = flat[health_start + 2 * compressor_count :]

    if demand.size != configured_window or prices.size != configured_window:
        raise ValueError("GASU public demand/price windows have the wrong length")
    if any(values.size != compressor_count for values in (tlcm, tslm, cdm)):
        raise ValueError("GASU public health state does not match compressor order")
    if np.any(cdm < 0) or np.any(cdm > 1):
        raise ValueError("GASU public CDM values must lie in [0, 1]")
    return (
        time_index,
        horizon,
        demand[:horizon].copy(),
        prices[:horizon].copy(),
        tlcm.copy(),
        tslm.copy(),
        cdm.copy(),
    )


def _gasu_namespace(env: Any, observation: Any) -> SimpleNamespace:
    (
        time_index,
        horizon,
        demand,
        prices,
        tlcm,
        tslm,
        cdm,
    ) = _gasu_public_state(env, observation)
    compressors = {}
    for compressor_id, source in env.compressors.items():
        compressors[compressor_id] = SimpleNamespace(
            capacity=deepcopy(source.capacity),
            specific_energy=deepcopy(source.specific_energy),
            mttf=deepcopy(source.mttf),
            mttr=deepcopy(source.mttr),
            mntr=deepcopy(source.mntr),
        )

    # The MILP's existing fallback slices these arrays at current_day.  Dummy
    # zeros occupy only past indices; all modeled future entries came from this
    # call's public observation.
    padded_demand = np.concatenate((np.zeros(time_index), demand))
    padded_prices = np.concatenate((np.zeros(time_index), prices))
    return SimpleNamespace(
        current_day=time_index,
        T=time_index + horizon,
        demand_array=padded_demand,
        price_array=padded_prices,
        compressors=compressors,
        state={"TLCM": tlcm, "TSLM": tslm, "CDM": cdm},
        max_purchase_quantity=deepcopy(env.max_purchase_quantity),
        external_purchase_price=deepcopy(env.external_purchase_price),
        surplus_charge=float(getattr(env, "surplus_charge", 0.0)),
        Penalty_maint_duration=deepcopy(env.Penalty_maint_duration),
        Penalty_maint_failure_time=deepcopy(env.Penalty_maint_failure_time),
        Penalty_early_maint=deepcopy(env.Penalty_early_maint),
        Penalty_ramp=deepcopy(env.Penalty_ramp),
        Penalty_demand=deepcopy(env.Penalty_demand),
        penalty_threshold=deepcopy(getattr(env, "penalty_threshold", 0.0)),
        action_space=deepcopy(env.action_space),
    )


def make_process_forecast_optimization_agent(
    family: str,
    env: Any,
    solver: Any = "gurobi",
    *,
    tee: bool = False,
) -> Any:
    """Bind an ASU/GASU optimization adapter to the current public forecast.

    ``agent.last_result.raw_result`` and ``agent.last_forecast_result`` expose
    the complete MILP result, including the bounded forecast snapshot, solver
    status, objective, plan, and independent scorer metrics.  Optimality applies
    to that bounded mathematical model, not to unrestricted realized return.
    """

    normalized = str(family).strip().lower()
    engines = {
        "asu": (ASUMILPAgent, ASUOptimizationAgent, _asu_namespace),
        "gasu": (GASUMILPAgent, GASUOptimizationAgent, _gasu_namespace),
    }
    try:
        oracle_type, optimization_type, build_namespace = engines[normalized]
    except KeyError as error:
        raise ValueError("unsupported process family; choose 'asu' or 'gasu'") from error
    physical_env = getattr(env, "legacy_env", env)
    if normalized == "asu":
        _validate_asu_clock(physical_env)

    def solve(observation: Any):
        detached = build_namespace(physical_env, observation)
        result = oracle_type(detached, solver=solver, tee=tee).solve()
        source = "public_observation_forecast_and_current_state"
        snapshot_data = {
            **dict(result.snapshot.data),
            "uses_forecasts": True,
            "uses_actual_future_timeseries": False,
            "forecast_information_source": source,
        }
        metrics = {
            **dict(result.metrics),
            "uses_forecasts": True,
            "uses_actual_future_timeseries": False,
            "forecast_information_source": source,
            "forecast_horizon": int(result.snapshot.horizon),
            "bounded_forecast_model_optimal": True,
            "universal_return_bound_certified": False,
            "upper_bound_reason": (
                "Optimality is proved only for the reported bounded public-forecast "
                "MILP; it is not a universal bound on realized episode return."
            ),
        }
        if normalized == "gasu":
            demand = np.asarray(snapshot_data["demand"], dtype=float)
            prices = np.asarray(snapshot_data["prices"], dtype=float)
            plan = np.asarray(result.plan, dtype=float)
            compressor_count = len(detached.compressors)
            demand_threshold = float(snapshot_data["penalty_threshold"])
            inside_deadband = bool(np.all(np.abs(demand) <= demand_threshold))
            # Maintenance is a separate health decision; zero supply means all
            # compressor production rates and external purchase are zero.
            zero_supply_plan = bool(
                np.all(np.abs(plan[:, compressor_count:]) <= 1e-8)
            )
            metrics.update(
                native_demand_deadband_tolerance=demand_threshold,
                all_forecast_demand_within_native_deadband=inside_deadband,
                all_idle_plan=zero_supply_plan,
                maintenance_actions_present=bool(
                    np.any(np.abs(plan[:, :compressor_count]) > 1e-8)
                ),
                native_deadband_caveat=(
                    f"The native GASU model permits supply-demand gaps up to {demand_threshold:g}. "
                    "For forecasts inside that deadband, zero production and "
                    "purchase is feasible and may be the optimal zero-cost plan; "
                    "this is a weakness of the native objective/constraint design, "
                    "not evidence of useful demand fulfillment."
                ),
            )
            metrics["all_idle_plan_is_native_optimum_under_nonnegative_prices"] = bool(
                inside_deadband and zero_supply_plan and np.all(prices >= -1e-9)
            )
        forecast_result = replace(
            result,
            snapshot=OracleSnapshot(
                family=result.snapshot.family,
                time_index=result.snapshot.time_index,
                horizon=result.snapshot.horizon,
                data=snapshot_data,
            ),
            metrics=metrics,
            upper_bound_certified=False,
        )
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


__all__ = ["make_process_forecast_optimization_agent"]
