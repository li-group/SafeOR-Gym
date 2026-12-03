"""Detached, information-bounded model inputs for ordinary energy policies."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np


class CausalSnapshotError(ValueError):
    """Raised when an environment does not expose the public state a model needs."""


@dataclass(frozen=True)
class CausalSnapshot:
    """A native-model namespace containing only copied, decision-time inputs."""

    family: str
    horizon: int
    remaining: int
    model_env: SimpleNamespace


_GTEP_FIELDS = (
    "generators",
    "regions",
    "transmission_lines",
    "maxgen",
    "gencap",
    "tlcap",
    "installcost",
    "surplus_charge",
)

_GRID_FIELDS = (
    "Generators",
    "Buses",
    "TransmissionLines",
    "DeEnergizedLines",
    "BusGeneratorLink",
    "GeneratorsAtBus",
    "LinesToN",
    "LinesFromN",
    "LineSusceptance",
    "LinePowerFlowLimit",
    "LineUpperVoltageAngle",
    "LineLowerVoltageAngle",
    "GeneratorUpperLimit",
    "GeneratorLowerLimit",
    "BatteryLowLimit",
    "BatteryUpLimit",
    "LowerBatteryChargeRate",
    "UpperBatteryChargeRate",
    "LowerBatteryDischargeRate",
    "UpperBatteryDischargeRate",
    "ChargeEfficiency",
    "CarryOverRate",
    "PolynomialDegree",
    "GeneratorCost",
    "Kls",
    "Kslack",
    "smax",
    "amin",
    "amax",
    "surplus_charge",
)

_UC_FIELDS = (
    "num_gen",
    "num_bus",
    "num_line",
    "gen_bus",
    "bus_gen",
    "line_bus",
    "B",
    "F_max",
    "F_min",
    "Pi_max",
    "Pi_min",
    "P_max",
    "P_min",
    "a",
    "b",
    "c",
    "UT",
    "DT",
    "RU",
    "RD",
    "SU",
    "SD",
    "hot_cost",
    "cold_cost",
    "cold_hrs",
    "C_SD",
    "C_LS",
    "C_RP",
    "R",
    "scale_action",
    "surplus_charge",
)

_BLENDING_FIELDS = (
    "MAXFLOW",
    "alpha",
    "beta",
    "sigma",
    "sigma_ub",
    "sigma_lb",
    "s_inv_ub",
    "d_inv_ub",
    "betaT_d",
    "betaT_s",
    "b_inv_ub",
    "s_inv_lb",
    "d_inv_lb",
    "b_inv_lb",
    "properties",
    "action_sample",
    "connections",
)


def _public_state(env: Any) -> Mapping[str, Any]:
    state = getattr(env, "state", None)
    if isinstance(state, Mapping):
        return state
    getter = getattr(env, "_get_state", None)
    if callable(getter):
        try:
            state = getter(mode="dict")
        except (TypeError, ValueError, KeyError) as error:
            raise CausalSnapshotError("could not read the environment's public state") from error
        if isinstance(state, Mapping):
            return state
    raise CausalSnapshotError("the environment does not expose a public state mapping")


def _copy_fields(env: Any, names: tuple[str, ...]) -> dict[str, Any]:
    copied = {}
    for name in names:
        if not hasattr(env, name):
            raise CausalSnapshotError(f"environment is missing required model input {name!r}")
        copied[name] = deepcopy(getattr(env, name))
    return copied


def _planning_horizon(total: Any, current: Any, configured: Any, *, one_based: bool = False):
    total_steps = max(int(total), 0)
    current_step = int(current) - int(one_based)
    remaining = max(total_steps - current_step, 0)
    configured_steps = max(int(configured), 0)
    return min(configured_steps, remaining), remaining


def _window_value(window: Any, key: Any, offset: int, *, label: str) -> float:
    try:
        value = window[key]
        if isinstance(value, Mapping):
            value = value[str(offset)] if str(offset) in value else value[offset]
        elif np.isscalar(value):
            if offset != 0:
                raise IndexError(offset)
        else:
            value = value[offset]
        return float(value)
    except (KeyError, IndexError, TypeError, ValueError) as error:
        raise CausalSnapshotError(
            f"public forecast window is missing {label} at offset {offset}"
        ) from error


def _array_window(values: Any, horizon: int, *, label: str, columns: int | None = None):
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2 or array.shape[0] < horizon:
        raise CausalSnapshotError(f"public {label} forecast is shorter than the planning horizon")
    if columns is not None and array.shape[1] != columns:
        raise CausalSnapshotError(
            f"public {label} forecast has {array.shape[1]} columns; expected {columns}"
        )
    return array[:horizon].copy()


def make_gtep_snapshot(env: Any) -> CausalSnapshot:
    """Copy static expansion data, current assets, and the observed demand window."""

    state = _public_state(env)
    try:
        demand_window = state["Dem"]
        installed_generators = state["num_gen"]
        installed_lines = state["num_tl"]
    except KeyError as error:
        raise CausalSnapshotError("GTEP public state is missing demand or installed assets") from error
    horizon, remaining = _planning_horizon(env.T, env.t, env.window_len)
    if horizon < 1:
        raise CausalSnapshotError("GTEP has no remaining decision period")

    demand = {
        region: {
            str(period + 1): _window_value(
                demand_window, (region, period), 0, label=f"demand[{region}]"
            )
            for period in range(horizon)
        }
        for region in env.regions
    }
    parameters = _copy_fields(env, _GTEP_FIELDS)
    parameters.update(
        T=horizon,
        window_len=horizon,
        demand=demand,
        initial_num_gen=deepcopy(installed_generators),
        initial_num_tl=deepcopy(installed_lines),
    )
    return CausalSnapshot("gtep", horizon, remaining, SimpleNamespace(**parameters))


def make_grid_storage_snapshot(env: Any) -> CausalSnapshot:
    """Copy network data, live SOC, and only the demand window in public state."""

    state = _public_state(env)
    try:
        demand_window = state["demand_window"]
        soc = state["soc"]
    except KeyError as error:
        raise CausalSnapshotError("grid-storage public state is missing demand or SOC") from error
    total = getattr(env, "time_periods", getattr(env, "T", None))
    configured = getattr(env, "DemandForecastHorizon", getattr(env, "k", None))
    if total is None or configured is None:
        raise CausalSnapshotError("grid-storage environment is missing its horizon settings")
    horizon, remaining = _planning_horizon(total, env.t, configured, one_based=True)
    if horizon < 1:
        raise CausalSnapshotError("grid storage has no remaining decision period")

    buses = list(env.Buses)
    demand = {
        (bus, period + 1): _window_value(
            demand_window, bus, period, label=f"demand[{bus}]"
        )
        for bus in buses
        for period in range(horizon)
    }
    parameters = _copy_fields(env, _GRID_FIELDS)
    parameters.update(
        G=len(env.Generators),
        N=len(buses),
        T=horizon,
        time_periods=horizon,
        DemandForecastHorizon=horizon,
        PowerDemandAtBus=demand,
        BatteryInitialCharge={
            bus: float(soc[bus]) * float(env.BatteryUpLimit[bus]) for bus in buses
        },
    )
    return CausalSnapshot("grid_storage", horizon, remaining, SimpleNamespace(**parameters))


def make_unit_commitment_snapshot(env: Any) -> CausalSnapshot:
    """Copy current UC commitment/output history and the bounded forecast windows."""

    state = _public_state(env)
    demand_forecast = state.get("D_forecast", getattr(env, "D_forecast", None))
    if demand_forecast is None:
        raise CausalSnapshotError("unit-commitment public state is missing its demand forecast")
    horizon, remaining = _planning_horizon(env.T, env.t, env.forecast_length)
    if horizon < 1:
        raise CausalSnapshotError("unit commitment has no remaining decision period")

    fields = _copy_fields(env, _UC_FIELDS)
    demand = _array_window(
        demand_forecast, horizon, label="demand", columns=int(env.num_bus)
    )
    # The model's initial-condition parameters must follow the live state. The
    # rolling u_seq is the public up/down-time history; u0_seq is reset-only.
    history = getattr(env, "u_seq", None)
    if history is None:
        if int(env.t) != 0 or not hasattr(env, "u0_seq"):
            raise CausalSnapshotError("unit commitment is missing its live commitment history")
        history = env.u0_seq
    if not all(hasattr(env, name) for name in ("u", "p", "pi")):
        raise CausalSnapshotError("unit commitment is missing live commitment, power, or angle state")
    parameters = {
        **fields,
        "T": horizon,
        "deterministic_demand": demand,
        "u0_seq": deepcopy(history),
        "u0": deepcopy(env.u),
        "p0": deepcopy(env.p),
        "pi0": deepcopy(env.pi),
    }
    price_forecast = state.get(
        "production_price_forecast", getattr(env, "production_price_forecast", None)
    )
    if price_forecast is not None:
        parameters["production_price_forecast"] = _array_window(
            price_forecast, horizon, label="production-price"
        ).reshape(-1)
    return CausalSnapshot("unit_commitment", horizon, remaining, SimpleNamespace(**parameters))


def make_blending_snapshot(env: Any) -> CausalSnapshot:
    """Copy live inventories and quality plus bounded public availability windows."""

    state = _public_state(env)
    try:
        source_window = state["sources_avail"]
        demand_window = state["demands_avail"]
        source_inventory = state["sources"]
        blend_inventory = state["blenders"]
        demand_inventory = state["demands"]
        blend_quality = state["properties"]
    except KeyError as error:
        raise CausalSnapshotError(
            "blending public state is missing availability, inventory, or quality"
        ) from error
    horizon, remaining = _planning_horizon(env.T, env.t, env.window_len)
    if horizon < 1:
        raise CausalSnapshotError("blending has no remaining decision period")

    sources = list(env.sources)
    demands = list(env.demands)
    tau = {
        source: {
            str(period): _window_value(
                source_window, source, period, label=f"source availability[{source}]"
            )
            for period in range(horizon)
        }
        for source in sources
    }
    delta = {
        demand: {
            str(period): _window_value(
                demand_window, demand, period, label=f"demand availability[{demand}]"
            )
            for period in range(horizon)
        }
        for demand in demands
    }
    parameters = _copy_fields(env, _BLENDING_FIELDS)
    parameters.update(
        T=horizon,
        window_len=horizon,
        tau0=tau,
        delta0=delta,
        initial_source_inventory=deepcopy(source_inventory),
        initial_blend_inventory=deepcopy(blend_inventory),
        initial_demand_inventory=deepcopy(demand_inventory),
        initial_blend_quality=deepcopy(blend_quality),
    )
    return CausalSnapshot("blending", horizon, remaining, SimpleNamespace(**parameters))


def make_causal_energy_snapshot(family: str, env: Any) -> CausalSnapshot:
    """Create the explicitly allowlisted snapshot for an energy model family."""

    builders = {
        "gtep": make_gtep_snapshot,
        "grid_storage": make_grid_storage_snapshot,
        "unit_commitment": make_unit_commitment_snapshot,
    }
    try:
        builder = builders[family]
    except KeyError as error:
        raise ValueError(f"unsupported causal energy family: {family!r}") from error
    return builder(env)


__all__ = [
    "CausalSnapshot",
    "CausalSnapshotError",
    "make_blending_snapshot",
    "make_causal_energy_snapshot",
    "make_gtep_snapshot",
    "make_grid_storage_snapshot",
    "make_unit_commitment_snapshot",
]
