"""Host-only compilation of native synthetic forecast windows.

This is episode setup, not a learned forecaster. Installed tool models must
publish windows at their actual decision times and are never run ahead here.
"""
from __future__ import annotations

import copy
import numpy as np

from .batched_native import _copy_metadata
from .tool_forecasting import ToolForecastAdapter, refresh_tool_forecasts
from .forecasting import ForecastModel as NativeSyntheticForecastModel


def _contains_tool(value):
    if isinstance(value, ToolForecastAdapter):
        return True
    if isinstance(value, dict):
        return any(_contains_tool(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_tool(item) for item in value)
    if callable(getattr(value, "forecast", None)):
        # UC's compatibility wrapper delegates to the same synthetic model.
        # Arbitrary learned callbacks must never receive future issue times.
        return not (
            isinstance(value, NativeSyntheticForecastModel)
            or isinstance(getattr(value, "_shared", None), NativeSyntheticForecastModel)
        )
    return False


def compile_native_forecast_trace(native, family, *, horizon, forecast_horizon, channel_names):
    """Copy native seeded synthetic windows without advancing physical state."""
    if any(_contains_tool(value) for value in vars(native).values()):
        raise ValueError("learned/custom tool forecasts require an explicit trace or current-window override; tools cannot be run at future issue times")
    shadow = copy.copy(native)
    shadow.__dict__ = _copy_metadata(vars(native))
    result = np.zeros((horizon + 1, forecast_horizon, len(channel_names)), dtype=np.float32)
    positions = {name: index for index, name in enumerate(channel_names)}
    for issue in range(horizon):
        shadow.t = issue + 1 if family == "grid_storage" else issue
        shadow.current_hour = shadow.current_day = issue
        refresh_tool_forecasts(shadow, family)
        values = result[issue]
        if family in ("rtn", "stn"):
            demand = shadow._compute_padded_future_demand().reshape(shadow.T, len(shadow.products))
            prices = shadow._compute_padded_future_utility_prices()
            for product_index, product in enumerate(shadow.products):
                size = min(forecast_horizon, len(demand))
                values[:size, positions[f"demand.{product}"]] = demand[:size, product_index]
            for utility_index, utility in enumerate(shadow.exogenous_series_layout["utility_prices"]):
                values[:, positions[f"utility_price.{utility}"]] = prices[:, utility_index]
        elif family == "supply_chain":
            for route, window in shadow.state["demand_window"].items():
                values[:, positions[f"demand.{route}"]] = window
        elif family == "gtep":
            for region in shadow.regions:
                values[:, positions[f"demand.region.{region}"]] = [shadow.state["Dem"][region, lead] for lead in range(forecast_horizon)]
        elif family == "grid_storage":
            for bus, window in shadow.state["demand_window"].items():
                values[:, positions[f"demand.bus.{bus}"]] = window
        elif family == "asu":
            values[:, positions["price"]] = shadow.state["electricity_prices"]
            for product_index, product in enumerate(shadow.products):
                values[:, positions[f"demand.{product}"]] = shadow.state["demand"][product_index]
        elif family == "gasu":
            values[:, positions["demand"]] = shadow.state["demand"]
            values[:, positions["price"]] = shadow.state["electricity_price"]
        elif family == "blending":
            for name, window in shadow.state["sources_avail"].items():
                values[:, positions[f"source.{name}"]] = [window[str(lead)] for lead in range(forecast_horizon)]
            for name, window in shadow.state["demands_avail"].items():
                values[:, positions[f"demand.{name}"]] = [window[str(lead)] for lead in range(forecast_horizon)]
        elif family == "unit_commitment":
            demand = np.asarray(shadow.D_forecast).reshape(forecast_horizon, shadow.num_bus)
            for bus in range(shadow.num_bus):
                name = "demand" if shadow.num_bus == 1 else f"demand[{bus}]"
                values[:, positions[name]] = demand[:, bus]
            if "production_price" in positions:
                values[:, positions["production_price"]] = shadow.production_price_forecast
        else:
            raise ValueError(f"unknown family {family!r}")
    return result


__all__ = ["compile_native_forecast_trace"]
