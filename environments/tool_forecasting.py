"""Causal adapters between native forecast models and forecast tools.

The native environments retain their existing ``forecast`` interfaces.  This
module replaces only their model backends and builds requests from the prefix
available at each issue time.  Forecast services receive a ``ForecastRequest``
and never receive an environment or an episode array.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import sys

import numpy as np

from .forecast_tools import ForecastRequest, ForecastService
from .forecasting import ForecastModel as SharedForecastModel


class ToolForecastAdapter:
    """ForecastModel-compatible adapter with a strict issue-time boundary."""

    def __init__(
        self,
        model_name: str,
        service: "ForecastService",
        *,
        allowed_issue_time: int,
        native_model: Any = None,
        config: Any = None,
        channel_prefix: str = "series",
    ) -> None:
        self.model_name = str(model_name)
        self.service = service
        self.allowed_issue_time = int(allowed_issue_time)
        self.native_model = native_model
        self.config = config
        self.channel_prefix = str(channel_prefix)
        self.clip_min = getattr(config, "clip_min", None)
        self.seed = None
        self.last_request: ForecastRequest | None = None
        self._cache: dict[tuple[Any, ...], np.ndarray] = {}

    def reset(self, seed: Any = None) -> None:
        """Match the native model reset method and clear episode requests."""

        self.seed = seed
        self.last_request = None
        self._cache.clear()

    def forecast(
        self,
        realized: Any,
        *,
        start: int,
        horizon: int,
    ) -> np.ndarray:
        """Return a ``(horizon, channels)`` tool window in native input shape.

        ``realized`` is accepted only for compatibility with native models.
        It is sliced before request construction, and only the copied prefix is
        passed to the service.
        """

        issue_time = int(start)
        output_horizon = int(horizon)
        if issue_time != self.allowed_issue_time:
            raise RuntimeError(
                "forecast adapter may only serve its current allowed issue time "
                f"{self.allowed_issue_time}; received {issue_time}"
            )
        if issue_time < 0 or output_horizon < 0:
            raise ValueError("start and horizon must be non-negative")

        values = np.asarray(realized)
        if values.ndim == 0:
            values = values.reshape(1)
        if values.shape[0] == 0 or issue_time >= values.shape[0]:
            raise IndexError("forecast issue time has no observed current value")
        original_tail_shape = values.shape[1:]
        history_all = values.reshape(values.shape[0], -1)
        history = np.asarray(history_all[: issue_time + 1], dtype=float).copy()
        if output_horizon == 0:
            return np.empty((0, *original_tail_shape), dtype=float)

        channel_names = tuple(
            self._channel_name(index, history.shape[1])
            for index in range(history.shape[1])
        )
        cache_key = (
            issue_time,
            output_horizon,
            history.shape,
            history.tobytes(),
            channel_names,
        )
        cached = self._cache.get(cache_key)
        if cached is not None:
            window = cached.copy()
        else:
            request = ForecastRequest(
                history=history.copy(),
                issue_time=issue_time,
                horizon=output_horizon,
                history_times=tuple(range(issue_time - history.shape[0] + 1, issue_time + 1)),
                channel_names=channel_names,
            )
            self.last_request = request
            result = self.service.forecast(self.model_name, request)
            window = np.asarray(result.window, dtype=float)
            window = window.copy()
            # The current/exact slot is supplied by the native realization.
            window[0] = history[-1]
            # Honor only the old native model's explicit clipping setting.
            if self.clip_min is not None and output_horizon > 1:
                window[1:] = np.maximum(window[1:], self.clip_min)
            self._cache[cache_key] = window.copy()

        shaped = window.reshape((output_horizon, *original_tail_shape))
        if not original_tail_shape:
            return shaped.reshape(output_horizon)
        return shaped

    def _channel_name(self, index: int, count: int) -> str:
        if count == 1:
            return self.channel_prefix
        return f"{self.channel_prefix}[{index}]"


def available_model_names(service: "ForecastService") -> tuple[str, ...]:
    """Normalize the service's public model catalog for factory validation."""

    available = service.available_models()
    if isinstance(available, Mapping):
        values = available.keys()
    else:
        values = available
    names = []
    for value in values:
        name = getattr(value, "name", value)
        names.append(str(name))
    return tuple(names)


def _is_shared_forecast_model(value: Any) -> bool:
    """Recognize the shared model and UC's dynamically loaded copy of it."""

    return isinstance(value, SharedForecastModel) or (
        value.__class__.__name__ == "ForecastModel"
        and hasattr(value, "config")
        and callable(getattr(value, "forecast", None))
        and callable(getattr(value, "reset", None))
    )


def _transform_model_tree(env: Any, transform: Any) -> None:
    """Apply a leaf transform through model dictionaries/lists and ``_shared``."""

    visited_containers: set[int] = set()

    def walk(value: Any, path: str) -> Any:
        if isinstance(value, dict):
            if id(value) in visited_containers:
                return value
            visited_containers.add(id(value))
            for key, child in tuple(value.items()):
                replacement = walk(child, f"{path}.{key}")
                if replacement is not child:
                    value[key] = replacement
            return value
        if isinstance(value, list):
            if id(value) in visited_containers:
                return value
            visited_containers.add(id(value))
            for index, child in enumerate(value):
                replacement = walk(child, f"{path}[{index}]")
                if replacement is not child:
                    value[index] = replacement
            return value
        shared = getattr(value, "_shared", None)
        if shared is not None:
            replacement = walk(shared, f"{path}._shared")
            if replacement is not shared:
                value._shared = replacement
            return value
        return transform(value, path)

    for name, value in tuple(vars(env).items()):
        replacement = walk(value, name)
        if replacement is not value:
            setattr(env, name, replacement)


def install_tool_forecasts(
    env: Any,
    model_name: str,
    service: "ForecastService",
    *,
    allowed_issue_time: int,
    reset_context: bool,
) -> list[ToolForecastAdapter]:
    """Replace native model attributes throughout the reset model tree.

    The legacy UC wrapper keeps its public ``ForecastModel`` object; only its
    shared backend is replaced, preserving ``forecast(issue_time=...)`` and
    the native output shape.
    """

    replacements: dict[int, ToolForecastAdapter] = {}
    adapters: list[ToolForecastAdapter] = []
    seen_adapter_ids: set[int] = set()

    def record(adapter: ToolForecastAdapter) -> ToolForecastAdapter:
        if id(adapter) not in seen_adapter_ids:
            seen_adapter_ids.add(id(adapter))
            adapters.append(adapter)
            if reset_context:
                adapter.reset()
        return adapter

    def replace(value: Any, path: str) -> Any:
        if isinstance(value, ToolForecastAdapter):
            return record(value)
        if _is_shared_forecast_model(value):
            existing = replacements.get(id(value))
            if existing is not None:
                return existing
            adapter = ToolForecastAdapter(
                model_name,
                service,
                allowed_issue_time=allowed_issue_time,
                native_model=value,
                config=value.config,
                channel_prefix=path,
            )
            replacements[id(value)] = adapter
            return record(adapter)
        return value

    _transform_model_tree(env, replace)
    return adapters


def restore_native_forecasts(env: Any) -> None:
    """Restore original backends before the legacy environment can call them.

    Several native reset/step implementations eagerly build forecasts for
    multiple issue times. Adapters therefore exist only between a native
    transition and the wrapper's current-time refresh.
    """

    def restore(value: Any, _path: str) -> Any:
        if isinstance(value, ToolForecastAdapter):
            if value.native_model is None:
                raise RuntimeError("forecast adapter has no native backend to restore")
            return value.native_model
        return value

    _transform_model_tree(env, restore)


def current_issue_time(env: Any, family: str) -> int:
    """Return the exact issue index used by this family's native refresh."""

    family = family.lower()
    if family == "gtep":
        return min(int(env.t), max(int(env.T) - 1, 0))
    if family == "grid_storage":
        return max(0, int(env.t) - 1)
    if family == "gasu":
        return int(env.current_day)
    if family in {"supply_chain", "blending", "rtn", "stn", "unit_commitment"}:
        return int(env.t)
    if family == "asu":
        return int(env.current_hour)
    raise ValueError(f"unsupported forecast-tool environment family: {family!r}")


def _as_history_matrix(values: Any) -> np.ndarray:
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim == 0:
        matrix = matrix.reshape(1, 1)
    elif matrix.ndim == 1:
        matrix = matrix[:, None]
    return matrix.reshape(matrix.shape[0], -1)


def public_forecast_request(env: Any, family: str) -> ForecastRequest:
    """Build a provider context from public realized prefixes, never futures."""

    family = family.lower()
    issue_time = current_issue_time(env, family)
    profiles: list[tuple[str, Any, tuple[str, ...] | None]] = []

    def add(
        name: str,
        values: Any,
        channel_names: tuple[str, ...] | None = None,
    ) -> None:
        if values is not None:
            profiles.append((str(name), values, channel_names))

    def add_mapping(prefix: str, values: Any) -> None:
        if isinstance(values, Mapping):
            for name, series in values.items():
                add(f"{prefix}.{name}", series)
        elif values is not None:
            add(prefix, values)

    if family in {"gtep", "grid_storage"}:
        if family == "gtep":
            entities = tuple(str(name) for name in getattr(env, "regions", ()))
            prefix = "demand.region"
        else:
            entities = tuple(str(name) for name in getattr(env, "Buses", ()))
            prefix = "demand.bus"
        add(
            "demand",
            getattr(env, "actual_truth", None),
            tuple(f"{prefix}.{name}" for name in entities) or None,
        )
    elif family == "gasu":
        add("demand", getattr(env, "_episode_demand_profile", None))
        add("price", getattr(env, "_episode_price_profile", None))
    elif family == "supply_chain":
        add_mapping("demand", getattr(env, "demand", None))
    elif family == "blending":
        add_mapping("source", getattr(env, "_episode_supply_profiles", None))
        add_mapping("demand", getattr(env, "_episode_demand_profiles", None))
    elif family == "asu":
        add("price", getattr(env, "_benchmark_prices", None))
        add_mapping("demand", getattr(env, "_benchmark_demand", None))
    elif family in {"rtn", "stn"}:
        add_mapping("demand", getattr(env, "demand", None))
        exogenous = getattr(env, "exogenous_data", None)
        series = getattr(exogenous, "series", {})
        utilities = series.get("utility_prices") if isinstance(series, Mapping) else None
        utility_names = tuple(
            str(name)
            for name in getattr(env, "exogenous_series_layout", {}).get(
                "utility_prices", ()
            )
        )
        add(
            "utility_prices",
            utilities,
            tuple(f"utility_price.{name}" for name in utility_names) or None,
        )
    elif family == "unit_commitment":
        actual = getattr(env, "actual_truth", None)
        if actual is None:
            actual = getattr(env, "deterministic_demand", None)
        add("demand", actual)
        add("production_price", getattr(env, "production_price_profile", None))

    matrices: list[np.ndarray] = []
    names: list[str] = []
    for name, values, supplied_names in profiles:
        try:
            matrix = _as_history_matrix(values)
        except (TypeError, ValueError):
            continue
        if matrix.shape[0] <= issue_time:
            continue
        matrices.append(matrix[: issue_time + 1])
        if supplied_names is not None and len(supplied_names) == matrix.shape[1]:
            names.extend(supplied_names)
        else:
            names.extend(
                [name]
                if matrix.shape[1] == 1
                else [f"{name}[{i}]" for i in range(matrix.shape[1])]
            )
    if not matrices:
        raise RuntimeError(f"no public realized history is available for {family}")

    history_length = min(matrix.shape[0] for matrix in matrices)
    aligned = [matrix[-history_length:] for matrix in matrices]
    history = np.concatenate(aligned, axis=1)
    history_times = tuple(range(issue_time - history_length + 1, issue_time + 1))
    horizon_names = {
        "gtep": "window_len",
        "grid_storage": "DemandForecastHorizon",
        "gasu": "state_horizon",
        "supply_chain": "lookahead_horizon",
        "blending": "window_len",
        "asu": "forecast_horizon",
        "rtn": "forecast_horizon",
        "stn": "forecast_horizon",
        "unit_commitment": "forecast_length",
    }
    horizon = max(1, int(getattr(env, horizon_names[family], 1)))
    return ForecastRequest(
        history=history,
        issue_time=issue_time,
        horizon=horizon,
        history_times=history_times,
        channel_names=tuple(names),
    )


def _module(env: Any) -> Any:
    return sys.modules.get(env.__class__.__module__)


def _flatten_state(env: Any) -> np.ndarray:
    module = _module(env)
    flatten = getattr(module, "flatten_and_track_mappings", None)
    if flatten is None:
        raise AttributeError("native environment has no state flattener")
    flat, mapping = flatten(env.state)
    env.flatt_state = flat
    if hasattr(env, "mapping_obs"):
        env.mapping_obs = mapping
    return flat


def _encoded_state(env: Any, function_name: str, *args: Any) -> np.ndarray:
    module = _module(env)
    encode = getattr(module, function_name, None)
    if encode is None:
        raise AttributeError(f"native environment has no {function_name} encoder")
    env.flatt_state = encode(env.state, *args)
    return env.flatt_state


def _forecast(model: Any, series: Any, start: int, horizon: int) -> np.ndarray:
    return np.asarray(model.forecast(series, start=start, horizon=horizon))


def refresh_tool_forecasts(env: Any, family: str) -> Any:
    """Refresh only the current issue-time forecast and native observation."""

    family = family.lower()
    if family == "gtep":
        env.update_demand()
        return _flatten_state(env)

    if family == "grid_storage":
        env._build_state_dict()
        return env._get_state()

    if family == "gasu":
        if not getattr(env, "_benchmark_mode", False):
            raise ValueError("GASU tool forecasts require its native benchmark models")
        start = int(env.current_day)
        horizon = int(env.state_horizon)
        cache = env._benchmark_forecast_cache
        cache[("demand", start)] = _forecast(
            env.forecast_models["demand"], env._episode_demand_profile, start, horizon
        ).astype(np.float32)
        cache[("price", start)] = _forecast(
            env.forecast_models["price"], env._episode_price_profile, start, horizon
        ).astype(np.float32)
        env.update_information_state()
        return _encoded_state(
            env,
            "encode_observation_util",
            ["demand", "electricity_price", "TLCM", "TSLM", "CDM"],
        )

    if family == "supply_chain":
        env._forecast_cache.pop(int(env.t), None)
        env._refresh_demand_window()
        return env._get_state()

    if family == "blending":
        if not getattr(env, "_benchmark_mode", False):
            raise ValueError("blending tool forecasts require native benchmark models")
        start = int(env.t)
        horizon = int(env.window_len)
        cache = env._benchmark_forecast_cache
        for source, model in env.forecast_models["source"].items():
            cache[("source", source, start)] = _forecast(
                model, env._episode_supply_profiles[source], start, horizon
            ).astype(np.float32)
        for demand, model in env.forecast_models["demand"].items():
            cache[("demand", demand, start)] = _forecast(
                model, env._episode_demand_profiles[demand], start, horizon
            ).astype(np.float32)
        env._update_forecast_schedule()
        return _flatten_state(env)

    if family == "asu":
        if not getattr(env, "_benchmark_mode", False):
            raise ValueError("ASU tool forecasts require its native benchmark models")
        start = int(env.current_hour)
        horizon = int(env.forecast_horizon)
        cache = env._benchmark_forecast_cache
        cache[("price", start)] = _forecast(
            env.forecast_models["price"], env._benchmark_prices, start, horizon
        ).astype(np.float32)
        for index, product in enumerate(env.products):
            cache[(product, start)] = _forecast(
                env.forecast_models["demand"][index],
                env._benchmark_demand[product],
                start,
                horizon,
            ).astype(np.float32)
        env._update_benchmark_forecast()
        return _encoded_state(env, "encode_observation")

    if family in {"rtn", "stn"}:
        env._forecast_cache.pop(int(env.t), None)
        env._utility_forecast_cache.pop(int(env.t), None)
        return env._update_state()

    if family == "unit_commitment":
        env.D_forecast = env._forecast_demand()
        if getattr(env, "price_forecast_model", None) is not None:
            env.production_price_forecast = env._forecast_production_price()
        return env._get_state()

    raise ValueError(f"unsupported forecast-tool environment family: {family!r}")


def mask_terminal_forecasts(env: Any, family: str) -> Any:
    """Remove forecast padding from a terminal observation without tool calls."""

    family = family.lower()
    if family == "gtep":
        for key in tuple(env.state.get("Dem", {})):
            env.state["Dem"][key] = 0.0
        return _flatten_state(env)
    if family == "grid_storage":
        for window in env.state.get("demand_window", {}).values():
            window[:] = [0.0] * len(window)
        env.demand_forecast = np.zeros_like(env.demand_forecast)
        return env._get_state()
    if family == "gasu":
        env.state["demand"] = np.zeros_like(env.state["demand"])
        env.state["electricity_price"] = np.zeros_like(env.state["electricity_price"])
        env.state_demand = env.state["demand"]
        env.state_price = env.state["electricity_price"]
        return _encoded_state(
            env,
            "encode_observation_util",
            ["demand", "electricity_price", "TLCM", "TSLM", "CDM"],
        )
    if family == "supply_chain":
        for route, window in env.state.get("demand_window", {}).items():
            env.state["demand_window"][route] = [0.0] * len(window)
        return env._get_state()
    if family == "blending":
        for group in ("sources_avail", "demands_avail"):
            for values in env.state.get(group, {}).values():
                for key in tuple(values):
                    values[key] = 0.0
        return _flatten_state(env)
    if family == "asu":
        env.state["electricity_prices"] = np.zeros_like(env.state["electricity_prices"])
        env.state["demand"] = np.zeros_like(env.state["demand"])
        env.electricity_prices = env.state["electricity_prices"]
        env.demand = env.state["demand"]
        env.demand_today = np.zeros_like(env.demand_today)
        return _encoded_state(env, "encode_observation")
    if family in {"rtn", "stn"}:
        return env._update_state()
    if family == "unit_commitment":
        env.D_forecast = np.zeros_like(env.D_forecast)
        if getattr(env, "production_price_forecast", None) is not None:
            env.production_price_forecast = np.zeros_like(env.production_price_forecast)
        return env._get_state()
    raise ValueError(f"unsupported forecast-tool environment family: {family!r}")


__all__ = [
    "ToolForecastAdapter",
    "available_model_names",
    "current_issue_time",
    "install_tool_forecasts",
    "mask_terminal_forecasts",
    "public_forecast_request",
    "restore_native_forecasts",
    "refresh_tool_forecasts",
]
