"""Solver-free process visualizations for the SafeOR-Gym environments.

The environments in this repository expose three different state shapes.  This
module keeps the plotting boundary deliberately small and permissive: each
renderer accepts a live environment, a state mapping, a sequence of state
records, or a trace mapping with ``states``/``actions`` (and the common
``transitions``/``trace`` spellings).  A transition record may contain a state
under ``state``, ``dict_state``, ``observation`` or ``info['dict_state']``.

The functions only read their input.  They do not import an environment class,
instantiate an optimizer, or call :func:`matplotlib.pyplot.show`.  Each returns
``(figure, axes)``; ``axes`` is a one-dimensional NumPy array of Matplotlib
``Axes`` objects so callers can further annotate or save the figure.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import numpy as np


__all__ = [
    "plot_asu",
    "render_asu",
    "plot_gasu",
    "render_gasu",
    "plot_blending",
    "render_blending",
    "plot_blend",
    "render_blend",
    "render_process",
]


_MISSING = object()


def _lookup(obj: Any, *names: str, default: Any = None) -> Any:
    """Look up the first matching key or attribute, tolerating case changes."""

    if obj is None:
        return default
    for name in names:
        if isinstance(obj, Mapping):
            if name in obj:
                return obj[name]
            folded = name.casefold()
            for key, value in obj.items():
                if str(key).casefold() == folded:
                    return value
        else:
            try:
                return getattr(obj, name)
            except AttributeError:
                continue
    return default


def _is_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))


def _to_array(value: Any, *, dtype: Any = float) -> Optional[np.ndarray]:
    """Convert NumPy-like and torch-like values without importing torch."""

    if value is None:
        return None
    try:
        detach = getattr(value, "detach", None)
        if callable(detach):
            value = detach()
        cpu = getattr(value, "cpu", None)
        if callable(cpu):
            value = cpu()
        numpy_method = getattr(value, "numpy", None)
        if callable(numpy_method):
            value = numpy_method()
        return np.asarray(value, dtype=dtype)
    except (TypeError, ValueError):
        return None


def _series(value: Any) -> np.ndarray:
    """Return a one-dimensional numeric series, including scalar values."""

    if isinstance(value, Mapping):
        items = _sorted_items(value)
        value = [item[1] for item in items]
    array = _to_array(value)
    if array is None:
        return np.empty(0, dtype=float)
    return np.asarray(array, dtype=float).reshape(-1)


def _sorted_items(value: Mapping[Any, Any]) -> List[Tuple[Any, Any]]:
    """Sort numeric-looking keys numerically and leave other keys lexical."""

    def key(item: Tuple[Any, Any]) -> Tuple[int, Any]:
        raw = item[0]
        try:
            return (0, float(raw))
        except (TypeError, ValueError):
            return (1, str(raw))

    return sorted(value.items(), key=key)


def _state_from_record(record: Any) -> Any:
    """Extract a human-readable state from a common transition-record shape."""

    if record is None:
        return {}
    if isinstance(record, Mapping):
        for name in ("dict_state", "state", "observation"):
            candidate = _lookup(record, name, default=_MISSING)
            if candidate is not _MISSING and candidate is not None:
                return candidate
        info = _lookup(record, "info", default=None)
        candidate = _lookup(info, "dict_state", "state", default=_MISSING)
        if candidate is not _MISSING:
            return candidate
        return record
    state_attr = _lookup(record, "state", default=_MISSING)
    if state_attr is not _MISSING:
        return state_attr
    if _is_sequence(record):
        # A recorded transition is commonly (state, action, reward, ...).
        for candidate in record:
            if isinstance(candidate, Mapping):
                nested = _state_from_record(candidate)
                if nested is not candidate or any(
                    name in candidate for name in ("state", "dict_state", "observation")
                ):
                    return nested
        if record:
            return record[0]
    return record


def _action_from_record(record: Any) -> Any:
    if isinstance(record, Mapping):
        action = _lookup(record, "action", "raw_action", default=_MISSING)
        if action is not _MISSING:
            return action
        info = _lookup(record, "info", default=None)
        action = _lookup(info, "action", "raw_action", default=_MISSING)
        return None if action is _MISSING else action
    if _is_sequence(record) and len(record) > 1:
        return record[1]
    return None


def _records(data: Any) -> Tuple[List[Any], List[Any], Any]:
    """Normalize an environment/state/trace into states, actions, metadata."""

    metadata = data
    if data is None:
        raise TypeError("A state, environment, or transition trace is required")

    if not isinstance(data, Mapping) and _lookup(data, "state", default=_MISSING) is not _MISSING:
        return [_lookup(data, "state")], [None], data

    if isinstance(data, Mapping):
        environment = _lookup(data, "env", "environment", default=None)
        if environment is not None:
            metadata = environment

        trace = _lookup(data, "transitions", "trace", "records", default=_MISSING)
        if trace is not _MISSING and _is_sequence(trace):
            return (
                [_state_from_record(record) for record in trace],
                [_action_from_record(record) for record in trace],
                metadata,
            )

        states = _lookup(data, "states", "state_trace", "observations", default=_MISSING)
        if states is not _MISSING and _is_sequence(states):
            actions = _lookup(data, "actions", "action_trace", default=None)
            action_list = list(actions) if _is_sequence(actions) else []
            return (
                [_state_from_record(state) for state in states],
                [action_list[i] if i < len(action_list) else None for i in range(len(states))],
                metadata,
            )

        # A single state mapping may also carry one action.
        if _lookup(data, "state", default=_MISSING) is not _MISSING:
            return [_state_from_record(data)], [_action_from_record(data)], metadata
        return [data], [_action_from_record(data)], metadata

    if _is_sequence(data):
        records = list(data)
        return (
            [_state_from_record(record) for record in records],
            [_action_from_record(record) for record in records],
            metadata,
        )

    raise TypeError(
        "Expected an environment/state mapping or a sequence of transition records"
    )


def _environment(data: Any, metadata: Any) -> Any:
    if metadata is not data:
        return metadata
    if not isinstance(data, Mapping):
        return data
    return _lookup(data, "env", "environment", default=None)


def _labels(value: Any, *, prefix: str, count: Optional[int] = None) -> List[str]:
    if isinstance(value, Mapping):
        result = [str(key) for key, _ in _sorted_items(value)]
    elif _is_sequence(value) and all(isinstance(item, (str, int)) for item in value):
        result = [str(item) for item in value]
    else:
        result = []
    if count is not None:
        if len(result) < count:
            result.extend(f"{prefix}{i + 1}" for i in range(len(result), count))
        result = result[:count]
    return result


def _label_arrays(value: Any, labels: Optional[Sequence[str]], *, prefix: str) -> Tuple[List[str], List[np.ndarray]]:
    """Represent scalar/vector/matrix/nested-mapping values as labelled series."""

    requested = [str(label) for label in labels] if labels else []
    if isinstance(value, Mapping):
        available = {str(key): item for key, item in value.items()}
        if requested and any(label in available for label in requested):
            names = requested
        else:
            names = [str(key) for key, _ in _sorted_items(value)]
        arrays = [_series(available[name]) if name in available else np.empty(0) for name in names]
        return names, arrays

    array = _to_array(value)
    if array is None:
        return requested, [np.empty(0, dtype=float) for _ in requested]
    array = np.squeeze(array)
    if array.ndim == 0:
        names = requested[:1] or [f"{prefix}1"]
        return names, [np.asarray([float(array)])]
    if array.ndim == 1:
        if requested and len(requested) > 1 and array.size == len(requested):
            return requested, [np.asarray([float(item)]) for item in array]
        names = requested[:1] or [f"{prefix}1"]
        return names, [np.asarray(array, dtype=float).reshape(-1)]

    # Environment states use (series, horizon), but accepting (horizon, series)
    # makes hand-recorded traces less error-prone.
    if requested and array.shape[0] == len(requested):
        return requested, [np.asarray(row, dtype=float).reshape(-1) for row in array]
    if requested and array.shape[1] == len(requested):
        return requested, [np.asarray(array[:, i], dtype=float).reshape(-1) for i in range(array.shape[1])]
    names = [f"{prefix}{i + 1}" for i in range(array.shape[0])]
    return names, [np.asarray(row, dtype=float).reshape(-1) for row in array]


def _series_by_state(
    states: Sequence[Any],
    key_names: Sequence[str],
    labels: Sequence[str],
    *,
    prefix: str,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Return current values over time and the final state's forecast tails."""

    count = len(labels)
    current = np.full((len(states), count), np.nan, dtype=float)
    tails: List[np.ndarray] = [np.empty(0, dtype=float) for _ in range(count)]
    for i, state in enumerate(states):
        value = _lookup(state, *key_names, default=None)
        names, arrays = _label_arrays(value, labels, prefix=prefix)
        by_name = {str(name): array for name, array in zip(names, arrays)}
        for j, label in enumerate(labels):
            values = by_name.get(str(label), np.empty(0, dtype=float))
            if values.size:
                current[i, j] = values[0]
            if i == len(states) - 1 and values.size > 1:
                tails[j] = values[1:]
    return current, tails


def _vector_by_state(
    states: Sequence[Any],
    key_names: Sequence[str],
    labels: Sequence[str],
) -> np.ndarray:
    """Extract a vector-valued state field for every recorded period."""

    count = len(labels)
    result = np.full((len(states), count), np.nan, dtype=float)
    for i, state in enumerate(states):
        value = _lookup(state, *key_names, default=None)
        names, arrays = _label_arrays(value, labels, prefix="value")
        by_name = {str(name): array for name, array in zip(names, arrays)}
        for j, label in enumerate(labels):
            values = by_name.get(str(label), np.empty(0, dtype=float))
            if values.size:
                result[i, j] = values[0]
    return result


def _single_state_matrix(
    states: Sequence[Any],
    key_names: Sequence[str],
    labels: Sequence[str],
) -> np.ndarray:
    """Extract a trajectory, including a matrix stored inside one state mapping."""

    if len(states) != 1:
        return _vector_by_state(states, key_names, labels)
    value = _lookup(states[0], *key_names, default=None)
    array = _to_array(value)
    if array is not None and array.ndim == 2 and len(labels):
        if array.shape[1] == len(labels):
            return np.asarray(array, dtype=float)
        if array.shape[0] == len(labels):
            return np.asarray(array, dtype=float).T
    return _vector_by_state(states, key_names, labels)


def _finite(values: np.ndarray) -> bool:
    return values.size > 0 and bool(np.isfinite(values).any())


def _colors(count: int) -> List[Any]:
    cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["C0"])
    return [cycle[i % len(cycle)] for i in range(max(count, 1))]


def _add_forecast_window(ax: Axes, current_periods: int, forecast_length: int) -> None:
    """Shade and label the forecast region, if the input has one."""

    if forecast_length <= 0:
        return
    start = max(int(current_periods), 1)
    end = start + int(forecast_length)
    ax.axvspan(start - 0.5, end - 0.5, color="0.82", alpha=0.28, label="forecast window")
    ax.axvline(start - 0.5, color="0.35", linestyle=":", linewidth=1.0)
    ax.text(
        start,
        0.98,
        "forecast",
        transform=ax.get_xaxis_transform(),
        ha="left",
        va="top",
        fontsize=8,
        color="0.30",
    )
    ax.set_xlim(-0.5, end - 0.5)


def _plot_windowed(
    ax: Axes,
    current: np.ndarray,
    tails: Sequence[np.ndarray],
    labels: Sequence[str],
    *,
    ylabel: str,
    title: str,
    colors: Optional[Sequence[Any]] = None,
) -> int:
    """Plot observed/current values as solid lines and forecast tails dashed."""

    current = np.asarray(current, dtype=float)
    if current.ndim == 1:
        current = current.reshape(-1, 1)
    periods = current.shape[0] if current.ndim == 2 else 0
    colors = list(colors or _colors(len(labels)))
    max_tail = max((len(tail) for tail in tails), default=0)
    for j, label in enumerate(labels):
        if j >= current.shape[1]:
            continue
        values = current[:, j]
        if _finite(values):
            ax.plot(
                np.arange(periods),
                values,
                color=colors[j],
                linestyle="-",
                marker="o" if periods <= 3 else None,
                linewidth=1.8,
                label=f"{label} (current)",
            )
        tail = np.asarray(tails[j] if j < len(tails) else [], dtype=float).reshape(-1)
        if _finite(tail):
            start = max(periods, 1)
            ax.plot(
                start + np.arange(tail.size),
                tail,
                color=colors[j],
                linestyle="--",
                marker=".",
                linewidth=1.5,
                label=f"{label} (forecast)",
            )
    _add_forecast_window(ax, max(periods, 1), max_tail)
    ax.set_title(title)
    ax.set_xlabel("Time period")
    ax.set_ylabel(ylabel)
    _finish_axis(ax)
    return max_tail


def _plot_trajectory(
    ax: Axes,
    values: np.ndarray,
    labels: Sequence[str],
    *,
    ylabel: str,
    title: str,
    colors: Optional[Sequence[Any]] = None,
    linestyle: str = "-",
) -> None:
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    colors = list(colors or _colors(len(labels)))
    periods = values.shape[0] if values.ndim == 2 else 0
    for j, label in enumerate(labels):
        if j >= values.shape[1]:
            continue
        series = values[:, j]
        if _finite(series):
            ax.plot(
                np.arange(periods),
                series,
                color=colors[j],
                linestyle=linestyle,
                marker="o" if periods <= 3 else None,
                linewidth=1.8,
                label=label,
            )
    ax.set_title(title)
    ax.set_xlabel("Time period")
    ax.set_ylabel(ylabel)
    _finish_axis(ax)


def _finish_axis(ax: Axes) -> None:
    ax.grid(True, alpha=0.28)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        # Preserve the first occurrence of a label when a forecast boundary is
        # added to more than one layer.
        unique: Dict[str, Tuple[Any, str]] = {}
        for handle, label in zip(handles, labels):
            unique.setdefault(label, (handle, label))
        ax.legend(
            [item[0] for item in unique.values()],
            [item[1] for item in unique.values()],
            loc="best",
            fontsize="small",
        )
    ax.margins(x=0.03)


def _message(ax: Axes, message: str) -> None:
    ax.text(0.5, 0.5, message, transform=ax.transAxes, ha="center", va="center")
    ax.set_axis_off()


def _make_axes(
    count: int,
    *,
    figsize: Tuple[float, float],
    axes: Any = None,
) -> Tuple[Figure, np.ndarray]:
    if axes is None:
        figure, created = plt.subplots(count, 1, figsize=figsize, squeeze=False)
        return figure, np.asarray(created, dtype=object).reshape(-1)
    supplied = np.asarray(axes, dtype=object).reshape(-1)
    if supplied.size < count:
        raise ValueError(f"Expected at least {count} axes, received {supplied.size}")
    figure = supplied[0].figure
    return figure, supplied[:count]


def _asu_products(data: Any, states: Sequence[Any]) -> List[str]:
    env = data if not isinstance(data, Mapping) else _lookup(data, "env", "environment", default=None)
    value = _lookup(env, "products", default=None)
    if value is None:
        value = _lookup(data, "products", default=None)
    labels = _labels(value, prefix="Product")
    if not labels and states:
        demand = _lookup(states[0], "demand", "demand_forecast", default=None)
        if isinstance(demand, Mapping):
            labels = [str(key) for key, _ in _sorted_items(demand)]
        else:
            array = _to_array(demand)
            if array is not None and array.ndim >= 2:
                labels = [f"Product{i + 1}" for i in range(array.shape[0])]
    if not labels:
        inventory = _lookup(states[0], "IV", "inventory", "inventories", default=None) if states else None
        array = _to_array(inventory)
        count = int(array.size) if array is not None and array.ndim == 1 else 1
        labels = [f"Product{i + 1}" for i in range(max(count, 1))]
    return labels


def _asu_capacity(data: Any, products: Sequence[str]) -> Dict[str, float]:
    env = data if not isinstance(data, Mapping) else _lookup(data, "env", "environment", default=None)
    value = _lookup(env, "IV_u", "inventory_upper", default=None)
    if value is None:
        value = _lookup(data, "IV_u", "inventory_upper", default=None)
    if isinstance(value, Mapping):
        return {str(name): float(_series(item)[0]) for name, item in value.items() if _series(item).size}
    array = _to_array(value)
    if array is not None and array.size:
        return {str(product): float(array.reshape(-1)[i]) for i, product in enumerate(products) if i < array.size}
    return {}


def _asu_production(actions: Sequence[Any], data: Any, count: int, products: Sequence[str]) -> Optional[np.ndarray]:
    if not actions or not any(action is not None for action in actions):
        return None
    env = data if not isinstance(data, Mapping) else _lookup(data, "env", "environment", default=None)
    extreme = _lookup(env, "extreme_points_liqp", default=None)
    extreme_array = _to_array(extreme)
    rows: List[np.ndarray] = []
    for action in actions:
        value = _lookup(action, "production", "production_vector", "production_quantity", default=None)
        if value is not None:
            vector = _series(value)
            rows.append(vector[:count] if vector.size else np.full(count, np.nan))
            continue
        weights = _lookup(action, "lambda", "lambda_action", default=None)
        if weights is None and not isinstance(action, Mapping):
            weights = action
        weight_array = _to_array(weights)
        if (
            weight_array is not None
            and extreme_array is not None
            and extreme_array.ndim == 2
            and weight_array.size == extreme_array.shape[0]
        ):
            vector = np.asarray(weight_array.reshape(-1) @ extreme_array, dtype=float).reshape(-1)
            rows.append(vector[:count])
        else:
            rows.append(np.full(count, np.nan))
    result = np.asarray(rows, dtype=float)
    return result if _finite(result) else None


def plot_asu(
    data: Any,
    *,
    axes: Any = None,
    figsize: Tuple[float, float] = (12.0, 9.0),
    title: Optional[str] = None,
) -> Tuple[Figure, np.ndarray]:
    """Render ASU demand, electricity-price, and inventory process state.

    For a snapshot, period zero is the current period and the remaining values
    in the environment's demand/price windows are forecast.  For a trace, the
    current line contains one value per recorded state and the final state's
    window is appended as the dashed forecast tail.
    """

    states, actions, metadata = _records(data)
    if not states:
        states = [{}]
    products = _asu_products(data, states)
    demand, demand_tail = _series_by_state(
        states, ("demand", "demand_forecast"), products, prefix="Product"
    )
    prices, price_tail = _series_by_state(
        states, ("electricity_prices", "electricity_price", "prices", "price"), ["price"], prefix="Price"
    )
    inventory = _single_state_matrix(states, ("IV", "inventory", "inventories"), products)
    figure, plot_axes = _make_axes(3, figsize=figsize, axes=axes)
    figure.suptitle(title or "ASU production scheduling")

    _plot_windowed(
        plot_axes[0], demand, demand_tail, products, ylabel="Demand", title="Product demand"
    )
    _plot_windowed(
        plot_axes[1], prices, price_tail, ["Electricity price"], ylabel="Price", title="Electricity price"
    )

    colors = _colors(len(products))
    _plot_trajectory(
        plot_axes[2],
        inventory,
        products,
        ylabel="Inventory",
        title="Inventory level",
        colors=colors,
    )
    capacities = _asu_capacity(data, products)
    for product, color in zip(products, colors):
        if product in capacities:
            plot_axes[2].axhline(
                capacities[product], color=color, linestyle=":", linewidth=1.0,
                label=f"{product} upper bound",
            )
    production = _asu_production(actions, data, len(products), products)
    if production is not None:
        _plot_trajectory(
            plot_axes[2], production, [f"{product} production" for product in products],
            ylabel="Inventory / production", title="Inventory and production", colors=colors,
            linestyle="--",
        )
    forecast_length = max(
        max((len(tail) for tail in demand_tail), default=0),
        len(price_tail[0]) if price_tail else 0,
    )
    for axis in plot_axes[2:]:
        _add_forecast_window(axis, max(len(states), 1), forecast_length)
        _finish_axis(axis)
    figure.tight_layout()
    return figure, plot_axes


def _gasu_compressors(data: Any, states: Sequence[Any], actions: Sequence[Any]) -> Tuple[List[str], np.ndarray, Dict[str, Dict[str, float]]]:
    env = data if not isinstance(data, Mapping) else _lookup(data, "env", "environment", default=None)
    raw = _lookup(env, "compressors", default=None)
    if raw is None:
        raw = _lookup(data, "compressors", default=None)
    details: Dict[str, Dict[str, float]] = {}
    if isinstance(raw, Mapping):
        names = [str(key) for key in raw.keys()]
        items = raw.items()
    elif _is_sequence(raw):
        names = []
        items = []
        for i, item in enumerate(raw):
            name = _lookup(item, "comp_id", "id", "name", default=f"C{i + 1}")
            names.append(str(name))
            items.append((str(name), item))
    else:
        names = []
        items = []
    for name, item in items:
        capacity = _lookup(item, "capacity", "max_capacity", default=1.0)
        try:
            details[str(name)] = {"capacity": float(capacity)}
        except (TypeError, ValueError):
            details[str(name)] = {"capacity": 1.0}
    if not names and states:
        field = _lookup(states[0], "TLCM", "TSLM", "CDM", default=None)
        array = _to_array(field)
        count = int(array.size) if array is not None else 0
        names = [f"C{i + 1}" for i in range(count)]
    if not names:
        for action in actions:
            field = _lookup(action, "maintenance_action", "maintenance", default=None)
            array = _to_array(field)
            if array is not None:
                names = [f"C{i + 1}" for i in range(array.size)]
                break
    if not names:
        names = ["C1"]
    capacities = np.asarray([details.get(name, {}).get("capacity", 1.0) for name in names], dtype=float)
    return names, capacities, details


def _gasu_action(action: Any, count: int) -> Tuple[np.ndarray, np.ndarray, float]:
    if action is None:
        return np.full(count, np.nan), np.full(count, np.nan), np.nan
    maintenance = _lookup(action, "maintenance_action", "maintenance", "maintenance_rate", default=None)
    production = _lookup(action, "production_rate", "production", "ramp", default=None)
    purchase = _lookup(action, "external_purchase", "purchase", "external_purchase_rate", default=None)
    if maintenance is None and production is None and purchase is None:
        array = _to_array(action)
        if array is not None:
            flat = array.reshape(-1)
            if flat.size >= 2 * count + 1:
                maintenance, production, purchase = flat[:count], flat[count:2 * count], flat[2 * count]
            elif flat.size == count:
                production = flat
    maintenance_array = _series(maintenance)
    production_array = _series(production)
    purchase_array = _series(purchase)
    maintenance_out = np.full(count, np.nan)
    production_out = np.full(count, np.nan)
    if maintenance_array.size:
        maintenance_out[: min(count, maintenance_array.size)] = maintenance_array[:count]
    if production_array.size:
        production_out[: min(count, production_array.size)] = production_array[:count]
    purchase_out = float(purchase_array[0]) if purchase_array.size else np.nan
    return maintenance_out, production_out, purchase_out


def _gasu_action_trajectories(
    actions: Sequence[Any], count: int, *, periods: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    maintenance: List[np.ndarray] = []
    production: List[np.ndarray] = []
    purchase: List[float] = []
    for action in actions:
        current_maintenance, current_production, current_purchase = _gasu_action(action, count)
        maintenance.append(current_maintenance)
        production.append(current_production)
        purchase.append(current_purchase)
    if periods is not None:
        maintenance = maintenance[:periods]
        production = production[:periods]
        purchase = purchase[:periods]
        while len(maintenance) < periods:
            maintenance.append(np.full(count, np.nan))
            production.append(np.full(count, np.nan))
            purchase.append(np.nan)
    if not maintenance:
        return np.empty((0, count)), np.empty((0, count)), np.empty(0)
    return np.asarray(maintenance), np.asarray(production), np.asarray(purchase)


def plot_gasu(
    data: Any,
    *,
    axes: Any = None,
    figsize: Tuple[float, float] = (12.0, 11.0),
    title: Optional[str] = None,
) -> Tuple[Figure, np.ndarray]:
    """Render GASU demand/supply, prices, compressor actions, and conditions."""

    states, actions, metadata = _records(data)
    if not states:
        states = [{}]
    compressors, capacities, _ = _gasu_compressors(data, states, actions)
    demand, demand_tail = _series_by_state(states, ("demand", "demand_forecast"), ["Demand"], prefix="Demand")
    prices, price_tail = _series_by_state(
        states, ("electricity_price", "electricity_prices", "price", "prices"), ["Electricity price"], prefix="Price"
    )
    maintenance, production_rate, purchase_rate = _gasu_action_trajectories(
        actions, len(compressors), periods=len(states)
    )
    conditions: Dict[str, np.ndarray] = {}
    for key in ("TLCM", "TSLM", "CDM"):
        conditions[key] = _single_state_matrix(states, (key,), compressors)

    figure, plot_axes = _make_axes(4, figsize=figsize, axes=axes)
    figure.suptitle(title or "GASU integrated scheduling and maintenance")

    forecast_length = max(
        len(demand_tail[0]) if demand_tail else 0,
        len(price_tail[0]) if price_tail else 0,
    )
    _plot_windowed(
        plot_axes[0], demand, demand_tail, ["Demand"], ylabel="Quantity", title="Demand and available supply"
    )
    if production_rate.size and _finite(production_rate):
        quantity = production_rate * capacities.reshape(1, -1)
        # Keep an all-missing row missing. np.nansum would turn the padded
        # terminal (no action was executed) row into a misleading zero.
        has_production = np.isfinite(quantity).any(axis=1)
        total_production = np.full(quantity.shape[0], np.nan, dtype=float)
        total_production[has_production] = np.nansum(
            quantity[has_production], axis=1
        )
        if purchase_rate.size and _finite(purchase_rate):
            max_purchase = _lookup(
                data if not isinstance(data, Mapping) else _lookup(data, "env", "environment", default=None),
                "max_purchase_quantity",
                default=1.0,
            )
            try:
                purchase_quantity = purchase_rate * float(max_purchase)
            except (TypeError, ValueError):
                purchase_quantity = purchase_rate
            total_supply = total_production + purchase_quantity
            _plot_trajectory(
                plot_axes[0], total_supply.reshape(-1, 1), ["Total supply"],
                ylabel="Quantity", title="Demand and available supply", colors=["C2"], linestyle="-",
            )
        else:
            _plot_trajectory(
                plot_axes[0], total_production.reshape(-1, 1), ["Compressor production"],
                ylabel="Quantity", title="Demand and available supply", colors=["C2"], linestyle="-",
            )
    elif not _finite(demand):
        _message(plot_axes[0], "No demand or supply data in the input")
    _add_forecast_window(plot_axes[0], max(len(states), 1), forecast_length)
    _finish_axis(plot_axes[0])

    _plot_windowed(
        plot_axes[1], prices, price_tail, ["Electricity price"], ylabel="Price", title="Electricity price"
    )

    operation_colors = _colors(len(compressors))
    if production_rate.size and _finite(production_rate):
        quantity = production_rate * capacities.reshape(1, -1)
        _plot_trajectory(
            plot_axes[2], quantity, [f"{name} production" for name in compressors],
            ylabel="Quantity", title="Compressor production", colors=operation_colors,
        )
    else:
        _message(plot_axes[2], "No recorded compressor actions")
    if maintenance.size and _finite(maintenance):
        # Maintenance flags use a dotted line and the right-hand tick labels;
        # they remain interpretable even when production has different units.
        maintenance_axis = plot_axes[2].twinx()
        for j, name in enumerate(compressors):
            if j < maintenance.shape[1] and _finite(maintenance[:, j]):
                maintenance_axis.step(
                    np.arange(maintenance.shape[0]), maintenance[:, j], where="post",
                    color=operation_colors[j], linestyle=":", linewidth=1.4,
                    label=f"{name} maintenance",
                )
        maintenance_axis.set_ylabel("Maintenance flag")
        maintenance_axis.set_ylim(-0.05, 1.05)
        _finish_axis(maintenance_axis)
        _add_forecast_window(maintenance_axis, max(len(states), 1), forecast_length)
    _add_forecast_window(plot_axes[2], max(len(states), 1), forecast_length)
    _finish_axis(plot_axes[2])

    condition_colors = _colors(len(compressors))
    has_condition = False
    for key, linestyle in (("TLCM", "-"), ("TSLM", "--")):
        values = conditions[key]
        if values.size and _finite(values):
            has_condition = True
            for j, name in enumerate(compressors):
                if j < values.shape[1] and _finite(values[:, j]):
                    plot_axes[3].plot(
                        np.arange(values.shape[0]), values[:, j], linestyle=linestyle,
                        color=condition_colors[j], linewidth=1.7,
                        label=f"{name} {key}",
                    )
    if not has_condition:
        _message(plot_axes[3], "No compressor condition state in the input")
    plot_axes[3].set_title("Compressor condition")
    plot_axes[3].set_xlabel("Time period")
    plot_axes[3].set_ylabel("Days")
    _add_forecast_window(plot_axes[3], max(len(states), 1), forecast_length)
    _finish_axis(plot_axes[3])

    figure.tight_layout()
    return figure, plot_axes


def _blend_entities(data: Any, states: Sequence[Any]) -> Tuple[List[str], List[str], List[str]]:
    env = data if not isinstance(data, Mapping) else _lookup(data, "env", "environment", default=None)
    source_value = _lookup(env, "sources", default=None) or _lookup(data, "sources", default=None)
    blender_value = _lookup(env, "blenders", default=None) or _lookup(data, "blenders", default=None)
    demand_value = _lookup(env, "demands", default=None) or _lookup(data, "demands", default=None)
    source_names = _labels(source_value, prefix="Source")
    blender_names = _labels(blender_value, prefix="Blender")
    demand_names = _labels(demand_value, prefix="Demand")
    state = states[0] if states else {}
    if not source_names:
        source_names = _labels(_lookup(state, "sources", default=None), prefix="Source")
    if not blender_names:
        blender_names = _labels(_lookup(state, "blenders", default=None), prefix="Blender")
    if not demand_names:
        demand_names = _labels(_lookup(state, "demands", "demand", default=None), prefix="Demand")
    return source_names, blender_names, demand_names


def _availability_by_state(
    states: Sequence[Any], key_names: Sequence[str], labels: Sequence[str]
) -> Tuple[np.ndarray, List[np.ndarray]]:
    current = np.full((len(states), len(labels)), np.nan, dtype=float)
    tails: List[np.ndarray] = [np.empty(0) for _ in labels]
    for i, state in enumerate(states):
        value = _lookup(state, *key_names, default=None)
        if not isinstance(value, Mapping):
            continue
        for j, label in enumerate(labels):
            item = _lookup(value, label, default=None)
            values = _series(item)
            if values.size:
                current[i, j] = values[0]
                if i == len(states) - 1 and values.size > 1:
                    tails[j] = values[1:]
    return current, tails


def _nested_total(value: Any) -> float:
    if isinstance(value, Mapping):
        return float(sum(_nested_total(item) for item in value.values()))
    array = _to_array(value)
    return float(array.reshape(-1)[0]) if array is not None and array.size else 0.0


def _blend_action_totals(action: Any) -> Dict[str, float]:
    if action is None:
        return {"bought": np.nan, "sold": np.nan, "source-to-blend": np.nan, "blend-to-demand": np.nan, "blend-to-blend": np.nan}
    return {
        "bought": _nested_total(_lookup(action, "tau", "purchase", "bought", default=None)),
        "sold": _nested_total(_lookup(action, "delta", "sales", "sold", default=None)),
        "source-to-blend": _nested_total(_lookup(action, "source_blend", default=None)),
        "blend-to-demand": _nested_total(_lookup(action, "blend_demand", default=None)),
        "blend-to-blend": _nested_total(_lookup(action, "blend_blend", default=None)),
    }


def _blend_action_trajectories(actions: Sequence[Any]) -> Dict[str, np.ndarray]:
    names = ("bought", "sold", "source-to-blend", "blend-to-demand", "blend-to-blend")
    rows = [_blend_action_totals(action) for action in actions]
    return {name: np.asarray([row[name] for row in rows], dtype=float) for name in names}


def _blend_properties(states: Sequence[Any]) -> Tuple[List[str], np.ndarray]:
    first = _lookup(states[0], "properties", default={}) if states else {}
    if not isinstance(first, Mapping):
        return [], np.empty((len(states), 0))
    names: List[str] = []
    for blender, values in _sorted_items(first):
        if isinstance(values, Mapping):
            for prop, _ in _sorted_items(values):
                names.append(f"{blender}:{prop}")
    result = np.full((len(states), len(names)), np.nan, dtype=float)
    for i, state in enumerate(states):
        properties = _lookup(state, "properties", default={})
        if not isinstance(properties, Mapping):
            continue
        for j, name in enumerate(names):
            blender, prop = name.split(":", 1)
            value = _lookup(_lookup(properties, blender, default={}), prop, default=None)
            values = _series(value)
            if values.size:
                result[i, j] = values[0]
    return names, result


def plot_blending(
    data: Any,
    *,
    axes: Any = None,
    figsize: Tuple[float, float] = (12.0, 12.0),
    title: Optional[str] = None,
) -> Tuple[Figure, np.ndarray]:
    """Render multiperiod blending inventories, availability, and flows."""

    states, actions, metadata = _records(data)
    if not states:
        states = [{}]
    sources, blenders, demands = _blend_entities(data, states)
    source_inventory = _single_state_matrix(states, ("sources", "source_inventory"), sources)
    blender_inventory = _single_state_matrix(states, ("blenders", "blender_inventory"), blenders)
    demand_inventory = _single_state_matrix(states, ("demands", "demand", "demand_inventory"), demands)
    source_avail, source_tail = _availability_by_state(states, ("sources_avail", "source_available"), sources)
    demand_avail, demand_tail = _availability_by_state(states, ("demands_avail", "demand_available"), demands)
    properties, property_values = _blend_properties(states)
    action_values = _blend_action_trajectories(actions)

    figure, plot_axes = _make_axes(4, figsize=figsize, axes=axes)
    figure.suptitle(title or "Multiperiod blending process")
    inventory_labels = [f"source:{name}" for name in sources]
    inventory_labels += [f"blender:{name}" for name in blenders]
    inventory_labels += [f"demand:{name}" for name in demands]
    inventory_blocks = [source_inventory, blender_inventory, demand_inventory]
    inventory = np.concatenate(inventory_blocks, axis=1) if inventory_blocks else np.empty((len(states), 0))
    _plot_trajectory(
        plot_axes[0], inventory, inventory_labels, ylabel="Inventory", title="Inventory levels",
        colors=_colors(len(inventory_labels)),
    )

    availability_labels = [f"available {name}" for name in sources] + [f"required {name}" for name in demands]
    availability = np.concatenate([source_avail, demand_avail], axis=1)
    availability_tails = list(source_tail) + list(demand_tail)
    _plot_windowed(
        plot_axes[1], availability, availability_tails, availability_labels,
        ylabel="Units", title="Current and forecast availability",
        colors=_colors(len(availability_labels)),
    )
    forecast_length = max(
        max((len(tail) for tail in source_tail), default=0),
        max((len(tail) for tail in demand_tail), default=0),
    )

    plotted_flow = False
    flow_colors = _colors(len(action_values))
    for color, (name, values) in zip(flow_colors, action_values.items()):
        if _finite(values):
            plotted_flow = True
            _plot_trajectory(
                plot_axes[2], values.reshape(-1, 1), [name], ylabel="Units", title="Recorded flows and transactions",
                colors=[color],
            )
    if not plotted_flow:
        _message(plot_axes[2], "No recorded blending actions")
    plot_axes[2].set_title("Recorded flows and transactions")
    _add_forecast_window(plot_axes[2], max(len(states), 1), forecast_length)
    _finish_axis(plot_axes[2])

    if properties and _finite(property_values):
        _plot_trajectory(
            plot_axes[3], property_values, properties, ylabel="Property value", title="Blender properties",
            colors=_colors(len(properties)),
        )
    else:
        _message(plot_axes[3], "No blender property state in the input")
    plot_axes[3].set_title("Blender properties")
    _add_forecast_window(plot_axes[0], max(len(states), 1), forecast_length)
    _add_forecast_window(plot_axes[3], max(len(states), 1), forecast_length)
    _finish_axis(plot_axes[0])
    _finish_axis(plot_axes[3])
    figure.tight_layout()
    return figure, plot_axes


def render_process(data: Any, kind: Optional[str] = None, **kwargs: Any) -> Tuple[Figure, np.ndarray]:
    """Dispatch to a process renderer using an explicit kind or state clues."""

    if kind is None:
        name = str(_lookup(data, "env_id", "name", default="")).casefold()
        state = _state_from_record(data)
        keys = {str(key).casefold() for key in state.keys()} if isinstance(state, Mapping) else set()
        if "gasu" in name or {"tlcm", "tslm", "cdm"}.issubset(keys):
            kind = "gasu"
        elif "blend" in name or {"sources", "blenders", "demands"}.issubset(keys):
            kind = "blending"
        else:
            kind = "asu"
    normalized = kind.casefold().replace("_", "-")
    if normalized in {"asu", "asuenv", "liquid-asu"}:
        return plot_asu(data, **kwargs)
    if normalized in {"gasu", "schedmaint", "scheduling-maintenance", "maintenance"}:
        return plot_gasu(data, **kwargs)
    if normalized in {"blend", "blending", "blendenv", "multiperiod-blending"}:
        return plot_blending(data, **kwargs)
    raise ValueError(f"Unknown process kind: {kind!r}")


# ``render_*`` is the descriptive API; ``plot_*`` remains convenient for code
# that follows Matplotlib naming conventions.  The aliases also make the
# functions easy to discover without duplicating implementation paths.
render_asu = plot_asu
render_gasu = plot_gasu
render_blending = plot_blending
plot_blend = plot_blending
render_blend = plot_blending

