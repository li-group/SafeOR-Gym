"""Solver-free plots for SafeOR-Gym's energy environments.

The public plotting functions in this module deliberately depend only on
NumPy and Matplotlib.  They inspect an environment or recorded data; they do
not call ``step`` (or an optimizer) and they never call ``show``.

Public functions
----------------
``plot_generation_expansion``
    Plot installed generation capacity, demand, and (when available) the
    number of installed transmission lines.
``plot_grid_storage``
    Plot normalized state of charge and optional demand/charge/discharge
    series.
``plot_unit_commitment``
    Plot generator dispatch, demand, and optional on/off commitment series.

Each function accepts one positional source or one of ``env=``, ``state=`` or
``trace=``.  A source can be a SafeOR-Gym environment, a state mapping, a
sequence of state mappings, or a transition trace.  Transition traces may be
``{"states": ..., "actions": ...}``, a sequence of records containing
``state``/``next_state``/``action``, or the usual five-element Gymnasium
transition tuples when the tuple contains dictionary states.

Time indexing
-------------
State snapshots are plotted at their explicit ``t``/``time``/``step`` value
when one is present.  Grid Storage states use the environment's normalized
``tau`` as a fallback, converting it to ``1 + tau * (T - 1)`` when ``T`` is
available.  If no time field is recorded, snapshot order ``0, 1, ...`` is
used.  A transition action is an interval action: when a trace has one more
state than actions, it is drawn at the ending snapshot time (the interval
from ``t`` to ``t+1``); otherwise it is drawn at the matching trace index.
The functions do not infer a missing initial state by stepping an environment.

The return value is always ``(figure, axes)``.  ``axes`` is the primary
Matplotlib ``Axes`` object.  Where two units are useful, a secondary y-axis is
created with ``Axes.twinx()`` and remains available through
``figure.axes``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any, Iterable, List, Optional, Tuple

import numpy as np


__all__ = [
    "plot_generation_expansion",
    "plot_grid_storage",
    "plot_grid",
    "plot_unit_commitment",
    "render_generation_expansion",
    "render_grid_storage",
    "render_unit_commitment",
    "plot_gtep",
    "plot_storage",
    "plot_uc",
    "render_gtep",
    "render_storage",
    "render_uc",
]


_MISSING = object()


@dataclass
class _Records:
    """Normalized, read-only view of an input source."""

    states: List[Any]
    actions: List[Any]
    env: Any = None


# ---------------------------------------------------------------------------
# Small input/normalization helpers
# ---------------------------------------------------------------------------


def _plt():
    """Import pyplot lazily so importing this module stays lightweight."""

    import matplotlib.pyplot as plt

    return plt


def _to_numpy(value: Any) -> Optional[np.ndarray]:
    """Convert NumPy, Python, and tensor-like values to a NumPy array."""

    if value is None:
        return None
    current = value
    # This sequence supports torch tensors without importing torch.  It also
    # handles tensor-like objects used by callers that expose the same API.
    detach = getattr(current, "detach", None)
    if callable(detach):
        try:
            current = detach()
        except Exception:
            pass
    cpu = getattr(current, "cpu", None)
    if callable(cpu):
        try:
            current = cpu()
        except Exception:
            pass
    numpy_method = getattr(current, "numpy", None)
    if callable(numpy_method):
        try:
            current = numpy_method()
        except Exception:
            pass
    try:
        return np.asarray(current)
    except (TypeError, ValueError):
        return None


def _scalar(value: Any, default: float = np.nan) -> float:
    """Return the first numeric item in ``value`` or ``default``."""

    array = _to_numpy(value)
    if array is None or array.size == 0:
        return default
    try:
        result = float(np.asarray(array).reshape(-1)[0])
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _finite(value: Any) -> bool:
    result = _scalar(value)
    return math.isfinite(result)


def _label(value: Any) -> str:
    """Stable comparison label for keys coming from JSON or Python objects."""

    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value)


def _norm_key(value: Any) -> str:
    return _label(value).strip().lower().replace("-", "_").replace(" ", "_")


def _field(mapping: Any, names: Iterable[str]) -> Any:
    """Get a mapping field while tolerating capitalization and separators."""

    if not isinstance(mapping, Mapping):
        return None
    names = tuple(names)
    for name in names:
        if name in mapping:
            return mapping[name]
    wanted = {_norm_key(name) for name in names}
    for key, value in mapping.items():
        if _norm_key(key) in wanted:
            return value
    return None


def _contains_key(mapping: Any, names: Iterable[str]) -> bool:
    return _field(mapping, names) is not None


def _is_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray, Mapping))


def _materialize(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        return list(value)
    if _is_sequence(value):
        return list(value)
    if isinstance(value, Iterable) and not isinstance(value, (str, bytes, bytearray, Mapping)):
        try:
            return list(value)
        except TypeError:
            pass
    return [value]


def _looks_like_state(value: Any) -> bool:
    if not isinstance(value, Mapping):
        return False
    state_keys = {
        "num_gen",
        "num_tl",
        "dem",
        "demand",
        "load",
        "generation",
        "installed_generators",
        "capacity_by_region",
        "installed_capacity",
        "generation_capacity",
        "line_status",
        "soc",
        "flow",
        "flow_ratio",
        "demand_window",
        "u",
        "u_seq",
        "p",
        "d_forecast",
        "pi",
        "commitment",
        "energy",
    }
    return any(_norm_key(key) in state_keys for key in value)


def _unwrap_state(value: Any) -> Any:
    """Unwrap the common ``info['dict_state']`` and ``{'state': ...}`` forms."""

    current = value
    for _ in range(4):
        if not isinstance(current, Mapping):
            return current
        dict_state = _field(current, ("dict_state", "state_dict"))
        if isinstance(dict_state, Mapping):
            current = dict_state
            continue
        nested_state = _field(current, ("state",))
        if isinstance(nested_state, Mapping) and not _looks_like_state(current):
            current = nested_state
            continue
        return current
    return current


def _env_chain(env: Any) -> Iterable[Any]:
    """Yield an environment and transparent wrappers without looping."""

    current = env
    seen = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = getattr(current, "_env", None)


def _env_attr(env: Any, *names: str) -> Any:
    for candidate in _env_chain(env):
        for name in names:
            try:
                value = getattr(candidate, name)
            except AttributeError:
                continue
            if value is not None:
                return value
    return None


def _state_from_env(env: Any) -> Any:
    """Read an environment state without advancing or otherwise mutating it."""

    for candidate in _env_chain(env):
        state = getattr(candidate, "state", None)
        state = _unwrap_state(state)
        if _looks_like_state(state):
            return state

        getter = getattr(candidate, "_get_state", None)
        if callable(getter):
            for call in (
                lambda: getter(mode="dict"),
                lambda: getter("dict"),
                lambda: getter(),
            ):
                try:
                    state = _unwrap_state(call())
                except (AttributeError, TypeError, ValueError, RuntimeError):
                    continue
                if _looks_like_state(state):
                    return state
    return None


def _state_time(state: Any) -> Optional[float]:
    if not isinstance(state, Mapping):
        return None
    for name in ("t", "time", "time_step", "step", "period"):
        value = _field(state, (name,))
        if value is not None and _finite(value):
            return _scalar(value)
    return None


def _state_tau(state: Any) -> Optional[float]:
    if not isinstance(state, Mapping):
        return None
    value = _field(state, ("tau", "normalized_time"))
    if value is None or not _finite(value):
        return None
    return _scalar(value)


def _same_record_time(left: Any, right: Any) -> bool:
    left_time = _state_time(left)
    right_time = _state_time(right)
    return left_time is not None and right_time is not None and np.isclose(left_time, right_time)


def _append_state(states: List[Any], state: Any) -> None:
    state = _unwrap_state(state)
    if not _looks_like_state(state):
        return
    if states and (_same_record_time(states[-1], state) or states[-1] is state):
        return
    states.append(state)


def _record_parts(record: Any) -> Tuple[Any, Any, Any]:
    """Return ``(state, action, next_state)`` for common trace records."""

    if isinstance(record, Mapping):
        action = _field(record, ("action", "actions", "a", "act"))
        state = _field(record, ("state", "observation", "obs", "s"))
        next_state = _field(record, ("next_state", "next_observation", "next_obs", "s_next"))
        info = _field(record, ("info", "metadata"))
        if state is None and isinstance(info, Mapping):
            state = _field(info, ("dict_state", "state", "observation", "obs"))
        if next_state is None and isinstance(info, Mapping):
            next_state = _field(info, ("next_state", "next_observation", "next_obs"))
        return _unwrap_state(state), action, _unwrap_state(next_state)

    if _is_sequence(record):
        parts = list(record)
        if len(parts) >= 4 and _looks_like_state(parts[0]) and _looks_like_state(parts[3]):
            return _unwrap_state(parts[0]), parts[1], _unwrap_state(parts[3])
        if len(parts) >= 5 and _looks_like_state(parts[0]) and _looks_like_state(parts[4]):
            return _unwrap_state(parts[0]), parts[1], _unwrap_state(parts[4])
        # Standard Gymnasium: (observation, action, reward, terminated,
        # truncated, info).  An info mapping may carry dict_state.
        info = parts[5] if len(parts) >= 6 and isinstance(parts[5], Mapping) else None
        info_state = _field(info, ("dict_state", "state")) if info is not None else None
        if info_state is not None:
            return _unwrap_state(info_state), parts[1] if len(parts) > 1 else None, None
        state = parts[0] if parts and _looks_like_state(parts[0]) else None
        action = parts[1] if len(parts) > 1 else None
        return _unwrap_state(state), action, None
    return None, None, None


def _parse_records(records: Iterable[Any]) -> Tuple[List[Any], List[Any]]:
    states: List[Any] = []
    actions: List[Any] = []
    for record in records:
        if isinstance(record, Mapping) and _looks_like_state(record) and not _contains_key(
            record, ("state", "next_state", "action", "observation", "obs")
        ):
            _append_state(states, record)
            continue
        state, action, next_state = _record_parts(record)
        if state is not None:
            _append_state(states, state)
        if next_state is not None:
            _append_state(states, next_state)
        if action is not None:
            actions.append(action)
    return states, actions


def _coerce_records(source: Any, env: Any = None) -> _Records:
    """Normalize supported source forms into state and action sequences."""

    if source is None:
        raise TypeError("A state, environment, or transition trace is required")

    if _is_sequence(source):
        items = list(source)
        # A convenient (states, actions) pair.
        if (
            len(items) == 2
            and _is_sequence(items[0])
            and _is_sequence(items[1])
            and not _looks_like_state(items[0])
        ):
            states = [_unwrap_state(item) for item in items[0]]
            states = [item for item in states if _looks_like_state(item)]
            actions = list(items[1])
            return _Records(states, actions, env)
        states, actions = _parse_records(items)
        # If this is an ordinary sequence of states, _parse_records has done
        # exactly what is needed.  Raw observations are intentionally ignored
        # because a flattened observation has no reliable field mapping.
        return _Records(states, actions, env)

    if isinstance(source, Mapping):
        raw_states = _field(source, ("states", "state_history", "observations"))
        raw_actions = _field(source, ("actions", "action_history"))
        if raw_states is not None:
            states, parsed_actions = _parse_records(_materialize(raw_states))
            actions = _materialize(raw_actions) if raw_actions is not None else parsed_actions
            if not states:
                states = [
                    _unwrap_state(item)
                    for item in _materialize(raw_states)
                    if _looks_like_state(_unwrap_state(item))
                ]
            return _Records(states, actions, env)

        raw_records = _field(source, ("transitions", "records", "trace", "history"))
        if raw_records is not None:
            states, parsed_actions = _parse_records(_materialize(raw_records))
            actions = _materialize(raw_actions) if raw_actions is not None else parsed_actions
            return _Records(states, actions, env)

        state = _unwrap_state(source)
        if _looks_like_state(state):
            return _Records([state], [], env)

    if _state_from_env(source) is not None:
        return _Records([_state_from_env(source)], [], source)

    raise TypeError(
        "Unsupported visualization source; pass an environment, state mapping, "
        "or a trace containing dictionary states"
    )


def _resolve_source(
    data: Any,
    env: Any,
    state: Any,
    trace: Any,
) -> _Records:
    provided = [value is not None for value in (data, state, trace)]
    if sum(provided) > 1:
        raise ValueError("Pass one positional source or one of state= or trace=")
    source = state if state is not None else trace if trace is not None else data
    if source is None:
        source = env
    if source is None:
        raise TypeError("Pass a source or env=, state=, or trace=")

    source_env = env
    if source_env is None and _state_from_env(source) is not None:
        source_env = source
    return _coerce_records(source, source_env)


# ---------------------------------------------------------------------------
# Key/value and series helpers
# ---------------------------------------------------------------------------


def _parse_pair_key(key: Any) -> Optional[Tuple[Any, Any]]:
    if isinstance(key, (tuple, list)) and len(key) >= 2:
        return key[0], key[1]
    text = _label(key).strip()
    stripped = text.strip("()[]")
    for separator in (",", "|", ":", "_"):
        if separator in stripped:
            first, second = stripped.split(separator, 1)
            if first and second:
                return first.strip(" '\""), second.strip(" '\"")
    return None


def _mapping_value(mapping: Any, key: Any, default: Any = np.nan) -> Any:
    if not isinstance(mapping, Mapping):
        return default
    try:
        if key in mapping:
            return mapping[key]
    except TypeError:
        pass
    wanted = _norm_key(key)
    for candidate, value in mapping.items():
        if _norm_key(candidate) == wanted:
            return value
    return default


def _pair_mapping_value(mapping: Any, first: Any, second: Any, default: Any = np.nan) -> Any:
    if not isinstance(mapping, Mapping):
        return default
    candidates = [
        (first, second),
        [first, second],
        f"{first}_{second}",
        f"{first},{second}",
        f"({first}, {second})",
        f"({first},{second})",
    ]
    for candidate in candidates:
        try:
            if candidate in mapping:
                return mapping[candidate]
        except TypeError:
            pass
    wanted_first, wanted_second = _norm_key(first), _norm_key(second)
    for key, value in mapping.items():
        pair = _parse_pair_key(key)
        if pair is not None and (
            _norm_key(pair[0]),
            _norm_key(pair[1]),
        ) == (wanted_first, wanted_second):
            return value
    nested = _mapping_value(mapping, first, _MISSING)
    if isinstance(nested, Mapping):
        return _mapping_value(nested, second, default)
    return default


def _mapping_keys(mapping: Any) -> List[Any]:
    return list(mapping.keys()) if isinstance(mapping, Mapping) else []


def _iter_pair_values(mapping: Any) -> Iterable[Tuple[Tuple[Any, Any], Any]]:
    if not isinstance(mapping, Mapping):
        return
    for key, value in mapping.items():
        if isinstance(value, Mapping) and _parse_pair_key(key) is None:
            for inner_key, inner_value in value.items():
                yield (key, inner_key), inner_value
            continue
        pair = _parse_pair_key(key)
        if pair is not None:
            yield pair, value


def _array_item(value: Any, index: int, default: Any = np.nan) -> Any:
    array = _to_numpy(value)
    if array is None or array.size == 0:
        return default
    flat = array.reshape(-1)
    if index < len(flat):
        return flat[index]
    return default


def _first_item(value: Any, default: Any = np.nan) -> Any:
    if isinstance(value, Mapping):
        for nested in value.values():
            return _first_item(nested, default)
        return default
    array = _to_numpy(value)
    if array is None or array.size == 0:
        return default
    return array.reshape(-1)[0]


def _sequence_attr(env: Any, *names: str) -> List[Any]:
    value = _env_attr(env, *names)
    if value is None or isinstance(value, (str, bytes, Mapping)):
        return []
    try:
        return list(value)
    except TypeError:
        return []


def _unique(values: Iterable[Any]) -> List[Any]:
    result: List[Any] = []
    labels = set()
    for value in values:
        marker = _norm_key(value)
        if marker not in labels:
            labels.add(marker)
            result.append(value)
    return result


def _time_values(records: _Records, kind: str) -> np.ndarray:
    states = records.states
    n = len(states)
    if n == 0:
        return np.arange(len(records.actions), dtype=float)
    values: List[float] = []
    explicit = False
    horizon = _env_attr(records.env, "T", "time_periods")
    horizon_scalar = _scalar(horizon)
    for index, state in enumerate(states):
        value = _state_time(state)
        if value is not None:
            explicit = True
            values.append(value)
            continue
        tau = _state_tau(state)
        if tau is not None:
            explicit = True
            if kind == "storage" and math.isfinite(horizon_scalar) and horizon_scalar > 1:
                values.append(1.0 + tau * (horizon_scalar - 1.0))
            else:
                values.append(tau)
            continue
        values.append(float(index))
    # A partially recorded trace still benefits from explicit times, but
    # fill any missing entries by their stable snapshot ordinal.
    if explicit:
        return np.asarray(values, dtype=float)
    if n == 1:
        environment_time = _env_attr(records.env, "t", "time", "current_time")
        if _finite(environment_time):
            return np.asarray([_scalar(environment_time)], dtype=float)
    return np.arange(n, dtype=float)


def _align_transition_values(values: np.ndarray, records: _Records, times: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Align action-derived rows to snapshot times without inventing states."""

    if values.size == 0:
        return values, np.asarray([], dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    n_states = len(records.states)
    n_actions = len(records.actions)
    if len(values) == len(times):
        return values, times
    if len(values) == n_actions and n_states == n_actions + 1 and len(times) == n_states:
        return values, times[1:]
    if len(values) > len(times):
        return values[: len(times)], times
    return values, times[: len(values)]


def _state_series(
    states: List[Any],
    aliases: Iterable[str],
    keys: List[Any],
    *,
    pair_keys: bool = False,
) -> np.ndarray:
    result = np.full((len(states), len(keys)), np.nan, dtype=float)
    for row, state in enumerate(states):
        container = _field(state, aliases)
        for column, key in enumerate(keys):
            if pair_keys:
                value = _pair_mapping_value(container, key[0], key[1])
            elif isinstance(container, Mapping):
                value = _mapping_value(container, key)
            else:
                value = _array_item(container, column)
            result[row, column] = _scalar(value)
    return result


def _action_series(
    actions: List[Any],
    aliases: Iterable[str],
    keys: List[Any],
    env: Any = None,
    *,
    pair_keys: bool = False,
    flat_slice: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    result = np.full((len(actions), len(keys)), np.nan, dtype=float)
    for row, action in enumerate(actions):
        container = _field(action, aliases) if isinstance(action, Mapping) else None
        for column, key in enumerate(keys):
            if container is not None:
                if pair_keys:
                    value = _pair_mapping_value(container, key[0], key[1])
                elif isinstance(container, Mapping):
                    value = _mapping_value(container, key)
                else:
                    value = _array_item(container, column)
            elif flat_slice is not None:
                array = _to_numpy(action)
                start, end = flat_slice
                value = _array_item(array.reshape(-1)[start:end] if array is not None else None, column)
            else:
                value = np.nan
            result[row, column] = _scalar(value)
    return result


def _row_total(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return np.asarray([], dtype=float)
    totals = np.full(values.shape[0], np.nan, dtype=float)
    for row in range(values.shape[0]):
        finite = values[row][np.isfinite(values[row])]
        if finite.size:
            totals[row] = float(np.sum(finite))
    return totals


def _has_finite(values: np.ndarray) -> bool:
    return values.size > 0 and bool(np.isfinite(values).any())


def _prepare_axis(ax: Any, figsize: Tuple[float, float], default_title: str, title: Optional[str]) -> Tuple[Any, Any]:
    plt = _plt()
    if ax is None:
        figure, axis = plt.subplots(figsize=figsize)
    else:
        axis = ax
        figure = axis.figure
    axis.set_title(title or default_title)
    axis.set_xlabel("Time period t")
    axis.grid(True, axis="y", alpha=0.3)
    return figure, axis


def _secondary_axis(axis: Any) -> Any:
    secondary = axis.twinx()
    secondary.grid(False)
    return secondary


def _combined_legend(primary: Any, secondary: Any = None) -> None:
    handles, labels = primary.get_legend_handles_labels()
    if secondary is not None:
        second_handles, second_labels = secondary.get_legend_handles_labels()
        handles.extend(second_handles)
        labels.extend(second_labels)
    if handles:
        primary.legend(handles, labels, loc="best")


def _pad_single_point(axis: Any, times: np.ndarray) -> None:
    if len(times) == 1 and math.isfinite(float(times[0])):
        axis.set_xlim(float(times[0]) - 0.5, float(times[0]) + 0.5)


def _resolve_axis(ax: Any, axes: Any) -> Any:
    if ax is not None and axes is not None and ax is not axes:
        raise ValueError("Pass only one of ax= or axes=")
    if ax is not None:
        return ax
    if axes is None:
        return None
    # ``axes=`` is a friendly alias; if a caller supplies a one-item array,
    # use its first Matplotlib axis.
    if hasattr(axes, "flat") and not hasattr(axes, "plot"):
        flattened = list(axes.flat)
        if not flattened:
            raise ValueError("axes= must contain a Matplotlib Axes")
        return flattened[0]
    return axes


# ---------------------------------------------------------------------------
# Generation and transmission expansion
# ---------------------------------------------------------------------------


def _generation_keys(records: _Records) -> Tuple[List[Any], List[Any]]:
    generators = _sequence_attr(records.env, "generators", "Generators")
    regions = _sequence_attr(records.env, "regions", "Regions")
    pairs: List[Tuple[Any, Any]] = []
    for state in records.states:
        container = _field(state, ("num_gen", "generation", "installed_generators", "capacity_by_region"))
        pairs.extend(pair for pair, _ in _iter_pair_values(container))
    if not generators:
        generators = _unique(pair[0] for pair in pairs)
    if not regions:
        regions = _unique(pair[1] for pair in pairs)
    return generators, regions


def _generation_capacities(records: _Records, generators: List[Any], regions: List[Any]) -> np.ndarray:
    values = _state_series(
        records.states,
        ("num_gen", "generation", "installed_generators", "capacity_by_region"),
        [(generator, region) for generator in generators for region in regions],
        pair_keys=True,
    )
    if not _has_finite(values):
        return values.reshape((len(records.states), len(generators), len(regions)))
    gencap = _env_attr(records.env, "gencap", "generator_capacity", "GeneratorCapacity")
    result = np.full((len(records.states), len(regions)), np.nan, dtype=float)
    for row in range(len(records.states)):
        for region_index, region in enumerate(regions):
            row_values = []
            for generator_index, generator in enumerate(generators):
                count = values[row, generator_index * len(regions) + region_index]
                if not math.isfinite(count):
                    continue
                capacity = _mapping_value(gencap, generator, 1.0)
                capacity_value = _scalar(capacity, 1.0)
                if not math.isfinite(capacity_value):
                    capacity_value = 1.0
                row_values.append(count * capacity_value)
            if row_values:
                result[row, region_index] = float(np.sum(row_values))
    return result


def _line_keys(records: _Records) -> List[Any]:
    lines = _sequence_attr(records.env, "transmission_lines", "TransmissionLines", "lines")
    for state in records.states:
        container = _field(state, ("num_tl", "transmission", "transmission_lines", "line_status"))
        if isinstance(container, Mapping):
            lines.extend(container.keys())
    for action in records.actions:
        container = _field(action, ("powflow", "power_flow", "flow", "transmission"))
        if isinstance(container, Mapping):
            lines.extend(container.keys())
    return _unique(lines)


def _installed_lines(records: _Records, lines: List[Any], times: np.ndarray) -> np.ndarray:
    values = _state_series(
        records.states,
        ("num_tl", "transmission", "transmission_lines", "line_status"),
        lines,
    )
    if _has_finite(values):
        return _row_total(values)[:, None] if values.ndim == 1 else values

    # A transition trace may record only power flow actions.  A nonzero flow
    # means that the native GTEP environment installs that line permanently.
    flow = _action_series(
        records.actions,
        ("powflow", "power_flow", "flow", "transmission"),
        lines,
    )
    if not _has_finite(flow):
        return np.full((len(times), len(lines)), np.nan, dtype=float)
    installed = np.zeros((len(flow), len(lines)), dtype=float)
    running = np.zeros(len(lines), dtype=float)
    for row in range(len(flow)):
        for column in range(len(lines)):
            if math.isfinite(flow[row, column]) and not np.isclose(flow[row, column], 0.0):
                running[column] = 1.0
        installed[row] = running
    installed, _ = _align_transition_values(installed, records, times)
    return installed


def _generation_demand(records: _Records, regions: List[Any], times: np.ndarray) -> np.ndarray:
    result = np.full((len(records.states), len(regions)), np.nan, dtype=float)
    for row, state in enumerate(records.states):
        demand = _field(state, ("Dem", "demand", "load", "demand_window"))
        for column, region in enumerate(regions):
            value = np.nan
            if isinstance(demand, Mapping):
                value = _pair_mapping_value(demand, region, 0)
                if not _finite(value):
                    nested = _mapping_value(demand, region, _MISSING)
                    value = _first_item(nested) if nested is not _MISSING else np.nan
            elif demand is not None:
                value = _array_item(demand, column)
            if not _finite(value):
                value = _env_generation_demand(records.env, region, times[row] if row < len(times) else row)
            result[row, column] = _scalar(value)
    return result


def _env_generation_demand(env: Any, region: Any, time: float) -> float:
    demand = _env_attr(env, "demand", "PowerDemandAtBus")
    if not isinstance(demand, Mapping):
        return np.nan
    nested = _mapping_value(demand, region, _MISSING)
    if nested is _MISSING:
        return np.nan
    if isinstance(nested, Mapping):
        # GTEP state t=0 represents demand key 1; later state t represents
        # demand key t+1.
        candidates = [int(round(time)) + 1, int(round(time))]
        for candidate in candidates:
            value = _mapping_value(nested, candidate, _MISSING)
            if value is not _MISSING:
                return _scalar(value)
    return _scalar(nested)


def plot_generation_expansion(
    data: Any = None,
    *,
    env: Any = None,
    state: Any = None,
    trace: Any = None,
    ax: Any = None,
    axes: Any = None,
    figsize: Tuple[float, float] = (9.0, 4.8),
    title: Optional[str] = None,
) -> Tuple[Any, Any]:
    """Render a Generation Expansion Planning trajectory.

    ``data`` may be an environment, state, state sequence, or transition
    trace.  ``env=`` can be supplied alongside ``state=``/``trace=`` to give a
    trace static metadata such as generator capacities and region names.
    Installed generation is shown as capacity by region; demand is shown as a
    dashed total, and installed transmission lines use a secondary y-axis
    when line information is available.
    """

    records = _resolve_source(data, env, state, trace)
    if not records.states and not records.actions:
        raise ValueError("Generation expansion source contains no plottable records")
    axis = _resolve_axis(ax, axes)
    figure, axis = _prepare_axis(axis, figsize, "Generation expansion", title)
    times = _time_values(records, "generation")
    if len(times) == 0:
        times = np.arange(max(len(records.actions), 1), dtype=float)

    generators, regions = _generation_keys(records)
    capacities = _generation_capacities(records, generators, regions) if generators and regions else np.empty((0, 0))
    demand = _generation_demand(records, regions, times) if regions and records.states else np.empty((0, 0))
    plotted = False
    if capacities.ndim == 2 and capacities.shape[0] == len(times):
        for column, region in enumerate(regions):
            if _has_finite(capacities[:, column]):
                axis.step(times, capacities[:, column], where="post", label=f"Generation capacity — {region}")
                plotted = True
    if demand.ndim == 2 and demand.shape[0] == len(times):
        total_demand = _row_total(demand)
        if _has_finite(total_demand):
            axis.plot(times, total_demand, linestyle="--", linewidth=1.8, label="Total demand")
            plotted = True

    lines = _line_keys(records)
    line_values = _installed_lines(records, lines, times) if lines else np.empty((0, 0))
    secondary = None
    if line_values.ndim == 2 and line_values.shape[0] == len(times) and _has_finite(line_values):
        secondary = _secondary_axis(axis)
        secondary.step(
            times,
            _row_total(line_values),
            where="post",
            color="tab:gray",
            linestyle=":",
            label="Transmission lines installed",
        )
        secondary.set_ylabel("Installed transmission lines")
        secondary.set_ylim(bottom=0)
        plotted = True

    if not plotted:
        raise ValueError("Generation expansion source has no recognizable num_gen, demand, or num_tl data")
    axis.set_ylabel("Generation capacity / demand")
    _pad_single_point(axis, times)
    _combined_legend(axis, secondary)
    figure.tight_layout()
    return figure, axis


# ---------------------------------------------------------------------------
# Grid-integrated storage
# ---------------------------------------------------------------------------


def _storage_buses(records: _Records) -> List[Any]:
    buses = _sequence_attr(records.env, "Buses", "buses")
    for state in records.states:
        for aliases in (("soc", "SOC", "state_of_charge"), ("E", "energy", "stored_energy")):
            container = _field(state, aliases)
            if isinstance(container, Mapping):
                buses.extend(container.keys())
    for action in records.actions:
        for aliases in (("charge", "charging", "pc"), ("discharge", "discharging", "pd")):
            container = _field(action, aliases)
            if isinstance(container, Mapping):
                buses.extend(container.keys())
    if not buses:
        n = _env_attr(records.env, "N")
        if _finite(n):
            buses = list(range(int(_scalar(n))))
    return _unique(buses)


def _storage_soc(records: _Records, buses: List[Any]) -> np.ndarray:
    values = _state_series(records.states, ("soc", "SOC", "state_of_charge"), buses)
    if _has_finite(values):
        return values
    energy = _state_series(records.states, ("E", "energy", "stored_energy"), buses)
    if _has_finite(energy):
        capacity = _env_attr(records.env, "E_cap_max", "BatteryUpLimit", "energy_capacity")
        result = energy.copy()
        for column, bus in enumerate(buses):
            cap = _mapping_value(capacity, bus, _array_item(capacity, column, 1.0))
            cap_value = _scalar(cap, 1.0)
            if not math.isfinite(cap_value) or np.isclose(cap_value, 0.0):
                cap_value = 1.0
            result[:, column] /= cap_value
        return result
    if len(records.states) == 1:
        energy_now = _env_attr(records.env, "E")
        if energy_now is not None:
            result = np.full((1, len(buses)), np.nan, dtype=float)
            capacity = _env_attr(records.env, "E_cap_max", "BatteryUpLimit")
            for column, bus in enumerate(buses):
                value = _array_item(energy_now, column)
                cap = _mapping_value(capacity, bus, _array_item(capacity, column, 1.0))
                denominator = _scalar(cap, 1.0)
                result[0, column] = _scalar(value) / (
                    denominator if math.isfinite(denominator) and denominator else 1.0
                )
            return result
    return values


def _storage_demand(records: _Records, buses: List[Any], times: np.ndarray) -> np.ndarray:
    result = np.full((len(records.states), len(buses)), np.nan, dtype=float)
    for row, state in enumerate(records.states):
        demand = _field(state, ("demand_window", "demand", "Dem", "load"))
        for column, bus in enumerate(buses):
            value = np.nan
            if isinstance(demand, Mapping):
                nested = _mapping_value(demand, bus, _MISSING)
                if nested is not _MISSING:
                    value = _first_item(nested)
                if not _finite(value):
                    value = _pair_mapping_value(demand, bus, 0)
            elif demand is not None:
                value = _array_item(demand, column)
            if not _finite(value):
                value = _env_storage_demand(records.env, bus, times[row] if row < len(times) else row)
            result[row, column] = _scalar(value)
    return result


def _env_storage_demand(env: Any, bus: Any, time: float) -> float:
    demand = _env_attr(env, "demand", "PowerDemandAtBus")
    if not isinstance(demand, Mapping):
        return np.nan
    nested = _mapping_value(demand, bus, _MISSING)
    if nested is _MISSING:
        # Grid Storage stores flattened (bus, t) keys after configuration.
        value = _pair_mapping_value(demand, bus, int(round(time)))
        return _scalar(value)
    if isinstance(nested, Mapping):
        for candidate in (int(round(time)), int(round(time)) + 1):
            value = _mapping_value(nested, candidate, _MISSING)
            if value is not _MISSING:
                return _scalar(value)
    return _scalar(nested)


def _storage_component(
    records: _Records,
    buses: List[Any],
    state_aliases: Iterable[str],
    action_aliases: Iterable[str],
    flat_slice: Optional[Tuple[int, int]],
    times: np.ndarray,
) -> np.ndarray:
    state_values = _state_series(records.states, state_aliases, buses)
    if _has_finite(state_values):
        return state_values
    action_values = _action_series(records.actions, action_aliases, buses, records.env, flat_slice=flat_slice)
    if not _has_finite(action_values):
        return np.empty((0, len(buses)), dtype=float)
    aligned, _ = _align_transition_values(action_values, records, times)
    return aligned


def plot_grid_storage(
    data: Any = None,
    *,
    env: Any = None,
    state: Any = None,
    trace: Any = None,
    ax: Any = None,
    axes: Any = None,
    figsize: Tuple[float, float] = (9.0, 4.8),
    title: Optional[str] = None,
) -> Tuple[Any, Any]:
    """Render a Grid Integrated Energy Storage trajectory.

    State-of-charge values are taken from the normalized ``soc`` field used
    by ``BatteryOperationEnv``.  If a trace contains charge/discharge action
    components, their bus totals and demand are drawn on a secondary y-axis.
    An environment may be supplied as metadata for a state-only trace.
    """

    records = _resolve_source(data, env, state, trace)
    if not records.states and not records.actions:
        raise ValueError("Grid storage source contains no plottable records")
    axis = _resolve_axis(ax, axes)
    figure, axis = _prepare_axis(axis, figsize, "Grid storage operation", title)
    times = _time_values(records, "storage")
    if len(times) == 0:
        times = np.arange(max(len(records.actions), 1), dtype=float)

    buses = _storage_buses(records)
    soc = _storage_soc(records, buses) if buses else np.empty((0, 0))
    plotted = False
    if soc.ndim == 2 and soc.shape[0] == len(times):
        for column, bus in enumerate(buses):
            if _has_finite(soc[:, column]):
                axis.plot(times, soc[:, column], marker="o" if len(times) <= 24 else None, label=f"SOC — bus {bus}")
                plotted = True

    demand = _storage_demand(records, buses, times) if buses and records.states else np.empty((0, 0))
    generator_count = len(_sequence_attr(records.env, "Generators", "generators"))
    charge = (
        _storage_component(
            records,
            buses,
            ("charge", "charging", "pc"),
            ("charge", "charging", "pc"),
            (generator_count, generator_count + len(buses)),
            times,
        )
        if buses
        else np.empty((0, 0))
    )
    discharge = (
        _storage_component(
            records,
            buses,
            ("discharge", "discharging", "pd"),
            ("discharge", "discharging", "pd"),
            (generator_count + len(buses), generator_count + 2 * len(buses)),
            times,
        )
        if buses
        else np.empty((0, 0))
    )

    secondary = None
    secondary_items: List[Tuple[np.ndarray, str, str]] = []
    if demand.ndim == 2 and demand.shape[0] == len(times) and _has_finite(demand):
        secondary_items.append((_row_total(demand), "Total demand", "--"))
    if charge.size and charge.shape[0] == len(times) and _has_finite(charge):
        secondary_items.append((_row_total(charge), "Charge", "-"))
    if discharge.size and discharge.shape[0] == len(times) and _has_finite(discharge):
        secondary_items.append((_row_total(discharge), "Discharge", "-"))
    if secondary_items:
        secondary = _secondary_axis(axis)
        for values, label, linestyle in secondary_items:
            secondary.plot(times, values, linestyle=linestyle, linewidth=1.6, label=label)
        secondary.set_ylabel("Demand / storage power")
        plotted = True

    if not plotted:
        raise ValueError("Grid storage source has no recognizable SOC, demand, or storage action data")
    axis.set_ylabel("State of charge (normalized)")
    finite_soc = soc[np.isfinite(soc)] if soc.size else np.asarray([])
    if finite_soc.size and np.all((finite_soc >= 0) & (finite_soc <= 1)):
        axis.set_ylim(0.0, 1.0)
    _pad_single_point(axis, times)
    _combined_legend(axis, secondary)
    figure.tight_layout()
    return figure, axis


# ---------------------------------------------------------------------------
# Unit commitment
# ---------------------------------------------------------------------------


def _uc_generators(records: _Records) -> List[Any]:
    generators = _sequence_attr(records.env, "generators", "Generators")
    for state in records.states:
        for aliases in (("u", "commitment", "on_off", "status"), ("u_seq",), ("p", "power", "dispatch")):
            container = _field(state, aliases)
            if isinstance(container, Mapping):
                generators.extend(container.keys())
    for action in records.actions:
        for aliases in (("on_off", "commitment", "u"), ("power", "dispatch", "p")):
            container = _field(action, aliases)
            if isinstance(container, Mapping):
                generators.extend(container.keys())
    if not generators:
        n = _env_attr(records.env, "num_gen")
        if _finite(n):
            generators = list(range(int(_scalar(n))))
    return _unique(generators)


def _uc_state_component(
    states: List[Any],
    aliases: Iterable[str],
    generators: List[Any],
    *,
    sequence_first: bool = False,
) -> np.ndarray:
    result = np.full((len(states), len(generators)), np.nan, dtype=float)
    for row, state in enumerate(states):
        container = _field(state, aliases)
        if container is None and "u_seq" in tuple(aliases):
            container = _field(state, ("u_seq",))
        for column, generator in enumerate(generators):
            value = np.nan
            if isinstance(container, Mapping):
                value = _mapping_value(container, generator)
                if sequence_first and _to_numpy(value) is not None:
                    value = _first_item(value)
            else:
                value = _array_item(container, column)
            result[row, column] = _scalar(value)
    return result


def _uc_commitment(records: _Records, generators: List[Any]) -> np.ndarray:
    direct = _uc_state_component(records.states, ("u", "commitment", "on_off", "status"), generators)
    if _has_finite(direct):
        return direct
    return _uc_state_component(records.states, ("u_seq",), generators, sequence_first=True)


def _uc_demand_total(
    records: _Records,
    times: np.ndarray,
    *,
    allow_env_fallback: bool = True,
) -> np.ndarray:
    result = np.full(len(records.states), np.nan, dtype=float)
    for row, state in enumerate(records.states):
        demand = _field(state, ("demand", "load", "Dem", "D", "d_forecast", "D_forecast"))
        value = np.nan
        if demand is not None:
            if isinstance(demand, Mapping):
                value = sum(
                    _first_item(nested, 0.0)
                    for nested in demand.values()
                    if _finite(_first_item(nested, 0.0))
                )
            else:
                array = _to_numpy(demand)
                if array is not None and array.size:
                    if array.ndim >= 2:
                        # Native UC forecasts are (horizon, bus), so the
                        # first row is the demand for the current period and
                        # its columns are the bus demands to aggregate.
                        value = float(np.sum(array.reshape(array.shape[0], -1)[0]))
                    else:
                        value = float(np.sum(array.reshape(-1)))
        if not _finite(value) and allow_env_fallback:
            value = _env_uc_demand(records.env, times[row] if row < len(times) else row)
        result[row] = _scalar(value)
    return result


def _env_uc_demand(env: Any, time: float) -> float:
    demand = _env_attr(env, "deterministic_demand", "demand", "D_forecast")
    array = _to_numpy(demand)
    if array is None or array.size == 0:
        return np.nan
    if array.ndim >= 2:
        index = int(round(time))
        index = min(max(index, 0), array.shape[0] - 1)
        return float(np.sum(array[index]))
    return float(np.sum(array.reshape(-1)))


def _uc_action_component(
    records: _Records,
    generators: List[Any],
    aliases: Iterable[str],
    flat_slice: Tuple[int, int],
    times: np.ndarray,
    *,
    timing: str = "snapshot",
) -> np.ndarray:
    values = _action_series(records.actions, aliases, generators, records.env, flat_slice=flat_slice)
    if not _has_finite(values):
        return np.empty((0, len(generators)), dtype=float)
    if (
        timing == "served_period"
        and len(records.states) == len(records.actions) + 1
        and len(times) == len(records.states)
    ):
        # Action a_t serves period t; its matching post-action state is at
        # time t+1.  The caller plots these values at times[:-1].
        return values
    values, _ = _align_transition_values(values, records, times)
    return values


def _is_native_uc_environment(env: Any) -> bool:
    """Identify the repository's native UC environment through wrappers."""

    return any(
        candidate.__class__.__name__ == "UnitCommitmentMasterEnv"
        and getattr(candidate, "env_id", None) in {"UC-v0", "UC-v1"}
        for candidate in _env_chain(env)
    )


def plot_unit_commitment(
    data: Any = None,
    *,
    env: Any = None,
    state: Any = None,
    trace: Any = None,
    ax: Any = None,
    axes: Any = None,
    figsize: Tuple[float, float] = (9.0, 4.8),
    title: Optional[str] = None,
    timing: Optional[str] = None,
) -> Tuple[Any, Any]:
    """Render a Unit Commitment trajectory.

    Dispatch ``p`` is plotted in physical units when present.  The native
    state mapping stores the commitment history as ``u_seq``; its first value
    is the current on/off value and is plotted on a secondary y-axis.  For a
    trace that stores actions but not physical states, ``power`` and
    ``on_off`` action fields (or the standard flattened action layout) are
    used as a solver-free fallback.

    ``timing="served_period"`` aligns a post-action state at index ``t+1``
    with action ``t`` and demand from state ``t``.  This convention is selected
    automatically for the native Unit Commitment environment.  Generic state
    and trace inputs keep the historical snapshot alignment unless this option
    is explicitly requested.  A one-snapshot trace remains a snapshot: its
    state dispatch is labeled as prior-period (or initial) dispatch alongside
    the current demand forecast.
    """

    if timing not in (None, "snapshot", "served_period"):
        raise ValueError("timing must be None, 'snapshot', or 'served_period'")

    records = _resolve_source(data, env, state, trace)
    if timing is None:
        timing = "served_period" if _is_native_uc_environment(records.env) else "snapshot"
    if not records.states and not records.actions:
        raise ValueError("Unit commitment source contains no plottable records")
    axis = _resolve_axis(ax, axes)
    figure, axis = _prepare_axis(axis, figsize, "Unit commitment", title)
    times = _time_values(records, "unit_commitment")
    if len(times) == 0:
        times = np.arange(max(len(records.actions), 1), dtype=float)

    generators = _uc_generators(records)
    count = len(generators)
    dispatch = _uc_state_component(records.states, ("p", "power", "dispatch", "generation"), generators)
    dispatch_from_actions = False
    if not _has_finite(dispatch) and count:
        dispatch = _uc_action_component(
            records,
            generators,
            ("power", "dispatch", "p"),
            (count, 2 * count),
            times,
            timing=timing,
        )
        dispatch_from_actions = _has_finite(dispatch)
    commitment = _uc_commitment(records, generators) if count else np.empty((0, 0))
    commitment_from_actions = False
    if not _has_finite(commitment) and count:
        commitment = _uc_action_component(
            records,
            generators,
            ("on_off", "commitment", "u"),
            (0, count),
            times,
            timing=timing,
        )
        commitment_from_actions = _has_finite(commitment)

    demand = (
        _uc_demand_total(
            records,
            times,
            allow_env_fallback=timing != "served_period",
        )
        if records.states
        else np.asarray([])
    )
    served_transition = timing == "served_period" and len(records.states) > 1
    if served_transition:
        plot_times = times[:-1]
        if dispatch_from_actions and len(dispatch) == len(plot_times):
            plot_dispatch = dispatch
        else:
            plot_dispatch = dispatch[1:] if len(dispatch) == len(times) else dispatch[: len(plot_times)]
        if commitment_from_actions and len(commitment) == len(plot_times):
            plot_commitment = commitment
        else:
            plot_commitment = (
                commitment[1:]
                if len(commitment) == len(times)
                else commitment[: len(plot_times)]
            )
        plot_demand = demand[:-1] if len(demand) == len(times) else demand[: len(plot_times)]
        dispatch_label = "Action dispatch" if dispatch_from_actions else "Served dispatch"
        commitment_label = "Action on/off" if commitment_from_actions else "Served on/off"
        demand_label = "Demand served"
    else:
        plot_times = times
        plot_dispatch = dispatch
        plot_commitment = commitment
        plot_demand = demand
        if timing == "served_period" and len(records.states) == 1:
            snapshot_time = float(times[0]) if len(times) else 0.0
            state_prefix = "Previous" if snapshot_time > 0 else "Initial"
            dispatch_label = "Action dispatch" if dispatch_from_actions else f"{state_prefix} dispatch"
            commitment_label = "Action on/off" if commitment_from_actions else f"{state_prefix} on/off"
            demand_label = "Current demand forecast"
        else:
            dispatch_label = "Dispatch"
            commitment_label = "On/off"
            demand_label = "Total demand"

    plotted = False
    if plot_dispatch.ndim == 2 and plot_dispatch.shape[0] == len(plot_times):
        for column, generator in enumerate(generators):
            if _has_finite(plot_dispatch[:, column]):
                axis.plot(
                    plot_times,
                    plot_dispatch[:, column],
                    label=f"{dispatch_label} — generator {generator}",
                )
                plotted = True
    if _has_finite(plot_demand) and len(plot_demand) == len(plot_times):
        axis.plot(
            plot_times,
            plot_demand,
            linestyle="--",
            linewidth=1.8,
            label=demand_label,
        )
        plotted = True

    secondary = None
    if (
        plot_commitment.ndim == 2
        and plot_commitment.shape[0] == len(plot_times)
        and _has_finite(plot_commitment)
    ):
        secondary = _secondary_axis(axis)
        for column, generator in enumerate(generators):
            if _has_finite(plot_commitment[:, column]):
                secondary.step(
                    plot_times,
                    plot_commitment[:, column],
                    where="post",
                    linestyle=":",
                    label=f"{commitment_label} — generator {generator}",
                )
        secondary.set_ylabel("Commitment (0/1)")
        secondary.set_ylim(-0.05, 1.05)
        plotted = True

    if not plotted:
        raise ValueError("Unit commitment source has no recognizable dispatch, demand, or commitment data")
    axis.set_ylabel("Generator dispatch / demand")
    _pad_single_point(axis, plot_times)
    _combined_legend(axis, secondary)
    figure.tight_layout()
    return figure, axis


# Friendly aliases for callers that prefer renderer terminology or common
# environment abbreviations.  The canonical documented names are plot_*.
render_generation_expansion = plot_generation_expansion
render_grid_storage = plot_grid_storage
render_unit_commitment = plot_unit_commitment
plot_gtep = plot_generation_expansion
plot_grid = plot_grid_storage
plot_storage = plot_grid_storage
plot_uc = plot_unit_commitment
render_gtep = plot_generation_expansion
render_storage = plot_grid_storage
render_uc = plot_unit_commitment
