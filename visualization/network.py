"""Solver-free visualizations for SafeOR-Gym network environments.

The functions in this module deliberately depend only on NumPy and Matplotlib.
They do not instantiate an optimizer, inspect a solver model, or call
``matplotlib.pyplot.show``.  A renderer accepts either an environment, a state
mapping, or a recorded transition trace.  The trace formats are intentionally
permissive so that a small log collected by a training loop is enough to make a
diagnostic figure::

    trace = {
        "states": states,
        "rewards": rewards,
        "costs": costs,
    }
    fig, axes = plot_rtn(trace, env=env)  # ``env`` may also be metadata in a
                                         # caller-owned wrapper.

The public renderers return ``(Figure, axes)``.  ``axes`` is a dictionary with
the keys ``network``, ``inventory``, ``flow``, ``demand``, and ``performance``.
The dictionary is useful for adding annotations in notebooks while keeping
the common ``fig, axes = ...`` calling convention.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch
import numpy as np


_MISSING = object()


@dataclass
class _NormalizedTrace:
    """Internal, renderer-neutral representation of a trajectory."""

    time: np.ndarray = field(default_factory=lambda: np.array([0.0]))
    current_time: float = 0.0
    inventories: Dict[str, np.ndarray] = field(default_factory=dict)
    pipeline: Dict[str, np.ndarray] = field(default_factory=dict)
    pending: Dict[str, np.ndarray] = field(default_factory=dict)
    demand: Dict[str, np.ndarray] = field(default_factory=dict)
    forecast: Dict[str, np.ndarray] = field(default_factory=dict)
    backlog: Dict[str, np.ndarray] = field(default_factory=dict)
    rewards: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    costs: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    topology: List[Tuple[str, str]] = field(default_factory=list)
    node_labels: Dict[str, str] = field(default_factory=dict)
    node_categories: Dict[str, str] = field(default_factory=dict)
    process_edges: List[Tuple[str, str, str, float]] = field(default_factory=list)
    task_labels: List[str] = field(default_factory=list)
    resource_labels: List[str] = field(default_factory=list)


@dataclass
class _RawTrace:
    """The small amount of structure extracted from a user-supplied trace."""

    states: Optional[List[Any]] = None
    rewards: Any = None
    costs: Any = None
    actions: Any = None
    times: Any = None


def _lookup(source: Any, names: Iterable[str], default: Any = None) -> Any:
    """Read the first matching mapping key or object attribute."""

    if source is None:
        return default

    names = tuple(names)
    if isinstance(source, Mapping):
        for name in names:
            if name in source:
                return source[name]
        lowered = {str(key).lower(): key for key in source}
        for name in names:
            key = lowered.get(str(name).lower())
            if key is not None:
                return source[key]

    for name in names:
        if hasattr(source, name):
            return getattr(source, name)
    return default


def _as_array(values: Any, dtype: Any = float) -> Optional[np.ndarray]:
    """Convert tensors and array-like values without requiring torch."""

    if values is None:
        return None
    if hasattr(values, "detach"):
        values = values.detach()
    if hasattr(values, "cpu"):
        values = values.cpu()
    if hasattr(values, "numpy"):
        try:
            values = values.numpy()
        except (TypeError, ValueError):
            pass
    try:
        return np.asarray(values, dtype=dtype)
    except (TypeError, ValueError):
        return None


def _label(value: Any) -> str:
    """Produce stable, readable labels for numeric and tuple network keys."""

    if isinstance(value, tuple):
        return "(" + ", ".join(_label(item) for item in value) + ")"
    if isinstance(value, list):
        return "(" + ", ".join(_label(item) for item in value) + ")"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _finite(values: Any) -> np.ndarray:
    """Return a one-dimensional finite float array, or an empty array."""

    array = _as_array(values)
    if array is None:
        return np.array([], dtype=float)
    array = np.asarray(array, dtype=float).reshape(-1)
    return array


def _scalarize(values: Any, *, reducer: str = "sum") -> float:
    """Turn a scalar or a pending-output vector into one plotting value."""

    array = _finite(values)
    if array.size == 0:
        return float("nan")
    if reducer == "first":
        return float(array[0])
    return float(np.nansum(array))


def _history(values: Any, *, reducer: str = "sum") -> np.ndarray:
    """Convert a scalar/vector/matrix history to one value per first axis row."""

    array = _as_array(values)
    if array is None:
        return np.array([], dtype=float)
    array = np.asarray(array, dtype=float)
    if array.ndim == 0:
        return array.reshape(1)
    if array.ndim == 1:
        return array.astype(float, copy=False)
    array = array.reshape(array.shape[0], -1)
    if reducer == "first":
        return array[:, 0]
    return np.nansum(array, axis=1)


def _snapshot_mapping(values: Any, labels: Optional[Sequence[Any]] = None) -> Dict[str, float]:
    """Read a single state snapshot as ``label -> scalar`` values."""

    result: Dict[str, float] = {}
    if isinstance(values, Mapping):
        for key, value in values.items():
            scalar = _scalarize(value)
            if np.isfinite(scalar):
                result[_label(key)] = scalar
        return result

    array = _finite(values)
    if array.size == 0:
        return result
    if labels is None:
        labels = ["series"] if array.size == 1 else [str(index) for index in range(array.size)]
    for index, name in enumerate(labels):
        if index >= array.size:
            break
        result[_label(name)] = float(array[index])
    return result


def _history_mapping(values: Any, labels: Optional[Sequence[Any]] = None) -> Dict[str, np.ndarray]:
    """Read a mapping or a time-by-series matrix as plotting histories."""

    result: Dict[str, np.ndarray] = {}
    if isinstance(values, Mapping):
        for key, value in values.items():
            array = _history(value)
            if array.size:
                result[_label(key)] = array
        return result

    array = _as_array(values)
    if array is None:
        return result
    array = np.asarray(array, dtype=float)
    if array.ndim == 0:
        return {"series": array.reshape(1)}
    if array.ndim == 1:
        if labels is not None and len(labels) == array.size:
            return {
                _label(name): np.array([float(value)], dtype=float)
                for name, value in zip(labels, array)
            }
        return {"series": array}

    matrix = array.reshape(array.shape[0], -1)
    if labels is None or len(labels) != matrix.shape[1]:
        labels = [str(index) for index in range(matrix.shape[1])]
    for index, name in enumerate(labels):
        result[_label(name)] = matrix[:, index]
    return result


def _combine_series(target: Dict[str, np.ndarray], source: Mapping[str, Any], prefix: str = "") -> None:
    """Add source series while preserving duplicate meanings in a legend."""

    for key, values in source.items():
        name = f"{prefix}{key}" if prefix else str(key)
        target[name] = _history(values)


def _is_sequence_of_records(value: Any) -> bool:
    return (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes, bytearray, np.ndarray))
    )


def _record_state(record: Any) -> Any:
    """Extract a state/observation from a mapping or a Gym-like transition."""

    if isinstance(record, Mapping):
        state = _lookup(record, ("state", "observation", "obs", "dict_state"), _MISSING)
        if state is not _MISSING:
            return state
        info = _lookup(record, ("info",), None)
        if isinstance(info, Mapping):
            state = _lookup(info, ("dict_state", "state", "observation"), _MISSING)
            if state is not _MISSING:
                return state
        return record

    if isinstance(record, (tuple, list)) and record:
        return record[0]
    return record


def _record_metric(record: Any, names: Sequence[str], tuple_index: Optional[int] = None) -> Any:
    if isinstance(record, Mapping):
        value = _lookup(record, names, _MISSING)
        if value is not _MISSING:
            return value
        info = _lookup(record, ("info",), None)
        if isinstance(info, Mapping):
            value = _lookup(info, names, _MISSING)
            if value is not _MISSING:
                return value
    if tuple_index is not None and isinstance(record, (tuple, list)) and len(record) > tuple_index:
        return record[tuple_index]
    return None


def _unpack_trace(source: Any) -> _RawTrace:
    """Accept common dict-of-arrays, list-of-records, and state formats."""

    if source is None:
        return _RawTrace()

    if isinstance(source, Mapping):
        states = _lookup(source, ("states", "state_history", "observations"), _MISSING)
        transitions = _lookup(source, ("transitions", "records", "trajectory"), _MISSING)
        rewards = _lookup(source, ("rewards", "reward", "return"), None)
        costs = _lookup(source, ("costs", "cost", "constraint_cost"), None)
        actions = _lookup(source, ("actions", "action_history"), None)
        times = _lookup(source, ("time", "times", "timesteps"), None)

        if states is _MISSING and transitions is not _MISSING:
            states = [_record_state(record) for record in transitions]
            if rewards is None:
                rewards = [_record_metric(record, ("reward", "rewards"), 1) for record in transitions]
            if costs is None:
                costs = [
                    _record_metric(record, ("cost", "costs", "constraint_cost"), 2)
                    for record in transitions
                ]
            if actions is None:
                actions = [_lookup(record, ("action",), None) for record in transitions]
        elif states is _MISSING:
            # A mapping containing inventory/pipeline keys is a single state;
            # a mapping containing only metrics is still a valid empty trace.
            state_keys = (
                "on_hand_inventory",
                "inventory",
                "inventories",
                "pipeline_inventory",
                "pipeline",
                "pending_outputs",
                "demand",
                "demand_window",
                "forecast",
            )
            states = [source] if any(_lookup(source, (key,), _MISSING) is not _MISSING for key in state_keys) else None
        else:
            states = list(states)

        return _RawTrace(states=states, rewards=rewards, costs=costs, actions=actions, times=times)

    if _is_sequence_of_records(source):
        records = list(source)
        states = [_record_state(record) for record in records]
        rewards = [_record_metric(record, ("reward", "rewards"), 1) for record in records]
        # Six-tuples are used by the SafeOR CMDP wrappers as
        # (obs, reward, cost, terminated, truncated, info).  Five-tuples are
        # Gym's (obs, reward, terminated, truncated, info).
        costs = [
            _record_metric(
                record,
                ("cost", "costs", "constraint_cost"),
                2 if isinstance(record, (tuple, list)) and len(record) >= 6 else None,
            )
            for record in records
        ]
        actions = [_lookup(record, ("action",), None) if isinstance(record, Mapping) else None for record in records]
        return _RawTrace(states=states, rewards=rewards, costs=costs, actions=actions)

    return _RawTrace(states=[source])


def _environment(source: Any) -> Any:
    """Find optional environment metadata wrapped around a trace."""

    if source is None:
        return None
    candidate = _lookup(source, ("env", "environment", "source_env"), _MISSING)
    if candidate is not _MISSING:
        return candidate
    if any(hasattr(source, name) for name in ("main_nodes", "resources", "task_names", "I")):
        return source
    return None


def _labels_from_env(env: Any, names: Sequence[str], fallback: Sequence[Any]) -> List[Any]:
    labels = _lookup(env, names, None)
    if labels is None:
        return list(fallback)
    if isinstance(labels, Mapping):
        return list(labels.keys())
    try:
        return list(labels)
    except TypeError:
        return list(fallback)


def _metric_array(values: Any) -> np.ndarray:
    """Read numeric metrics and drop unavailable entries only at plot time."""

    if values is None:
        return np.array([], dtype=float)
    if isinstance(values, Mapping):
        # A metric mapping is most useful as its total per period.
        arrays = [_history(value) for value in values.values()]
        arrays = [array for array in arrays if array.size]
        if not arrays:
            return np.array([], dtype=float)
        size = max(array.size for array in arrays)
        result = np.zeros(size, dtype=float)
        for array in arrays:
            result[-array.size :] += array
        return result
    if _is_sequence_of_records(values):
        numeric = []
        for value in values:
            array = _finite(value)
            numeric.append(float(array[0]) if array.size else np.nan)
        return np.asarray(numeric, dtype=float)
    return _history(values)


def _state_time(states: Optional[List[Any]], provided: Any, default_current: float = 0.0) -> Tuple[np.ndarray, float]:
    if provided is not None:
        array = _finite(provided)
        if array.size:
            return array, float(array[-1])
    if states:
        values = []
        for index, state in enumerate(states):
            value = _lookup(state, ("t", "time", "step", "period"), _MISSING)
            if value is _MISSING:
                value = index
            scalar = _scalarize(value, reducer="first")
            values.append(scalar if np.isfinite(scalar) else float(index))
        array = np.asarray(values, dtype=float)
        return array, float(array[-1])
    return np.array([float(default_current)], dtype=float), float(default_current)


def _series_value(state: Any, names: Sequence[str]) -> Any:
    return _lookup(state, names, _MISSING)


def _collect_snapshot_histories(
    states: Optional[List[Any]],
    names: Sequence[str],
    labels: Optional[Sequence[Any]] = None,
    *,
    reducer: str = "sum",
) -> Dict[str, np.ndarray]:
    """Collect scalar values from a sequence of nested state snapshots."""

    if not states:
        return {}

    snapshots: List[Dict[str, float]] = []
    keys: List[str] = []
    for state in states:
        value = _series_value(state, names)
        if value is _MISSING:
            snapshot = {}
        elif isinstance(value, Mapping):
            snapshot = {}
            for key, item in value.items():
                scalar = _scalarize(item, reducer=reducer)
                if np.isfinite(scalar):
                    snapshot[_label(key)] = scalar
        else:
            array = _finite(value)
            if array.size and labels is not None and len(labels) == array.size:
                snapshot = {
                    _label(name): float(item)
                    for name, item in zip(labels, array)
                }
            elif array.size:
                snapshot = {"series": _scalarize(array, reducer=reducer)}
            else:
                snapshot = {}
        snapshots.append(snapshot)
        for key in snapshot:
            if key not in keys:
                keys.append(key)

    result: Dict[str, np.ndarray] = {}
    for key in keys:
        result[key] = np.asarray([snapshot.get(key, np.nan) for snapshot in snapshots], dtype=float)
    return result


def _decode_process_observation(observation: Any, env: Any) -> Optional[Dict[str, Dict[str, float]]]:
    """Decode the flattened RTN/STN observation when environment metadata exists."""

    array = _finite(observation)
    if array.size == 0 or env is None:
        return None
    resources = _labels_from_env(env, ("resources",), [])
    pending_resources = _labels_from_env(env, ("pending_resources",), [])
    max_tau = _lookup(env, ("max_tau",), 0)
    products = _labels_from_env(env, ("products",), [])
    horizon = _lookup(env, ("T", "num_periods"), 0)
    try:
        max_tau = int(max_tau)
        horizon = int(horizon)
    except (TypeError, ValueError):
        return None
    if not resources:
        return None
    pending_size = max_tau * len(pending_resources)
    demand_size = horizon * len(products)
    if array.size < len(resources):
        return None

    inventory = _snapshot_mapping(array[: len(resources)], resources)
    pending = {}
    start = len(resources)
    stop = min(array.size, start + pending_size)
    if pending_resources and stop > start:
        pending_array = array[start:stop]
        pending_array = np.pad(pending_array, (0, max(0, pending_size - pending_array.size)))
        pending_array = pending_array.reshape(max_tau, len(pending_resources)) if max_tau else np.empty((0, len(pending_resources)))
        for column, name in enumerate(pending_resources):
            pending[_label(name)] = float(np.nansum(pending_array[:, column]))

    forecast = {}
    start = len(resources) + pending_size
    stop = min(array.size, start + demand_size)
    if products and stop > start:
        demand_array = array[start:stop]
        demand_array = np.pad(demand_array, (0, max(0, demand_size - demand_array.size)))
        demand_array = demand_array.reshape(horizon, len(products)) if horizon else np.empty((0, len(products)))
        # The first row is the demand visible at the current period in the
        # flattened observation; later rows are the look-ahead forecast.
        for column, name in enumerate(products):
            if demand_array.shape[0]:
                forecast[_label(name)] = float(demand_array[0, column])

    return {"inventory": inventory, "pending": pending, "forecast": forecast}


def _process_state_snapshots(
    states: Optional[List[Any]],
    env: Any,
    labels: Sequence[Any],
    products: Sequence[Any],
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray]:
    """Collect process-network state arrays, including flattened observations."""

    inventories: Dict[str, np.ndarray] = {}
    pending: Dict[str, np.ndarray] = {}
    forecast: Dict[str, np.ndarray] = {}
    if not states:
        return inventories, pending, forecast, np.array([], dtype=float)

    inventory_rows: List[Dict[str, float]] = []
    pending_rows: List[Dict[str, float]] = []
    forecast_rows: List[Dict[str, float]] = []
    for state in states:
        decoded = None
        if not isinstance(state, Mapping):
            decoded = _decode_process_observation(state, env)
        elif _lookup(state, ("inventory", "inventories"), _MISSING) is _MISSING:
            decoded = _decode_process_observation(state, env)

        if decoded is not None:
            inventory_rows.append(decoded["inventory"])
            pending_rows.append(decoded["pending"])
            forecast_rows.append(decoded["forecast"])
            continue

        inventory_value = _lookup(state, ("inventory", "inventories", "on_hand_inventory"), _MISSING)
        pending_value = _lookup(state, ("pending_outputs", "pending", "pipeline", "pipeline_inventory"), _MISSING)
        forecast_value = _lookup(state, ("forecast", "demand_window"), _MISSING)
        inventory_rows.append(
            _snapshot_mapping(inventory_value if inventory_value is not _MISSING else {}, labels)
        )
        pending_rows.append(
            _snapshot_mapping(pending_value if pending_value is not _MISSING else {})
        )
        forecast_rows.append(
            _snapshot_mapping(forecast_value if forecast_value is not _MISSING else {}, products)
        )

    def rows_to_series(rows: List[Dict[str, float]]) -> Dict[str, np.ndarray]:
        keys: List[str] = []
        for row in rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
        return {
            key: np.asarray([row.get(key, np.nan) for row in rows], dtype=float)
            for key in keys
        }

    inventories = rows_to_series(inventory_rows)
    pending = rows_to_series(pending_rows)
    forecast = rows_to_series(forecast_rows)
    return inventories, pending, forecast, np.array([], dtype=float)


def _supply_topology(env: Any, source: Any) -> Tuple[List[Tuple[str, str]], Dict[str, str], Dict[str, str]]:
    edges: List[Tuple[str, str]] = []
    labels: Dict[str, str] = {}
    categories: Dict[str, str] = {}
    j_out = _lookup(env, ("j_out", "edges", "network_edges"), None)
    if j_out is None and isinstance(source, Mapping):
        j_out = _lookup(source, ("j_out", "edges", "network_edges"), None)

    if isinstance(j_out, Mapping):
        for raw_node, successors in j_out.items():
            node = _label(raw_node)
            if isinstance(successors, Mapping):
                successors = successors.keys()
            if not isinstance(successors, Sequence) or isinstance(successors, (str, bytes)):
                successors = [successors]
            for successor in successors:
                edges.append((node, _label(successor)))

    main_nodes = _labels_from_env(env, ("main_nodes",), [])
    raw_distributors = _labels_from_env(env, ("raw_distributors",), [])
    num_markets = _lookup(env, ("num_markets",), None)
    num_retailers = _lookup(env, ("num_retailers",), None)
    num_distributors = _lookup(env, ("num_distributors",), None)
    num_producers = _lookup(env, ("num_producers",), None)
    if all(value is not None for value in (num_markets, num_retailers, num_distributors, num_producers)):
        try:
            num_markets = int(num_markets)
            num_retailers = int(num_retailers)
            num_distributors = int(num_distributors)
            num_producers = int(num_producers)
            for node in range(num_markets):
                categories[str(node)] = "market"
            start = num_markets
            for node in range(start, start + num_retailers):
                categories[str(node)] = "retailer"
            start += num_retailers
            for node in range(start, start + num_distributors):
                categories[str(node)] = "distributor"
            start += num_distributors
            for node in range(start, start + num_producers):
                categories[str(node)] = "producer"
            for raw in raw_distributors:
                categories[_label(raw)] = "raw supplier"
        except (TypeError, ValueError):
            pass

    all_nodes = []
    for edge in edges:
        for node in edge:
            if node not in all_nodes:
                all_nodes.append(node)
    for node in main_nodes + raw_distributors:
        node_label = _label(node)
        if node_label not in all_nodes:
            all_nodes.append(node_label)
    for node in all_nodes:
        labels.setdefault(node, node)
        categories.setdefault(node, "node")
    return edges, labels, categories


def _parse_task_stoich(env: Any, source: Any) -> Tuple[List[str], List[str], List[Dict[str, float]], List[List[str]]]:
    task_names = _labels_from_env(env, ("task_names",), [])
    resources = _labels_from_env(env, ("resources",), [])
    stoichs = _lookup(env, ("task_stoichs",), None)
    equipments = _lookup(env, ("task_equipments",), None)
    tasks_dict = _lookup(env, ("tasks_dict", "tasks"), None)

    if not task_names and isinstance(tasks_dict, Mapping):
        task_names = list(tasks_dict.keys())
    if isinstance(stoichs, Sequence) and not isinstance(stoichs, (str, bytes)):
        normalized_stoichs = []
        for item in stoichs:
            normalized_stoichs.append(
                {str(key): float(value) for key, value in item.items()}
                if isinstance(item, Mapping)
                else {}
            )
    else:
        normalized_stoichs = []

    normalized_equipments: List[List[str]] = []
    if isinstance(equipments, Sequence) and not isinstance(equipments, (str, bytes)):
        for item in equipments:
            if isinstance(item, Mapping):
                normalized_equipments.append([_label(value) for value in item.values()])
            elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
                normalized_equipments.append([_label(value) for value in item])
            else:
                normalized_equipments.append([])

    if not normalized_stoichs and isinstance(tasks_dict, Mapping):
        for task_name in task_names:
            task = tasks_dict.get(task_name, {})
            stoich: Dict[str, float] = {}
            for field_name, amount_name, sign in (
                ("raws", "raw_dist", -1.0),
                ("int_react", "int_react_dist", -1.0),
                ("int_prod", "int_prod_dist", 1.0),
                ("prods", "prod_dist", 1.0),
            ):
                names = task.get(field_name, {})
                amounts = task.get(amount_name, {})
                if isinstance(names, Mapping):
                    for resource in names.values():
                        key = _label(resource)
                        try:
                            amount = float(amounts.get(resource, amounts.get(key, 0.0)))
                        except (TypeError, ValueError):
                            amount = 0.0
                        stoich[key] = stoich.get(key, 0.0) + sign * amount
            normalized_stoichs.append(stoich)
            equip_values = task.get("equipments", {})
            if isinstance(equip_values, Mapping):
                normalized_equipments.append([_label(value) for value in equip_values.values()])
            else:
                normalized_equipments.append([])

    while len(normalized_stoichs) < len(task_names):
        normalized_stoichs.append({})
    while len(normalized_equipments) < len(task_names):
        normalized_equipments.append([])

    if not resources:
        discovered = []
        for stoich in normalized_stoichs:
            for key in stoich:
                if key not in discovered:
                    discovered.append(key)
        for equipment_list in normalized_equipments:
            for key in equipment_list:
                if key not in discovered:
                    discovered.append(key)
        resources = discovered
    return (
        [_label(name) for name in task_names],
        [_label(name) for name in resources],
        normalized_stoichs,
        normalized_equipments,
    )


def _process_network(env: Any, source: Any) -> Tuple[List[Tuple[str, str, str, float]], List[str], List[str]]:
    task_names, resources, stoichs, equipments = _parse_task_stoich(env, source)
    edges: List[Tuple[str, str, str, float]] = []
    for index, task_name in enumerate(task_names):
        stoich = stoichs[index] if index < len(stoichs) else {}
        for resource, amount in stoich.items():
            try:
                amount = float(amount)
            except (TypeError, ValueError):
                continue
            if amount < 0:
                edges.append((_label(resource), task_name, "input", abs(amount)))
            elif amount > 0:
                edges.append((task_name, _label(resource), "output", abs(amount)))
        for equipment in equipments[index] if index < len(equipments) else []:
            if (_label(equipment), task_name, "input", 1.0) not in edges:
                edges.append((_label(equipment), task_name, "input", 1.0))
    return edges, task_names, resources


def _normalize_supply(source: Any, trace_source: Any = None) -> _NormalizedTrace:
    env = _environment(source)
    if env is None and trace_source is not None:
        env = _environment(trace_source)
    raw = _unpack_trace(trace_source if trace_source is not None else source)
    result = _NormalizedTrace()

    env_current = _lookup(env, ("t", "time", "step"), 0)
    try:
        env_current = float(env_current)
    except (TypeError, ValueError):
        env_current = 0.0
    result.time, result.current_time = _state_time(raw.states, raw.times, env_current)

    main_nodes = _labels_from_env(env, ("main_nodes",), [])
    if not main_nodes:
        main_nodes = _labels_from_env(source, ("main_nodes",), [])
    inventory_array = _as_array(_lookup(env, ("I", "inventory_history", "inventories"), None))

    if trace_source is None and inventory_array is not None and inventory_array.ndim >= 2:
        matrix = inventory_array.reshape(inventory_array.shape[0], -1)
        labels = main_nodes if len(main_nodes) == matrix.shape[1] else list(range(matrix.shape[1]))
        result.inventories = _history_mapping(matrix, labels)
        result.time = np.arange(matrix.shape[0], dtype=float)
        result.current_time = min(env_current, float(matrix.shape[0] - 1))
    else:
        result.inventories = _collect_snapshot_histories(raw.states, ("on_hand_inventory", "inventory", "inventories"), main_nodes)
        if not result.inventories:
            snapshot = _snapshot_mapping(_lookup(source, ("on_hand_inventory", "inventory", "inventories"), None), main_nodes)
            result.inventories = {key: np.array([value], dtype=float) for key, value in snapshot.items()}

    pipeline_array = _lookup(env, ("Tt", "pipeline_history"), None)
    if trace_source is None and isinstance(pipeline_array, Mapping):
        result.pipeline = _history_mapping(pipeline_array)
    else:
        result.pipeline = _collect_snapshot_histories(
            raw.states,
            ("pipeline_inventory", "pipeline", "pipeline_outputs"),
            reducer="sum",
        )
        if not result.pipeline:
            snapshot = _snapshot_mapping(_lookup(source, ("pipeline_inventory", "pipeline"), None))
            result.pipeline = {key: np.array([value], dtype=float) for key, value in snapshot.items()}

    demand = _lookup(env, ("demand",), None)
    forecast = _lookup(env, ("Dd", "forecast", "demand_forecast"), None)
    if trace_source is None and isinstance(demand, Mapping):
        result.demand = _history_mapping(demand)
    else:
        result.demand = _collect_snapshot_histories(raw.states, ("demand",), reducer="first")
    if trace_source is None and isinstance(forecast, Mapping):
        result.forecast = _history_mapping(forecast)
        if not any(np.any(np.isfinite(values) & (values != 0)) for values in result.forecast.values()):
            result.forecast = {}
    else:
        result.forecast = _collect_snapshot_histories(
            raw.states,
            ("forecast", "demand_window"),
            reducer="first",
        )

    result.backlog = _collect_snapshot_histories(raw.states, ("backlog",), reducer="sum")
    if trace_source is None:
        backlog_history = _lookup(env, ("Bb", "backlog_history"), None)
        if isinstance(backlog_history, Mapping):
            result.backlog = _history_mapping(backlog_history)

    rewards = _metric_array(raw.rewards)
    costs = _metric_array(raw.costs)
    if rewards.size == 0:
        rewards = _metric_array(_lookup(env, ("reward_history", "rewards"), None))
    if costs.size == 0:
        costs = _metric_array(_lookup(env, ("cost_history", "costs"), None))
    if rewards.size == 0:
        scalar = _lookup(env, ("reward",), None)
        if scalar is not None:
            rewards = np.array([_scalarize(scalar, reducer="first")], dtype=float)
    if costs.size == 0:
        scalar = _lookup(env, ("cost",), None)
        if scalar is not None:
            costs = np.array([_scalarize(scalar, reducer="first")], dtype=float)
    result.rewards, result.costs = rewards, costs

    result.topology, result.node_labels, result.node_categories = _supply_topology(env, source)
    return result


def _pending_from_queue(env: Any) -> Dict[str, np.ndarray]:
    queue = _lookup(env, ("delayed_production_queue", "pending_queue"), None)
    current = _lookup(env, ("t", "time", "step"), 0)
    try:
        current = float(current)
    except (TypeError, ValueError):
        current = 0.0
    values: Dict[str, float] = {}
    if isinstance(queue, Mapping):
        for delivery_time, entries in queue.items():
            try:
                offset = int(float(delivery_time) - current)
            except (TypeError, ValueError):
                offset = 0
            if offset <= 0:
                continue
            if isinstance(entries, Mapping):
                entries = entries.items()
            if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
                entries = [entries]
            for entry in entries:
                if isinstance(entry, Mapping):
                    resource = _lookup(entry, ("resource", "res", "name"), "pending")
                    amount = _lookup(entry, ("amount", "quantity", "value"), 0.0)
                elif isinstance(entry, (tuple, list)) and len(entry) >= 2:
                    resource, amount = entry[0], entry[1]
                else:
                    continue
                try:
                    values[f"{_label(resource)} @ +{offset}"] = values.get(
                        f"{_label(resource)} @ +{offset}", 0.0
                    ) + float(amount)
                except (TypeError, ValueError):
                    pass
    return {key: np.array([value], dtype=float) for key, value in values.items()}


def _normalize_process(source: Any, trace_source: Any = None, kind: str = "RTN") -> _NormalizedTrace:
    env = _environment(source)
    if env is None and trace_source is not None:
        env = _environment(trace_source)
    raw = _unpack_trace(trace_source if trace_source is not None else source)
    result = _NormalizedTrace()
    env_current = _lookup(env, ("t", "time", "step"), 0)
    try:
        env_current = float(env_current)
    except (TypeError, ValueError):
        env_current = 0.0
    result.time, result.current_time = _state_time(raw.states, raw.times, env_current)

    resources = _labels_from_env(env, ("resources",), [])
    products = _labels_from_env(env, ("products",), [])
    if not resources:
        resources = _labels_from_env(source, ("resources",), [])
    if not products:
        products = _labels_from_env(source, ("products",), [])

    inventory_history = _lookup(env, ("inventory_history", "inventories_history"), None)
    if trace_source is None and inventory_history is not None:
        result.inventories = _history_mapping(inventory_history, resources)
    elif trace_source is None:
        current_inventory = _lookup(env, ("inventory",), None)
        snapshot = _snapshot_mapping(current_inventory, resources)
        result.inventories = {key: np.array([value], dtype=float) for key, value in snapshot.items()}
    else:
        result.inventories, result.pending, result.forecast, _ = _process_state_snapshots(
            raw.states, env, resources, products
        )

    pending_history = _lookup(env, ("pending_history", "pending_outputs_history"), None)
    if trace_source is None and pending_history is not None:
        pending_labels = _labels_from_env(env, ("pending_resources",), [])
        result.pending = _history_mapping(pending_history, pending_labels)
    elif trace_source is None:
        pending_outputs = _lookup(env, ("pending_outputs", "pending", "pipeline"), None)
        if pending_outputs is not None:
            snapshot = _snapshot_mapping(pending_outputs)
            result.pending = {key: np.array([value], dtype=float) for key, value in snapshot.items()}
        if not result.pending:
            result.pending = _pending_from_queue(env)

    demand = _lookup(env, ("demand",), None)
    if trace_source is None and isinstance(demand, Mapping):
        result.demand = _history_mapping(demand)
    elif trace_source is not None:
        result.demand = _collect_snapshot_histories(raw.states, ("demand",), products, reducer="first")

    if trace_source is None:
        forecast = _lookup(env, ("forecast", "demand_forecast", "demand_window"), None)
        if isinstance(forecast, Mapping):
            result.forecast = _history_mapping(forecast)
        elif forecast is not None:
            snapshot = _snapshot_mapping(forecast, products)
            result.forecast = {key: np.array([value], dtype=float) for key, value in snapshot.items()}
    # When a flattened observation is used, the first decoded row is the
    # current demand estimate and is intentionally plotted as a forecast.
    if trace_source is not None and not result.forecast:
        result.forecast = _collect_snapshot_histories(raw.states, ("forecast", "demand_window"), products, reducer="first")

    result.rewards = _metric_array(raw.rewards)
    result.costs = _metric_array(raw.costs)
    if result.rewards.size == 0:
        result.rewards = _metric_array(_lookup(env, ("reward_history", "rewards"), None))
    if result.costs.size == 0:
        result.costs = _metric_array(_lookup(env, ("cost_history", "costs"), None))
    if result.rewards.size == 0:
        value = _lookup(env, ("reward",), None)
        if value is not None:
            result.rewards = np.array([_scalarize(value, reducer="first")], dtype=float)
    if result.costs.size == 0:
        value = _lookup(env, ("cost",), None)
        if value is not None:
            result.costs = np.array([_scalarize(value, reducer="first")], dtype=float)

    result.process_edges, result.task_labels, result.resource_labels = _process_network(env, source)
    if result.time.size == 1:
        horizon = _lookup(env, ("T", "num_periods"), None)
        demand_lengths = [values.size for values in result.demand.values()]
        if horizon is not None:
            try:
                horizon = int(horizon)
            except (TypeError, ValueError):
                horizon = 0
        else:
            horizon = 0
        horizon = max([horizon, result.time.size, *demand_lengths] or [1])
        if horizon > result.time.size:
            result.time = np.arange(horizon, dtype=float)
            result.current_time = min(result.current_time, float(horizon - 1))
    return result


def _time_for_series(time: np.ndarray, values: np.ndarray, current_time: float) -> np.ndarray:
    if values.size == time.size:
        return time
    if values.size == 1:
        return np.array([current_time], dtype=float)
    if values.size < time.size:
        return time[-values.size :]
    return np.arange(values.size, dtype=float) + (time[0] if time.size else 0.0)


def _plot_series(
    ax: Axes,
    series: Mapping[str, np.ndarray],
    time: np.ndarray,
    current_time: float,
    *,
    title: str,
    ylabel: str = "Units",
    linestyle: str = "-",
    marker: Optional[str] = None,
    alpha: float = 1.0,
    prefix: str = "",
) -> None:
    plotted = False
    for key, values in series.items():
        values = _finite(values)
        if values.size == 0:
            continue
        x = _time_for_series(time, values, current_time)
        mask = np.isfinite(values) & np.isfinite(x)
        if not np.any(mask):
            continue
        ax.plot(
            x[mask],
            values[mask],
            linestyle=linestyle,
            marker=marker,
            linewidth=1.5,
            alpha=alpha,
            label=f"{prefix}{key}",
        )
        plotted = True
    ax.set_title(title)
    ax.set_xlabel("Period")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)
    if plotted:
        ax.legend(loc="best", fontsize="small")
    else:
        ax.text(0.5, 0.5, "No data supplied", transform=ax.transAxes, ha="center", va="center")


def _plot_demand(ax: Axes, data: _NormalizedTrace) -> None:
    plotted = False
    for key, values in data.demand.items():
        values = _finite(values)
        if not values.size:
            continue
        x = _time_for_series(data.time, values, data.current_time)
        mask = np.isfinite(values) & np.isfinite(x)
        if np.any(mask):
            ax.plot(x[mask], values[mask], linewidth=1.6, label=f"demand: {key}")
            plotted = True
    for key, values in data.forecast.items():
        values = _finite(values)
        if not values.size:
            continue
        x = _time_for_series(data.time, values, data.current_time)
        mask = np.isfinite(values) & np.isfinite(x)
        if np.any(mask):
            ax.plot(x[mask], values[mask], linestyle="--", linewidth=1.4, label=f"forecast: {key}")
            plotted = True
    ax.set_title("Demand and forecast")
    ax.set_xlabel("Period")
    ax.set_ylabel("Demand units")
    ax.grid(True, alpha=0.25)
    if plotted:
        ax.legend(loc="best", fontsize="small")
    else:
        ax.text(0.5, 0.5, "No demand or forecast supplied", transform=ax.transAxes, ha="center", va="center")


def _plot_performance(ax: Axes, data: _NormalizedTrace) -> None:
    plotted = False
    if data.rewards.size:
        values = _finite(data.rewards)
        x = _time_for_series(data.time, values, data.current_time)
        mask = np.isfinite(values) & np.isfinite(x)
        if np.any(mask):
            ax.plot(x[mask], values[mask], marker="o" if values.size <= 2 else None, label="reward")
            plotted = True
    if data.costs.size:
        values = _finite(data.costs)
        x = _time_for_series(data.time, values, data.current_time)
        mask = np.isfinite(values) & np.isfinite(x)
        if np.any(mask):
            ax.plot(x[mask], values[mask], marker="o" if values.size <= 2 else None, label="cost")
            plotted = True
    ax.set_title("Reward and cost")
    ax.set_xlabel("Period")
    ax.set_ylabel("Value")
    ax.grid(True, alpha=0.25)
    if plotted:
        ax.legend(loc="best", fontsize="small")
    else:
        ax.text(0.5, 0.5, "No reward or cost supplied", transform=ax.transAxes, ha="center", va="center")


def _empty_axis(ax: Axes, title: str, message: str) -> None:
    ax.set_title(title)
    ax.text(0.5, 0.5, message, transform=ax.transAxes, ha="center", va="center")
    ax.set_xticks([])
    ax.set_yticks([])


def _layout(ax: Optional[Axes], figsize: Tuple[float, float], title: str) -> Tuple[Figure, Dict[str, Axes]]:
    if ax is None:
        fig = plt.figure(figsize=figsize, constrained_layout=False)
        grid = fig.add_gridspec(3, 2, height_ratios=(1.25, 1.0, 1.0), hspace=0.48, wspace=0.28)
        network_ax = fig.add_subplot(grid[0, :])
    else:
        fig = ax.figure
        grid = fig.add_gridspec(3, 2, height_ratios=(1.25, 1.0, 1.0), hspace=0.48, wspace=0.28)
        network_ax = ax
        network_ax.set_position(grid[0, :].get_position(fig))
    axes = {
        "network": network_ax,
        "inventory": fig.add_subplot(grid[1, 0]),
        "flow": fig.add_subplot(grid[1, 1]),
        "demand": fig.add_subplot(grid[2, 0]),
        "performance": fig.add_subplot(grid[2, 1]),
    }
    fig.suptitle(title)
    # The network axis is manually positioned when a caller supplies ``ax``;
    # ``subplots_adjust`` keeps both paths warning-free on the Agg backend.
    fig.subplots_adjust(top=0.91, bottom=0.08, left=0.07, right=0.96, hspace=0.48, wspace=0.28)
    return fig, axes


def _draw_arrow(ax: Axes, start: Tuple[float, float], end: Tuple[float, float], *, color: Any = "0.45", rad: float = 0.0) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=10,
            linewidth=0.9,
            color=color,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=16,
            shrinkB=16,
        )
    )


def _draw_supply_network(ax: Axes, data: _NormalizedTrace) -> None:
    ax.clear()
    edges = data.topology
    nodes = list(data.node_labels)
    if not nodes and not edges:
        _empty_axis(ax, "Supply-chain network", "No network topology supplied")
        return

    order = ("market", "retailer", "distributor", "producer", "raw supplier", "node")
    by_category: Dict[str, List[str]] = {category: [] for category in order}
    for node in nodes:
        by_category.setdefault(data.node_categories.get(node, "node"), []).append(node)
    positions: Dict[str, Tuple[float, float]] = {}
    columns = {
        "market": 0.05,
        "retailer": 0.23,
        "distributor": 0.44,
        "producer": 0.64,
        "raw supplier": 0.9,
        "node": 0.5,
    }
    for category in order:
        members = by_category.get(category, [])
        for index, node in enumerate(members):
            y = 0.9 - (index + 0.5) * (0.8 / max(len(members), 1))
            positions[node] = (columns.get(category, 0.5), y)

    # A topology may contain a node not described by the environment counts.
    unplaced = [node for node in nodes if node not in positions]
    for index, node in enumerate(unplaced):
        positions[node] = (0.5, 0.9 - (index + 0.5) * (0.8 / max(len(unplaced), 1)))

    for start, end in edges:
        if start in positions and end in positions:
            _draw_arrow(ax, positions[start], positions[end])

    current_values = {
        node: _current_series_value(data.inventories.get(node), data.time, data.current_time)
        for node in positions
    }
    colors = {
        "market": "#d95f02",
        "retailer": "#1b9e77",
        "distributor": "#7570b3",
        "producer": "#e7298a",
        "raw supplier": "#66a61e",
        "node": "#999999",
    }
    for node, (x, y) in positions.items():
        category = data.node_categories.get(node, "node")
        value = current_values.get(node, float("nan"))
        value_text = f"\ninv={value:.3g}" if np.isfinite(value) else ""
        ax.text(
            x,
            y,
            f"{data.node_labels.get(node, node)}{value_text}",
            ha="center",
            va="center",
            fontsize=8,
            bbox={
                "boxstyle": "round,pad=0.35",
                "facecolor": colors.get(category, "#999999"),
                "alpha": 0.18,
                "edgecolor": colors.get(category, "#999999"),
            },
        )
    ax.set_title("Supply-chain network")
    ax.set_xlim(-0.03, 0.98)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")


def _draw_process_network(ax: Axes, data: _NormalizedTrace, title: str) -> None:
    ax.clear()
    edges = data.process_edges
    if not edges and not data.task_labels:
        _empty_axis(ax, title, "No task stoichiometry supplied")
        return

    task_positions: Dict[str, Tuple[float, float]] = {}
    resource_positions: Dict[str, Tuple[float, float]] = {}
    task_count = max(len(data.task_labels), 1)
    for index, task in enumerate(data.task_labels):
        task_positions[task] = (0.5, 0.9 - (index + 0.5) * (0.8 / task_count))

    input_resources = []
    output_resources = []
    for start, end, direction, _amount in edges:
        resource = start if direction == "input" else end
        if direction == "input" and resource not in input_resources:
            input_resources.append(resource)
        if direction == "output" and resource not in output_resources:
            output_resources.append(resource)
    # Resources with both roles are placed on the input side and receive both
    # incoming and outgoing arrows.  This keeps one label per material.
    resource_order = input_resources + [r for r in output_resources if r not in input_resources]
    for index, resource in enumerate(resource_order):
        side = 0.08 if resource in input_resources else 0.92
        count = max(len(resource_order), 1)
        resource_positions[resource] = (side, 0.9 - (index + 0.5) * (0.8 / count))

    for start, end, direction, amount in edges:
        if start in resource_positions and end in task_positions:
            _draw_arrow(ax, resource_positions[start], task_positions[end], color="0.45")
            midpoint = (
                (resource_positions[start][0] + task_positions[end][0]) / 2,
                (resource_positions[start][1] + task_positions[end][1]) / 2,
            )
            if amount != 1.0:
                ax.text(midpoint[0], midpoint[1], f"{amount:g}", fontsize=7, color="0.35")
        elif start in task_positions and end in resource_positions:
            _draw_arrow(ax, task_positions[start], resource_positions[end], color="0.45")
            midpoint = (
                (task_positions[start][0] + resource_positions[end][0]) / 2,
                (task_positions[start][1] + resource_positions[end][1]) / 2,
            )
            if amount != 1.0:
                ax.text(midpoint[0], midpoint[1], f"{amount:g}", fontsize=7, color="0.35")

    for task, (x, y) in task_positions.items():
        ax.text(
            x,
            y,
            task,
            ha="center",
            va="center",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#377eb8", "alpha": 0.18, "edgecolor": "#377eb8"},
        )
    for resource, (x, y) in resource_positions.items():
        ax.text(
            x,
            y,
            resource,
            ha="center",
            va="center",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#4daf4a", "alpha": 0.18, "edgecolor": "#4daf4a"},
        )
    ax.set_title(title)
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")


def _current_series_value(values: Optional[np.ndarray], time: np.ndarray, current_time: float) -> float:
    if values is None:
        return float("nan")
    values = _finite(values)
    if not values.size:
        return float("nan")
    if values.size == 1 or time.size != values.size:
        return float(values[-1])
    index = int(np.argmin(np.abs(time - current_time)))
    return float(values[index])


def _finish(fig: Figure) -> None:
    # Drawing the canvas makes layout errors visible to headless callers while
    # remaining non-interactive.  Crucially, no pyplot ``show`` is performed.
    try:
        fig.canvas.draw_idle()
    except Exception:  # pragma: no cover - backend-specific defensive guard
        pass


def plot_supply_chain(
    source: Any = None,
    trace: Any = None,
    *,
    env: Any = None,
    ax: Optional[Axes] = None,
    figsize: Tuple[float, float] = (13.0, 10.0),
    title: str = "Supply-chain trajectory",
) -> Tuple[Figure, Dict[str, Axes]]:
    """Plot a supply-chain topology and its recorded dynamics.

    ``source`` may be an ``InvMgmtEnv`` instance, a state mapping, or a trace.
    A trace may be a mapping with ``states``/``rewards``/``costs`` arrays or a
    sequence of transition records.  Pass an environment as ``source`` and a
    trace through ``trace`` when flattened observations need environment
    metadata for decoding.  Equivalently, pass a trace as ``source`` and its
    environment metadata with ``env=...``.  Pipeline quantities are aggregated
    over each route's lead-time slots, and a state ``demand_window`` is plotted
    as a forecast series.
    """

    if env is not None:
        if source is None:
            source = env
        elif source is not env and trace is None:
            trace, source = source, env
    data = _normalize_supply(source, trace)
    fig, axes = _layout(ax, figsize, title)
    _draw_supply_network(axes["network"], data)
    _plot_series(axes["inventory"], data.inventories, data.time, data.current_time, title="On-hand inventory")
    flow = dict(data.pipeline)
    _combine_series(flow, data.backlog, prefix="backlog: ")
    _plot_series(axes["flow"], flow, data.time, data.current_time, title="Pipeline and backlog")
    _plot_demand(axes["demand"], data)
    _plot_performance(axes["performance"], data)
    _finish(fig)
    return fig, axes


def _plot_process(
    source: Any,
    trace: Any,
    *,
    kind: str,
    ax: Optional[Axes],
    figsize: Tuple[float, float],
    title: str,
) -> Tuple[Figure, Dict[str, Axes]]:
    data = _normalize_process(source, trace, kind=kind)
    fig, axes = _layout(ax, figsize, title)
    _draw_process_network(axes["network"], data, f"{kind} process network")
    _plot_series(axes["inventory"], data.inventories, data.time, data.current_time, title="Resource inventory")
    _plot_series(axes["flow"], data.pending, data.time, data.current_time, title="Pending outputs")
    _plot_demand(axes["demand"], data)
    _plot_performance(axes["performance"], data)
    _finish(fig)
    return fig, axes


def plot_rtn(
    source: Any = None,
    trace: Any = None,
    *,
    env: Any = None,
    ax: Optional[Axes] = None,
    figsize: Tuple[float, float] = (13.0, 10.0),
    title: str = "RTN trajectory",
) -> Tuple[Figure, Dict[str, Axes]]:
    """Plot a Resource Task Network environment, state, or transition trace."""

    if env is not None:
        if source is None:
            source = env
        elif source is not env and trace is None:
            trace, source = source, env
    return _plot_process(source, trace, kind="RTN", ax=ax, figsize=figsize, title=title)


def plot_stn(
    source: Any = None,
    trace: Any = None,
    *,
    env: Any = None,
    ax: Optional[Axes] = None,
    figsize: Tuple[float, float] = (13.0, 10.0),
    title: str = "STN trajectory",
) -> Tuple[Figure, Dict[str, Axes]]:
    """Plot a State Task Network environment, state, or transition trace."""

    if env is not None:
        if source is None:
            source = env
        elif source is not env and trace is None:
            trace, source = source, env
    return _plot_process(source, trace, kind="STN", ax=ax, figsize=figsize, title=title)


def plot_network(
    kind: str,
    source: Any = None,
    trace: Any = None,
    **kwargs: Any,
) -> Tuple[Figure, Dict[str, Axes]]:
    """Dispatch to ``plot_supply_chain``, ``plot_rtn``, or ``plot_stn``."""

    normalized = str(kind).strip().lower().replace("-", "_").replace(" ", "_")
    if normalized in {"supply", "supply_chain", "supplychain", "inventory"}:
        return plot_supply_chain(source, trace, **kwargs)
    if normalized in {"rtn", "resource_task_network", "resource"}:
        return plot_rtn(source, trace, **kwargs)
    if normalized in {"stn", "state_task_network", "state"}:
        return plot_stn(source, trace, **kwargs)
    raise ValueError(f"Unknown network kind: {kind!r}")


# ``render_*`` aliases make the functions discoverable to callers that use
# render terminology for environment diagnostics rather than plotting.
render_supply_chain = plot_supply_chain
render_rtn = plot_rtn
render_stn = plot_stn


__all__ = [
    "plot_supply_chain",
    "plot_rtn",
    "plot_stn",
    "plot_network",
    "render_supply_chain",
    "render_rtn",
    "render_stn",
]
