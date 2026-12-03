"""Physical-unit language-model policies for SafeOR-Gym action families.

The backend proposes named, physical actions. This module only converts those
values to the environment's native action coordinates; it does not repair or
reject operationally infeasible proposals. The simulator remains responsible
for applying and scoring each action.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence

import gymnasium.spaces as spaces
import numpy as np

from ..environment_base import (
    _ASUFamily,
    _BlendingFamily,
    _GASUFamily,
    _GTEPFamily,
    _GridStorageFamily,
    _RTNFamily,
    _STNFamily,
    _SupplyChainFamily,
    _UnitCommitmentFamily,
)


PHYSICAL_UNIT_LLM_FAMILIES = (
    "asu",
    "blending",
    "gasu",
    "gtep",
    "grid_storage",
    "rtn",
    "stn",
    "supply_chain",
    "unit_commitment",
)

_FAMILY_TRAITS = {
    "asu": _ASUFamily,
    "blending": _BlendingFamily,
    "gasu": _GASUFamily,
    "gtep": _GTEPFamily,
    "grid_storage": _GridStorageFamily,
    "rtn": _RTNFamily,
    "stn": _STNFamily,
    "supply_chain": _SupplyChainFamily,
    "unit_commitment": _UnitCommitmentFamily,
}


@dataclass(frozen=True)
class ActionCoordinate:
    """One named physical action coordinate and its native encoding."""

    name: str
    unit: str
    minimum: float
    maximum: float
    native_minimum: float
    native_maximum: float
    idle_value: Optional[float] = None
    active_minimum: Optional[float] = None
    description: str = ""


def _canonical_family(family: str) -> str:
    normalized = str(family).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {"uc": "unit_commitment", "unitcommitment": "unit_commitment"}
    normalized = aliases.get(normalized, normalized)
    if normalized not in _FAMILY_TRAITS:
        raise ValueError(
            f"family must be one of {', '.join(PHYSICAL_UNIT_LLM_FAMILIES)}"
        )
    return normalized


def _unwrap_environment(env: Any) -> Any:
    """Accept a native env, Gymnasium wrapper, or SafeOR seeded facade."""

    safe_env = getattr(env, "_safe_env", None)
    if safe_env is not None:
        env = safe_env
    return getattr(env, "legacy_env", env)


class _FamilyContract:
    """Small view used to reuse the existing family action schemas."""

    def __init__(self, env: Any, family: str) -> None:
        self.env = env
        self.family = family
        self.action_space = env.action_space
        trait = _FAMILY_TRAITS[family]
        self.expected_action_shape = lambda: trait.expected_action_shape(self)
        self.action_schema = lambda: trait.action_schema(self)


def _as_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return [_json_value(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError("prompt values must be finite numbers")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _normalize_action_spec(
    action_spec: Sequence[ActionCoordinate | Mapping[str, Any]],
) -> tuple[ActionCoordinate, ...]:
    if isinstance(action_spec, (str, bytes)) or not isinstance(action_spec, Sequence):
        raise TypeError("action_spec must be a sequence of named coordinate specs")
    result = []
    names = set()
    for item in action_spec:
        coordinate = item if isinstance(item, ActionCoordinate) else ActionCoordinate(**item)
        if not coordinate.name or not coordinate.unit:
            raise ValueError("every action coordinate needs a name and unit")
        if coordinate.name in names:
            raise ValueError(f"duplicate action coordinate {coordinate.name!r}")
        names.add(coordinate.name)
        bounds = (
            coordinate.minimum,
            coordinate.maximum,
            coordinate.native_minimum,
            coordinate.native_maximum,
        )
        if not np.all(np.isfinite(bounds)):
            raise ValueError(f"bounds for {coordinate.name!r} must be finite")
        if coordinate.minimum > coordinate.maximum:
            raise ValueError(f"physical bounds for {coordinate.name!r} are reversed")
        if coordinate.native_minimum > coordinate.native_maximum:
            raise ValueError(f"native bounds for {coordinate.name!r} are reversed")
        for label, value in (("idle_value", coordinate.idle_value),
                             ("active_minimum", coordinate.active_minimum)):
            if value is not None and not np.isfinite(value):
                raise ValueError(f"{label} for {coordinate.name!r} must be finite")
        result.append(coordinate)
    if not result:
        raise ValueError("action_spec must contain at least one coordinate")
    return tuple(result)


def _native_bounds(action_space: Any, count: int) -> tuple[np.ndarray, np.ndarray]:
    low = np.broadcast_to(np.asarray(action_space.low, dtype=np.float64), (count,))
    high = np.broadcast_to(np.asarray(action_space.high, dtype=np.float64), (count,))
    return low, high


def _family_unit(family: str, name: str) -> str:
    lower = name.lower()
    if family in {"rtn", "stn"}:
        return "configured task-batch units"
    if family == "supply_chain":
        return "configured inventory units"
    if family == "blending":
        return "configured flow units per period"
    if family == "gtep":
        return "configured generator units" if "addgen" in lower else "configured power units"
    if family == "grid_storage":
        return "radians" if "phase_angle" in lower else "configured power units"
    if family == "unit_commitment":
        if "angle" in lower:
            return "radians"
        if "commitment" in lower or "on_off" in lower:
            return "binary commitment (0 or 1)"
        return "configured power units"
    if family == "gasu":
        return "binary maintenance decision (0 or 1)" if "maintenance" in lower else "fraction (0 to 1)"
    if family == "asu":
        return "fraction of the production mixture"
    return "configured physical units"


def action_spec_from_environment(env: Any, family: str) -> tuple[ActionCoordinate, ...]:
    """Build a physical action schema from the live environment metadata.

    ``action_spec`` can be passed explicitly to override this for custom units
    or nonstandard action scalings. RTN and STN are represented in configured
    batch units with zero reserved for idle.
    """

    family = _canonical_family(family)
    env = _unwrap_environment(env)
    contract = _FamilyContract(env, family)
    names = contract.action_schema()
    count = int(np.prod(contract.expected_action_shape()))
    native_low, native_high = _native_bounds(contract.action_space, count)
    specs: list[ActionCoordinate] = []

    if family == "rtn":
        maximum = np.asarray(env.max_batch, dtype=np.float64).reshape(-1)
        active = np.asarray(env.min_batch, dtype=np.float64).reshape(-1)
        if np.any(active > 1e-8):
            raise ValueError(
                "RTN physical zero-idle actions require every task Vmin to be 0; "
                "the native simulator maps its lowest action to Vmin and cannot "
                "represent idle for positive-minimum tasks"
            )
        for i, name in enumerate(names):
            requirements = list(env.task_equipments[i])
            stoich = dict(env.task_stoichs[i])
            tau = env.task_taus[i]
            description = (
                f"Task {env.task_names[i]!r}; requires equipment {requirements!r}; "
                f"processing delay {tau} periods; resource change per batch unit "
                f"is {stoich!r}."
            )
            specs.append(ActionCoordinate(
                name=name,
                unit="configured task-batch units",
                minimum=0.0,
                maximum=float(maximum[i]),
                native_minimum=float(native_low[i]),
                native_maximum=float(native_high[i]),
                idle_value=0.0,
                active_minimum=float(active[i]),
                description=description,
            ))
        return tuple(specs)

    if family == "stn":
        maximum = np.asarray(env.max_batch, dtype=np.float64).reshape(-1)
        active = np.asarray(env.min_batch, dtype=np.float64).reshape(-1)
        if np.any(active > 1e-8):
            raise ValueError(
                "STN physical zero-idle actions require every task/equipment Vmin "
                "to be 0; the native simulator maps its lowest action to Vmin"
            )
        for i, name in enumerate(names):
            specs.append(ActionCoordinate(
                name, "configured task-batch units", 0.0, float(maximum[i]),
                float(native_low[i]), float(native_high[i]), 0.0,
                float(active[i]), "Zero means no task on this equipment."))
        return tuple(specs)

    if family == "supply_chain":
        for i, name in enumerate(names):
            route = env.reordering_routes[i]
            capacity = float(env.reordering_route_capacity[route])
            specs.append(ActionCoordinate(
                name, "configured inventory units", 0.0, capacity,
                float(native_low[i]), float(native_high[i]), 0.0,
                description=f"Reorder quantity for route {route!r}."))
        return tuple(specs)

    if family == "blending":
        lows = np.asarray(getattr(env, "action_low", np.zeros(count)), dtype=np.float64).reshape(-1).copy()
        highs = np.asarray(getattr(env, "action_high", np.full(count, getattr(env, "MAXFLOW", 1.0))), dtype=np.float64).reshape(-1).copy()
        # The simulator updates these two action limits from the current
        # period's visible source/demand availability when it sanitizes an
        # action. Rebuild them here as well, before each issue-time prompt.
        availability = getattr(env, "_availability_value", None)
        if callable(availability):
            for i, (_, path) in enumerate(env.mapping_act):
                if path[0] == "tau":
                    highs[i] = availability("source", path[1], int(env.t) - 1)
                elif path[0] == "delta":
                    highs[i] = availability("demand", path[1], int(env.t) - 1)
        for i, name in enumerate(names):
            specs.append(ActionCoordinate(
                name, _family_unit(family, name), float(lows[i]), float(highs[i]),
                float(native_low[i]), float(native_high[i]), 0.0,
                description=f"Blend flow coordinate {name}."))
        return tuple(specs)

    if family == "gtep":
        lows = np.asarray(env.action_low, dtype=np.float64).reshape(-1)
        highs = np.asarray(env.action_high, dtype=np.float64).reshape(-1)
        for i, name in enumerate(names):
            path = env.mapping_act[i][1]
            unit = _family_unit(family, str(path))
            specs.append(ActionCoordinate(
                name, unit, float(lows[i]), float(highs[i]),
                float(native_low[i]), float(native_high[i]),
                0.0 if lows[i] <= 0.0 <= highs[i] else None,
                description=f"Physical planning action at {path!r}."))
        return tuple(specs)

    if family == "asu":
        for i, name in enumerate(names):
            specs.append(ActionCoordinate(
                name, _family_unit(family, name), float(native_low[i]),
                float(native_high[i]), float(native_low[i]), float(native_high[i]),
                description="Convex-mixture weight for this liquid-product extreme point."))
        return tuple(specs)

    if family == "gasu":
        compressor_names = list(env.compressors)
        n = len(compressor_names)
        for i, name in enumerate(names):
            label = name
            physical_minimum = 0.0
            native_minimum = float(native_low[i])
            native_maximum = float(native_high[i])
            description = "Current-day compressor maintenance or production decision."
            if i < n:
                label = f"maintenance[{compressor_names[i]}]"
                physical_maximum = 1.0
                unit = "binary maintenance decision (0 or 1)"
                description = "1 requests maintenance; 0 requests no new maintenance."
            elif i < 2 * n:
                compressor = compressor_names[i - n]
                label = f"production_quantity[{compressor}]"
                physical_maximum = float(env.compressors[compressor].capacity)
                unit = "tons per day"
                description = (
                    f"Physical production quantity for compressor {compressor!r}; "
                    "the simulator action is this quantity divided by compressor capacity."
                )
            else:
                label = "external_purchase_quantity"
                physical_maximum = float(env.max_purchase_quantity)
                unit = "tons per day"
                description = (
                    "Physical external-purchase quantity; the simulator action is "
                    "this quantity divided by max_purchase_quantity."
                )
            specs.append(ActionCoordinate(
                name=label,
                unit=unit,
                minimum=physical_minimum, maximum=physical_maximum,
                native_minimum=native_minimum, native_maximum=native_maximum,
                idle_value=0.0,
                description=description))
        return tuple(specs)

    if family == "grid_storage":
        physical_low = np.asarray(env.amin, dtype=np.float64).reshape(-1)
        physical_high = np.asarray(env.amax, dtype=np.float64).reshape(-1)
        for i, name in enumerate(names):
            specs.append(ActionCoordinate(
                name, _family_unit(family, name), float(physical_low[i]),
                float(physical_high[i]), float(native_low[i]), float(native_high[i]),
                0.0 if physical_low[i] <= 0.0 <= physical_high[i] else None,
                description=(
                    f"Current-period physical grid/storage control {name}; "
                    "the simulator action is normalized to [-1, 1]."
                )))
        return tuple(specs)

    if family == "unit_commitment":
        raw_space = getattr(env, "raw_action_space", None)
        if raw_space is not None and isinstance(raw_space, spaces.Dict):
            flat_raw = spaces.flatten_space(raw_space)
            raw_low, raw_high = _native_bounds(flat_raw, count)
        else:
            raw_low, raw_high = native_low, native_high
        for i, name in enumerate(names):
            lower_name = name.lower()
            if "commitment" in lower_name or "on_off" in lower_name:
                physical_low, physical_high = 0.0, 1.0
            elif "angle" in lower_name:
                index = int(name.rsplit("[", 1)[1].rstrip("]")) + 1
                physical_low = float(env.Pi_min[index])
                physical_high = float(env.Pi_max[index])
            else:
                index = int(name.rsplit("[", 1)[1].rstrip("]"))
                physical_low = 0.0
                physical_high = float(env.P_max[index])
            specs.append(ActionCoordinate(
                name, _family_unit(family, name), physical_low, physical_high,
                float(native_low[i]), float(native_high[i]),
                0.0 if physical_low <= 0.0 <= physical_high else None,
                active_minimum=(
                    float(env.P_min[index])
                    if "power" in lower_name or "generation" in lower_name or lower_name.startswith("p[")
                    else None
                ),
                description=f"Physical unit-commitment control {name}."))
        return tuple(specs)

    raise AssertionError(f"unhandled family {family}")


def _rtn_named_observation(env: Any, observation: Any) -> dict[str, Any]:
    """Decode RTN's flat issue-time vector into named physical observations."""

    if isinstance(observation, Mapping):
        named = dict(observation)
    else:
        values = _as_numpy(observation).astype(np.float64, copy=False).reshape(-1)
        resources = list(env.resources)
        pending_resources = list(env.pending_resources)
        products = list(env.products)
        utilities = list(env.utility_costs)
        max_tau = int(env.max_tau)
        horizon = int(env.T)
        forecast_horizon = int(getattr(env, "forecast_horizon", 0))
        expected = (
            len(resources)
            + max_tau * len(pending_resources)
            + horizon * len(products)
            + forecast_horizon * len(utilities)
        )
        if values.size != expected:
            raise ValueError(
                f"RTN observation has {values.size} values; expected {expected}"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("RTN observation must contain only finite values")
        cursor = 0
        inventory_values = values[cursor:cursor + len(resources)]
        cursor += len(resources)
        pending_values = values[cursor:cursor + max_tau * len(pending_resources)]
        cursor += max_tau * len(pending_resources)
        demand_values = values[cursor:cursor + horizon * len(products)]
        cursor += horizon * len(products)
        utility_values = values[cursor:]
        pending = pending_values.reshape(max_tau, len(pending_resources))
        demand = demand_values.reshape(len(products), horizon)
        utility_prices = utility_values.reshape(forecast_horizon, len(utilities))
        issue_time = int(getattr(env, "t", 0))
        issue_time = int(getattr(env, "t", 0))
        actual_periods = max(0, min(horizon, int(env.T) - issue_time))
        named = {
            "issue_time_step": issue_time,
            "inventory": {
                name: float(inventory_values[i]) for i, name in enumerate(resources)
            },
            "pending_outputs": {
                f"t+{dt + 1}": {
                    name: float(pending[dt, i])
                    for i, name in enumerate(pending_resources)
                }
                for dt in range(max_tau)
            },
            "visible_demand": {
                f"t+{offset}": {
                    product: float(demand[i, offset])
                    for i, product in enumerate(products)
                }
                for offset in range(actual_periods)
            },
            "padded_demand_offsets": [
                f"t+{offset}" for offset in range(actual_periods, horizon)
            ],
            "visible_utility_prices": {
                f"t+{offset}": {
                    utility: float(utility_prices[offset, i])
                    for i, utility in enumerate(utilities)
                }
                for offset in range(forecast_horizon)
            },
            "equipment_releases_by_offset": {
                f"t+{dt + 1}": {
                    equipment: float(pending[dt, pending_resources.index(equipment)])
                    for equipment in env.equipments
                }
                for dt in range(max_tau)
            },
            "pending_output_semantics": (
                "Material outputs arrive at the listed offset. Equipment shown "
                "under equipment_releases_by_offset is currently occupied and "
                "returns to availability at that offset."
            ),
            "observation_units": {
                "inventory/pending/demand": "configured resource units; demand is signed",
                "utility_prices": "configured price per utility unit",
                "time": "periods relative to the current issue time",
            },
        }

    inventory = named.get("inventory", {})
    if isinstance(inventory, Mapping):
        named["equipment_status"] = {
            equipment: {
                "available_units": float(inventory.get(equipment, 0.0)),
                "busy_or_unavailable": float(inventory.get(equipment, 0.0)) <= 0.0,
            }
            for equipment in getattr(env, "equipments", ())
        }
    return named


def _named_observation(env: Any, family: str, observation: Any) -> Any:
    if family == "rtn":
        return _rtn_named_observation(env, observation)
    if isinstance(observation, Mapping):
        return dict(observation)

    values = _as_numpy(observation).reshape(-1)
    if family == "asu":
        products = list(env.products)
        horizon = int(env.forecast_horizon)
        price_count = horizon
        demand_count = len(products) * horizon
        expected = price_count + demand_count + len(products)
        if values.size != expected:
            raise ValueError(f"ASU observation has {values.size} values; expected {expected}")
        if not np.all(np.isfinite(values)):
            raise ValueError("ASU observation must contain only finite values")
        prices = values[:price_count]
        demand = values[price_count:price_count + demand_count].reshape(len(products), horizon)
        inventory = values[price_count + demand_count:]
        return {
            "visible_electricity_price_forecast": {
                f"hour_offset_{i}": float(value) for i, value in enumerate(prices)
            },
            "visible_demand_forecast": {
                product: {f"hour_offset_{i}": float(value) for i, value in enumerate(demand[j])}
                for j, product in enumerate(products)
            },
            "preexisting_inventory": {
                product: float(inventory[i]) for i, product in enumerate(products)
            },
            "observation_units": {
                "time_offsets": "hours from this issue time",
                "inventory_and_demand": "configured product units",
                "electricity_price": "configured price per energy unit",
            },
        }
    if family == "gasu":
        horizon = int(env.state_horizon)
        compressor_ids = list(env.compressors)
        count = len(compressor_ids)
        expected = 2 * horizon + 3 * count
        if values.size != expected:
            raise ValueError(f"GASU observation has {values.size} values; expected {expected}")
        if not np.all(np.isfinite(values)):
            raise ValueError("GASU observation must contain only finite values")
        cursor = 0
        demand = values[cursor:cursor + horizon]
        cursor += horizon
        price = values[cursor:cursor + horizon]
        cursor += horizon
        time_left = values[cursor:cursor + count]
        cursor += count
        time_since = values[cursor:cursor + count]
        cursor += count
        can_maintain = values[cursor:cursor + count]
        return {
            "visible_demand_forecast": {
                f"day_offset_{i}": float(value) for i, value in enumerate(demand)
            },
            "visible_electricity_price_forecast": {
                f"day_offset_{i}": float(value) for i, value in enumerate(price)
            },
            "compressor_health": {
                compressor: {
                    "time_left_to_complete_maintenance_days": float(time_left[i]),
                    "time_since_last_maintenance_days": float(time_since[i]),
                    "can_do_maintenance": bool(can_maintain[i]),
                }
                for i, compressor in enumerate(compressor_ids)
            },
            "observation_units": {
                "demand": "tons per day",
                "electricity_price": "configured price per energy unit",
                "maintenance_timers": "days",
            },
        }
    raw_space = getattr(env, "raw_observation_space", None)
    if isinstance(raw_space, spaces.Dict):
        try:
            return spaces.unflatten(raw_space, values)
        except (TypeError, ValueError, IndexError):
            pass

    mapping = getattr(env, "mapping_obs", None)
    if mapping is not None and len(mapping) == values.size:
        result = {}
        for index, item in enumerate(mapping):
            key = item[1] if isinstance(item, (tuple, list)) and len(item) > 1 else item
            result[str(key)] = float(values[index])
        return result
    return {"observation_vector": values.tolist()}


def _spec_payload(action_spec: Sequence[ActionCoordinate]) -> list[dict[str, Any]]:
    public_fields = (
        "name",
        "unit",
        "minimum",
        "maximum",
        "idle_value",
        "active_minimum",
        "description",
    )
    return [
        {field: getattr(item, field) for field in public_fields}
        for item in action_spec
    ]


def build_physical_unit_policy_prompt(
    family: str,
    observation: Any,
    action_spec: Sequence[ActionCoordinate | Mapping[str, Any]],
    *,
    ordered_response: bool = False,
    operating_charge: Mapping[str, Any] | None = None,
    operating_rules: Mapping[str, Any] | None = None,
) -> str:
    """Build a single-issue prompt with named physical observations/actions."""

    family = _canonical_family(family)
    spec = _normalize_action_spec(action_spec)
    payload = {
        "family": family,
        "issue_time_observation": _json_value(observation),
        "action_coordinates": _spec_payload(spec),
        "objective": (
            "Maximize operating reward while meeting demand and respecting "
            "operational constraints. When relevant, use available preexisting "
            "inventory to meet demand before producing more."
        ),
    }
    if operating_charge is not None:
        payload["operating_charge"] = _json_value(operating_charge)
    if operating_rules is not None:
        payload["operating_rules"] = _json_value(operating_rules)
    rtn_rule = (
        "For each RTN task batch, physical value 0 means idle; an active task "
        "must use its configured active_minimum through maximum. Check the "
        "named equipment_status and task equipment requirements before proposing work. "
        if family == "rtn"
        else ""
    )
    if ordered_response:
        for index, coordinate in enumerate(payload["action_coordinates"]):
            coordinate["index"] = index
        response_rule = (
            f'Return JSON with an "action" array of exactly {len(spec)} numbers. '
            "Put each physical value at its listed zero-based index. "
            "Include a value for every coordinate, including idle coordinates.\n"
        )
    else:
        response_rule = (
            'Return JSON only in the form {"action": {"coordinate_name": number, ...}}. '
            "Include every action coordinate exactly once.\n"
        )
    return (
        "Choose one action for the current issue time using only the observation "
        "and static action metadata below. Do not infer hidden state or use future "
        "information beyond values explicitly shown in this observation. Do not "
        "call tools, solvers, optimization services, scripts, or other agents. "
        "Return physical values in the stated units and ranges. Do not normalize "
        "or repair your action; the simulator will enact and score the proposal. "
        + rtn_rule
        + response_rule
        + json.dumps(payload, separators=(",", ":"))
    )


def _decode_physical_action(
    response: Any, action_spec: Sequence[ActionCoordinate]
) -> dict[str, float]:
    if isinstance(response, str):
        try:
            response = json.loads(response)
        except json.JSONDecodeError as error:
            raise ValueError("physical-unit LLM response must be valid JSON") from error
    if isinstance(response, Mapping):
        if "action" not in response:
            raise ValueError("LLM response mapping must contain 'action'")
        response = response["action"]
    if isinstance(response, Mapping):
        response = {str(key): value for key, value in response.items()}
        expected = {item.name for item in action_spec}
        received = set(response)
        if received != expected:
            raise ValueError(
                f"named action keys differ: missing={sorted(expected - received)}, "
                f"extra={sorted(received - expected)}"
            )
        values = {item.name: response[item.name] for item in action_spec}
    elif (
        isinstance(response, (np.ndarray, Sequence))
        and not isinstance(response, (str, bytes))
    ):
        if len(response) != len(action_spec):
            raise ValueError(
                f"physical action has {len(response)} values; expected {len(action_spec)}"
            )
        values = {item.name: response[i] for i, item in enumerate(action_spec)}
    else:
        raise ValueError("physical action must be a named object or ordered numeric list")
    result = {}
    for item in action_spec:
        try:
            value = float(values[item.name])
        except (TypeError, ValueError) as error:
            raise ValueError(f"action {item.name!r} must be numeric") from error
        if not np.isfinite(value):
            raise ValueError(f"action {item.name!r} must be finite")
        result[item.name] = value
    return result


def physical_action_to_native_action(
    action: Mapping[str, float] | Sequence[float],
    action_spec: Sequence[ActionCoordinate | Mapping[str, Any]],
    *,
    dtype: Any = np.float32,
) -> np.ndarray:
    """Linearly encode physical proposals without clipping or feasibility checks."""

    spec = _normalize_action_spec(action_spec)
    values = _decode_physical_action({"action": action}, spec)
    native = []
    for item in spec:
        width = item.maximum - item.minimum
        if width == 0.0:
            encoded = item.native_minimum
        else:
            fraction = (values[item.name] - item.minimum) / width
            encoded = item.native_minimum + fraction * (
                item.native_maximum - item.native_minimum
            )
        native.append(encoded)
    return np.asarray(native, dtype=dtype)


def diagnose_rtn_action_feasibility(
    env: Any,
    observation: Any,
    physical_action: Mapping[str, float] | Sequence[float],
    action_spec: Optional[Sequence[ActionCoordinate | Mapping[str, Any]]] = None,
) -> dict[str, Any]:
    """Report RTN feasibility concerns without changing or rejecting an action."""

    env = _unwrap_environment(env)
    spec = _normalize_action_spec(
        action_spec if action_spec is not None else action_spec_from_environment(env, "rtn")
    )
    action = _decode_physical_action({"action": physical_action}, spec)
    named_obs = _rtn_named_observation(env, observation)
    inventory_obs = named_obs.get("inventory", {})
    if not isinstance(inventory_obs, Mapping):
        inventory_obs = {
            resource: float(value)
            for resource, value in zip(env.resources, np.asarray(inventory_obs).reshape(-1))
        }
    available = {str(key): float(value) for key, value in inventory_obs.items()}
    lower = dict(zip(env.resources, np.asarray(env.lower_bounds, dtype=np.float64)))
    violations = []
    for i, coordinate in enumerate(spec):
        batch = action[coordinate.name]
        if batch < coordinate.minimum or batch > coordinate.maximum:
            violations.append({"type": "action_range", "task": env.task_names[i], "batch": batch})
        if batch != 0.0 and coordinate.active_minimum is not None and batch < coordinate.active_minimum:
            violations.append({"type": "minimum_batch", "task": env.task_names[i], "batch": batch})

    for i, coordinate in enumerate(spec):
        batch = action[coordinate.name]
        if batch <= 0.0:
            continue
        task = env.task_names[i]
        for equipment in env.task_equipments[i]:
            remaining = available.get(equipment, 0.0)
            if remaining < 1.0:
                violations.append({
                    "type": "equipment_unavailable",
                    "task": task,
                    "equipment": equipment,
                    "available_units": remaining,
                })
            available[equipment] = remaining - 1.0
        for resource in env.materials:
            coefficient = float(env.task_stoichs[i].get(resource, 0.0))
            if coefficient >= 0.0 or resource in env.reactants:
                continue
            remaining = available.get(resource, 0.0) - float(lower.get(resource, 0.0))
            required = batch * abs(coefficient)
            if required > remaining + 1e-8:
                violations.append({
                    "type": "material_shortage",
                    "task": task,
                    "resource": resource,
                    "required": required,
                    "available_above_lower_bound": max(0.0, remaining),
                })
            available[resource] = available.get(resource, 0.0) - required
    return {"feasible": not violations, "violations": violations}


class PhysicalUnitLLMPolicyAdapter:
    """One-call physical-output LLM adapter for all nine environment families.

    The default path performs no feasibility check, action clipping, or fallback.
    Set ``report_rtn_feasibility=True`` to retain an optional RTN diagnostic;
    that diagnostic is recorded in ``last_feasibility_report`` and never changes
    the action returned to the simulator.
    """

    def __init__(
        self,
        env: Any,
        backend: Callable[[str], Any],
        *,
        family: str,
        action_spec: Optional[Sequence[ActionCoordinate | Mapping[str, Any]]] = None,
        observation_encoder: Optional[Callable[[Any], Any]] = None,
        report_rtn_feasibility: bool = False,
        ordered_response: bool = False,
        operating_charge: Mapping[str, Any] | None = None,
        include_operating_rules: bool = False,
    ) -> None:
        if not callable(backend):
            raise TypeError("an LLM backend callable must be supplied")
        self.public_env = env
        self.env = _unwrap_environment(env)
        self.family = _canonical_family(family)
        self.backend = backend
        self.contract = _FamilyContract(self.env, self.family)
        self.action_space = self.contract.action_space
        self._uses_live_action_spec = action_spec is None
        if self.family in {"rtn", "stn"} and np.any(
            np.asarray(self.env.min_batch, dtype=np.float64) > 1e-8
        ):
            label = "RTN task" if self.family == "rtn" else "STN task/equipment"
            raise ValueError(
                f"{self.family.upper()} physical zero-idle actions require every "
                f"{label} Vmin to be 0; the native simulator cannot represent "
                "idle for positive-minimum actions"
            )
        self.action_spec = _normalize_action_spec(
            action_spec if action_spec is not None else action_spec_from_environment(self.env, self.family)
        )
        expected = int(np.prod(self.contract.expected_action_shape()))
        if len(self.action_spec) != expected:
            raise ValueError(
                f"{self.family} action_spec has {len(self.action_spec)} coordinates; "
                f"the environment expects {expected}"
            )
        self.observation_encoder = observation_encoder
        self.report_rtn_feasibility = bool(report_rtn_feasibility)
        self.ordered_response = ordered_response
        self.operating_charge = operating_charge
        self.include_operating_rules = include_operating_rules
        self.last_physical_action: Optional[dict[str, float]] = None
        self.last_feasibility_report: Optional[dict[str, Any]] = None

    def build_policy_prompt(self, observation: Any) -> str:
        if self._uses_live_action_spec:
            self.action_spec = _normalize_action_spec(
                action_spec_from_environment(self.env, self.family)
            )
        if self.observation_encoder is not None:
            named_observation = self.observation_encoder(observation)
        else:
            named_observation = _named_observation(self.env, self.family, observation)
        operating_rules = None
        if self.include_operating_rules:
            from .operating_rules import public_operating_rules

            operating_rules = public_operating_rules(self.env, self.family)
        return build_physical_unit_policy_prompt(
            self.family, named_observation, self.action_spec, ordered_response=self.ordered_response,
            operating_charge=self.operating_charge,
            operating_rules=operating_rules,
        )

    def act(self, observation: Any) -> np.ndarray:
        self.last_physical_action = None
        self.last_feasibility_report = None
        prompt = self.build_policy_prompt(observation)
        response = self.backend(prompt)
        if self.ordered_response:
            response = json.loads(response) if isinstance(response, str) else response
            if (not isinstance(response, Mapping) or set(response) != {"action"}
                or not isinstance(response["action"], list)
                or any(type(value) not in (float, int) for value in response["action"])):
                raise ValueError("Expected a JSON object with a single numeric action array")
        physical_action = _decode_physical_action(response, self.action_spec)
        self.last_physical_action = dict(physical_action)
        if self.report_rtn_feasibility and self.family == "rtn":
            self.last_feasibility_report = diagnose_rtn_action_feasibility(
                self.env, observation, physical_action, self.action_spec
            )
        native_dtype = getattr(self.action_space, "dtype", np.float32)
        return physical_action_to_native_action(
            physical_action, self.action_spec, dtype=native_dtype
        )

    __call__ = act


__all__ = [
    "ActionCoordinate",
    "PHYSICAL_UNIT_LLM_FAMILIES",
    "PhysicalUnitLLMPolicyAdapter",
    "action_spec_from_environment",
    "build_physical_unit_policy_prompt",
    "diagnose_rtn_action_feasibility",
    "physical_action_to_native_action",
]
