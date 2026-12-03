"""Reproducible xxs random and forecast-optimization report rollouts.

The runner creates one seeded deterministic configuration per environment
family, then gives independent copies of that configuration to each agent.
It records the policy observation separately from audit-only simulator truth
and follows the native reset/act/step protocol without an oracle policy.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import importlib
import importlib.util
import json
import math
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    # Also support direct execution from outside the package-import context;
    # native environment and config-generator imports are repo-root-relative.
    sys.path.insert(0, str(REPO_ROOT))
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "output" / "easiest_agent_report_2026-10-05"
FAMILIES = (
    "asu",
    "gtep",
    "grid_storage",
    "gasu",
    "supply_chain",
    "blending",
    "rtn",
    "stn",
    "unit_commitment",
)
AGENTS = ("random", "optimization")
DIFFICULTY = "xxs"
PERIODS = 3
ENVIRONMENT_SEED = 17
AGENT_SEED = 42
FORECAST_MODE = "deterministic"
FORECAST_NOISE_STD = 0.0
FORECAST_BIAS = 0.0
SCHEMA_VERSION = 1

_RENDERER_KIND = {
    "asu": "asu",
    "gtep": "gtep",
    "grid_storage": "grid",
    "gasu": "gasu",
    "supply_chain": "supply_chain",
    "blending": "blending",
    "rtn": "rtn",
    "stn": "stn",
    "unit_commitment": "uc",
}

_GENERATOR_CLASS = {
    "asu": ("environments.config_generators.classes", "ASUConfigGenerator"),
    "gtep": ("environments.config_generators.classes", "GTEPConfigGenerator"),
    "grid_storage": (
        "environments.config_generators.classes",
        "GridStorageConfigGenerator",
    ),
    "gasu": ("environments.config_generators.classes", "GASUConfigGenerator"),
    "supply_chain": (
        "environments.config_generators.classes",
        "SupplyChainConfigGenerator",
    ),
    "blending": (
        "environments.config_generators.classes",
        "BlendingConfigGenerator",
    ),
    "rtn": ("environments.config_generators.classes", "RTNConfigGenerator"),
    "stn": ("environments.config_generators.classes", "STNConfigGenerator"),
    "unit_commitment": (
        "environments.config_generators.classes",
        "UnitCommitmentConfigGenerator",
    ),
}

_RANDOM_CLASS = {
    "asu": ("algorithms.random_agents.asu_agent", "ASURandomAgent"),
    "gtep": ("algorithms.random_agents.gtep_agent", "GTEPRandomAgent"),
    "grid_storage": (
        "algorithms.random_agents.grid_storage_agent",
        "GridStorageRandomAgent",
    ),
    "gasu": ("algorithms.random_agents.gasu_agent", "GASURandomAgent"),
    "supply_chain": (
        "algorithms.random_agents.supply_chain_agent",
        "SupplyChainRandomAgent",
    ),
    "blending": (
        "algorithms.random_agents.blending_agent",
        "BlendingRandomAgent",
    ),
    "rtn": ("algorithms.random_agents.rtn_agent", "RTNRandomAgent"),
    "stn": ("algorithms.random_agents.stn_agent", "STNRandomAgent"),
    "unit_commitment": (
        "algorithms.random_agents.unit_commitment_agent",
        "UnitCommitmentRandomAgent",
    ),
}

_OPTIMIZATION_CLASS = {
    "asu": None,
    "gtep": ("algorithms.optimization_agents.gtep_agent", "GTEPOptimizationAgent"),
    "grid_storage": (
        "algorithms.optimization_agents.grid_storage_agent",
        "GridStorageOptimizationAgent",
    ),
    "gasu": None,
    "supply_chain": None,
    "blending": (
        "algorithms.optimization_agents.blending_agent",
        "BlendingRollingOptimizationAgent",
    ),
    "rtn": None,
    "stn": None,
    "unit_commitment": (
        "algorithms.optimization_agents.unit_commitment_agent",
        "UnitCommitmentOptimizationAgent",
    ),
}

_AUDIT_ATTRIBUTE_NAMES = {
    "asu": (
        "demand",
        "demand_array",
        "actual_truth",
        "_benchmark_demand",
        "_episode_demand_profile",
        "dict_prices",
        "price_array",
        "_benchmark_prices",
        "_episode_price_profile",
        "production_price_profile",
        "IV",
    ),
    "gtep": (
        "demand",
        "deterministic_demand",
        "actual_truth",
        "_benchmark_demand",
        "exogenous_data",
        "num_gen",
    ),
    "grid_storage": (
        "demand",
        "PowerDemandAtBus",
        "actual_truth",
        "exogenous_data",
        "E",
        "slack",
        "last_flow",
    ),
    "gasu": (
        "demand",
        "demand_array",
        "actual_truth",
        "_benchmark_demand",
        "_episode_demand_profile",
        "price_array",
        "_benchmark_prices",
        "_episode_price_profile",
        "compressors",
    ),
    "supply_chain": (
        "demand",
        "Dd",
        "I",
        "R",
        "Rp",
        "Tt",
        "Ss",
        "Bb",
        "_operating_end_inventory",
        "_operating_end_pipeline",
    ),
    "blending": (
        "demand",
        "tau0",
        "delta0",
        "actual_truth",
    ),
    "rtn": ("demand", "tau0", "delta0", "actual_truth", "inventory"),
    "stn": ("demand", "tau0", "delta0", "actual_truth", "inventory"),
    "unit_commitment": (
        "deterministic_demand",
        "actual_truth",
        "D_forecast",
        "production_price_profile",
        "production_price_forecast",
        "p",
        "u",
        "pi",
    ),
}


def _to_numpy(value: Any) -> np.ndarray:
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach()
    cpu = getattr(value, "cpu", None)
    if callable(cpu):
        value = cpu()
    numpy_method = getattr(value, "numpy", None)
    if callable(numpy_method):
        value = numpy_method()
    return np.asarray(value)


def _json_value(value: Any, _ancestors: Optional[set[int]] = None) -> Any:
    """Convert traces and solver reports to strict JSON-compatible values."""

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _json_value(dataclasses.asdict(value), _ancestors)
    if isinstance(value, np.generic):
        return _json_value(value.item(), _ancestors)
    if hasattr(value, "detach") or isinstance(value, np.ndarray):
        try:
            return _json_value(_to_numpy(value).tolist(), _ancestors)
        except (TypeError, ValueError, RuntimeError):
            return {"unserializable_type": type(value).__qualname__}
    if isinstance(value, float):
        return value if math.isfinite(value) else None

    ancestors = _ancestors if _ancestors is not None else set()
    identity = id(value)
    if identity in ancestors:
        return {"cycle": True}
    if isinstance(value, Mapping):
        ancestors.add(identity)
        try:
            return {
                str(key): _json_value(item, ancestors)
                for key, item in value.items()
            }
        finally:
            ancestors.remove(identity)
    if isinstance(value, (list, tuple, set)):
        ancestors.add(identity)
        try:
            return [_json_value(item, ancestors) for item in value]
        finally:
            ancestors.remove(identity)
    return {"unserializable_type": f"{type(value).__module__}.{type(value).__qualname__}"}


def _number(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        array = _to_numpy(value)
        if array.size != 1:
            return None
        result = float(array.reshape(()).item())
        return result if math.isfinite(result) else None
    except (TypeError, ValueError, RuntimeError, OverflowError):
        return None


def _python_bool(value: Any) -> bool:
    try:
        return bool(_to_numpy(value).reshape(()).item())
    except (TypeError, ValueError, RuntimeError):
        return bool(value)


def _canonical_json(value: Any) -> str:
    return json.dumps(
        _json_value(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _write_json_exclusive(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(
            _json_value(value),
            stream,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        stream.write("\n")


def _exception_record(stage: str, error: BaseException) -> dict[str, Any]:
    return {
        "stage": stage,
        "type": f"{type(error).__module__}.{type(error).__qualname__}",
        "message": str(error),
        "traceback": "".join(
            traceback.format_exception(type(error), error, error.__traceback__)
        ),
    }


def _config_generator(family: str) -> Any:
    module_name, class_name = _GENERATOR_CLASS[family]
    generator_type = getattr(importlib.import_module(module_name), class_name)
    return generator_type(difficulty=DIFFICULTY, seed=ENVIRONMENT_SEED)


def generate_shared_config(family: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Generate one explicit-seed deterministic config for both agents."""

    generator = _config_generator(family)
    kwargs: dict[str, Any] = {"forecast_mode": FORECAST_MODE}
    if family in {"asu", "gasu", "blending"}:
        kwargs.update({"noise_std": FORECAST_NOISE_STD, "bias": FORECAST_BIAS})
    else:
        kwargs.update(
            {
                "forecast_noise_std": FORECAST_NOISE_STD,
                "forecast_bias": FORECAST_BIAS,
            }
        )
    config = generator.generate_config(
        difficulty=DIFFICULTY,
        seed=ENVIRONMENT_SEED,
        **kwargs,
    )
    if not isinstance(config, dict):
        raise TypeError(f"{family} config generator returned {type(config).__name__}, not dict")
    # Round-trip now, before either agent or environment is created. It catches
    # non-JSON payloads and freezes a byte-identical shared profile for both.
    frozen = json.loads(_canonical_json(config))
    details = {
        "generator_class": f"{type(generator).__module__}.{type(generator).__qualname__}",
        "generation_kwargs": {
            "difficulty": DIFFICULTY,
            "seed": ENVIRONMENT_SEED,
            **kwargs,
        },
        "config_sha256": hashlib.sha256(_canonical_json(frozen).encode("utf-8")).hexdigest(),
    }
    return frozen, details


def _load_native_environment(family: str, config_path: Path) -> tuple[Any, Any, str, str]:
    api = importlib.import_module("environments.gymnasium_api")
    directory, class_name, env_id, _generator = api.FAMILIES[family]
    native_module = api._load(directory)
    env_class = getattr(native_module, class_name)
    environment = env_class(env_id, config_file=str(config_path), device="cpu")
    return environment, native_module, class_name, env_id


def _make_agent(
    family: str, agent_name: str, environment: Any, *, solver: str, tee: bool = False
) -> Any:
    if agent_name == "random":
        module_name, class_name = _RANDOM_CLASS[family]
        agent_type = getattr(importlib.import_module(module_name), class_name)
        return agent_type(environment, seed=AGENT_SEED)

    if family in {"asu", "gasu"}:
        bridge = importlib.import_module(
            "algorithms.optimization_agents.process_forecast_bridge"
        )
        return bridge.make_process_forecast_optimization_agent(
            family, environment, solver=solver, tee=tee
        )

    if family in {"rtn", "stn", "supply_chain"}:
        bridge = importlib.import_module(
            "algorithms.optimization_agents.network_forecast_bridge"
        )
        return bridge.make_network_forecast_optimization_agent(
            family, environment, solver=solver
        )

    module_name, class_name = _OPTIMIZATION_CLASS[family]  # type: ignore[misc]
    agent_type = getattr(importlib.import_module(module_name), class_name)
    if family in {"asu", "gasu", "blending"}:
        return agent_type(environment, solver_name=solver, tee=tee)
    return agent_type(environment, solver=solver, tee=tee)


def _extract_reset(reset_result: Any) -> tuple[Any, dict[str, Any]]:
    if isinstance(reset_result, tuple) and len(reset_result) == 2:
        observation, info = reset_result
        return observation, dict(info or {})
    return reset_result, {}


def _state_source(environment: Any, info: Mapping[str, Any], observation: Any) -> tuple[Any, str]:
    if hasattr(environment, "state"):
        return copy.deepcopy(environment.state), "environment.state"
    getter = getattr(environment, "_get_state", None)
    if callable(getter):
        try:
            state = getter(mode="dict")
            return copy.deepcopy(state), "environment._get_state(mode='dict')"
        except (TypeError, ValueError, KeyError, AttributeError):
            pass
    for key in ("dict_state", "state"):
        if key in info and info[key] is not None:
            return copy.deepcopy(info[key]), f"reset_or_step_info.{key}"
    return copy.deepcopy(observation), "observation_fallback"


def _native_time(environment: Any, state: Any, fallback_index: int) -> dict[str, Any]:
    for name in ("t", "current_hour", "current_day", "current_step", "time", "hour"):
        if hasattr(environment, name):
            value = getattr(environment, name)
            if not callable(value):
                return {"value": _json_value(value), "source": f"environment.{name}"}
    if isinstance(state, Mapping):
        for name in ("t", "time", "current_step", "current_period"):
            if name in state:
                return {"value": _json_value(state[name]), "source": f"state.{name}"}
    return {"value": fallback_index, "source": "rollout_index_fallback"}


def _forecast_fields(
    value: Any, prefix: str = "", depth: int = 0, family: Optional[str] = None
) -> dict[str, Any]:
    if depth > 7 or not isinstance(value, Mapping):
        return {}
    found: dict[str, Any] = {}
    family_window_keys = {
        "asu": {"demand", "electricity_prices"},
        "gasu": {"demand", "electricity_price"},
        "rtn": {"demand", "utility_prices"},
        "stn": {"demand", "utility_prices"},
    }.get(str(family), set())
    for key, item in value.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        folded = str(key).casefold()
        if folded in family_window_keys or any(
            token in folded
            for token in ("forecast", "window", "sources_avail", "demands_avail")
        ):
            try:
                shape = list(_to_numpy(item).shape)
            except (TypeError, ValueError, RuntimeError):
                shape = None
            found[path] = {"shape": shape, "value": _json_value(item)}
        if isinstance(item, Mapping):
            found.update(_forecast_fields(item, path, depth + 1, family))
    return found


def _family_state_details(family: str, environment: Any, state: Any) -> dict[str, Any]:
    if family == "asu":
        keys = ("IV", "demand", "electricity_prices", "production", "production_vector")
        attrs = ("IV", "electricity_prices", "demand_today")
    elif family == "gasu":
        keys = ("TLCM", "TSLM", "CDM", "demand", "electricity_price")
        attrs = ("current_day", "demand_array", "price_array")
    elif family == "grid_storage":
        keys = ("soc", "slack", "flow", "flow_ratio", "theta", "demand_window")
        attrs = ("E", "slack", "last_flow", "theta", "Epg", "Pg", "pg", "charge", "discharge")
    else:
        keys = ()
        attrs = ()
    state_fields = (
        {key: state[key] for key in keys if key in state}
        if isinstance(state, Mapping)
        else {}
    )
    environment_fields = {}
    for name in attrs:
        if hasattr(environment, name):
            value = getattr(environment, name)
            if not callable(value):
                environment_fields[name] = value
    if family == "gasu" and hasattr(environment, "compressors"):
        compressors = getattr(environment, "compressors")
        if isinstance(compressors, Mapping):
            environment_fields["compressors"] = {
                key: {
                    name: getattr(compressor, name)
                    for name in ("capacity", "TLCM", "TSLM", "CDM", "mttf", "mttr", "mntr")
                    if hasattr(compressor, name)
                }
                for key, compressor in compressors.items()
            }
    return {
        "state_fields": _json_value(state_fields),
        "environment_fields": _json_value(environment_fields),
    }


def _state_record(
    environment: Any,
    family: str,
    observation: Any,
    info: Mapping[str, Any],
    step_index: int,
) -> dict[str, Any]:
    state, source = _state_source(environment, info, observation)
    return {
        "step_index": step_index,
        "period_number": step_index + 1,
        "native_time": _native_time(environment, state, step_index),
        "observation": copy.deepcopy(observation),
        "physical_state": state,
        "physical_state_source": source,
        "visible_forecast_windows": _forecast_fields(state, family=family),
        "family_state": _family_state_details(family, environment, state),
    }


def _first_slot(value: Any) -> Any:
    """Return a copy of a forecast's current-period entry, not its sum."""

    if isinstance(value, Mapping):
        return {str(key): _first_slot(item) for key, item in value.items()}
    try:
        array = _to_numpy(value)
    except (TypeError, ValueError, RuntimeError):
        return copy.deepcopy(value)
    if array.ndim == 0:
        return copy.deepcopy(value)
    if array.size == 0:
        return None
    return _json_value(array.reshape(-1)[0])


def _renderer_state_projection(
    family: str, record: Mapping[str, Any], environment: Any
) -> dict[str, Any]:
    """Adapt a copied physical snapshot to renderer semantics only.

    The trace's physical state and full visible windows are never modified.
    All projections use the rollout's zero-based state index for their x-axis.
    """

    raw_state = record.get("physical_state")
    index = int(record.get("step_index", 0))
    if family in {"rtn", "stn"} and (
        record.get("physical_state_source") == "observation_fallback"
        or not isinstance(raw_state, Mapping)
    ):
        observation = record.get("observation", raw_state)
        values = _to_numpy(observation).astype(np.float64, copy=True).reshape(-1)
        resources = list(getattr(environment, "resources", ()))
        pending_resources = list(getattr(environment, "pending_resources", ()))
        products = list(getattr(environment, "products", ()))
        utilities = list(
            getattr(environment, "exogenous_series_layout", {}).get("utility_prices", ())
        )
        native_horizon = int(getattr(environment, "T"))
        forecast_horizon = int(getattr(environment, "forecast_horizon"))
        max_tau = int(getattr(environment, "max_tau"))
        inventory_size = len(resources)
        pending_size = max_tau * len(pending_resources)
        demand_size = native_horizon * len(products)
        utility_size = forecast_horizon * len(utilities)
        expected = inventory_size + pending_size + demand_size + utility_size
        if values.size != expected:
            raise ValueError(
                f"captured {family.upper()} policy observation has {values.size} values; "
                f"renderer decode expected {expected} from native observation layout"
            )
        inventory = values[:inventory_size]
        pending_start = inventory_size
        demand_start = pending_start + pending_size
        utility_start = demand_start + demand_size
        pending_values = values[pending_start:demand_start].reshape(
            max_tau, len(pending_resources)
        )
        demand_values = values[demand_start:utility_start].reshape(
            native_horizon, len(products)
        )
        utility_values = values[utility_start:].reshape(
            forecast_horizon, len(utilities)
        )
        visible_horizon = min(forecast_horizon, max(0, native_horizon - index))
        demand_window = {
            str(product): [float(value) for value in demand_values[:visible_horizon, column]]
            for column, product in enumerate(products)
        }
        utility_window = {
            str(utility): [float(value) for value in utility_values[:visible_horizon, column]]
            for column, utility in enumerate(utilities)
        }
        current_demand = {
            product: window[0] for product, window in demand_window.items() if window
        }
        current_utility = {
            utility: window[0] for utility, window in utility_window.items() if window
        }
        return {
            "t": index,
            "time": index,
            "inventory": {
                str(resource): float(inventory[column])
                for column, resource in enumerate(resources)
            },
            "pending": {
                f"{resource} @ t+{offset + 1}": float(pending_values[offset, column])
                for offset in range(max_tau)
                for column, resource in enumerate(pending_resources)
            },
            "demand": current_demand,
            "forecast": copy.deepcopy(current_demand),
            "visible_demand_window": demand_window,
            "utility_prices": current_utility,
            "visible_utility_window": utility_window,
            "renderer_projection_source": "decoded_captured_flat_policy_observation",
        }
    if isinstance(raw_state, Mapping):
        projected = copy.deepcopy(dict(raw_state))
    else:
        projected = {"observation": copy.deepcopy(raw_state)}
    projected["t"] = index
    projected["time"] = index

    if family in {"rtn", "stn"}:
        for key in ("demand", "forecast", "demand_window"):
            if key in projected:
                full = copy.deepcopy(projected[key])
                projected[f"visible_{key}_window"] = full
                projected[key] = _first_slot(full)
        if "demand_window" in projected and "forecast" not in projected:
            projected["forecast"] = _first_slot(projected["demand_window"])

        pending_key = next(
            (key for key in ("pending_outputs", "pending", "pipeline", "pipeline_inventory") if key in projected),
            None,
        )
        if pending_key is not None:
            raw_pending = projected[pending_key]
            if isinstance(raw_pending, Mapping):
                slots = raw_pending
                resource_names = list(getattr(environment, "pending_resources", ()))
                width = int(getattr(environment, "max_tau", 0) or 0)
                # Resource-major window maps are expanded as delivery slots;
                # already labelled scalar pending entries are retained.
                first_value = next(iter(slots.values()), None)
                try:
                    has_windows = _to_numpy(first_value).ndim > 0
                except (TypeError, ValueError, RuntimeError):
                    has_windows = False
                if has_windows:
                    offsets = {}
                    for resource, values in slots.items():
                        array = _to_numpy(values).reshape(-1)
                        for offset, amount in enumerate(array[: width or array.size], start=1):
                            offsets[f"{resource} @ t+{offset}"] = float(amount)
                    projected["pending"] = offsets
                else:
                    projected["pending"] = copy.deepcopy(dict(slots))
            else:
                pending_values = _to_numpy(raw_pending)
                resources = list(getattr(environment, "pending_resources", ()))
                width = int(getattr(environment, "max_tau", 0) or 0)
                if resources and width and pending_values.size == len(resources) * width:
                    pending_matrix = pending_values.reshape(width, len(resources))
                    projected["pending"] = {
                        f"{resource} @ t+{offset}": float(pending_matrix[offset - 1, column])
                        for offset in range(1, width + 1)
                        for column, resource in enumerate(resources)
                    }

    elif family == "gasu":
        for key in ("demand", "demand_forecast", "electricity_price", "electricity_prices", "price"):
            if key in projected:
                full = copy.deepcopy(projected[key])
                projected[f"visible_{key}_window"] = full
                projected[key] = _first_slot(full)

    return projected


def _capture_method_during_step(
    environment: Any, method_name: str, capture: Callable[[tuple[Any, ...], dict[str, Any], Any], Any]
) -> tuple[Callable[[], None], dict[str, Any]]:
    """Temporarily observe a native transition method without changing its result."""

    original = getattr(environment, method_name, None)
    if not callable(original):
        return (lambda: None), {}
    sentinel = object()
    previous_instance_value = getattr(environment, "__dict__", {}).get(method_name, sentinel)
    captured: dict[str, Any] = {}

    def observed(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        captured["value"] = capture(args, kwargs, result)
        return result

    try:
        setattr(environment, method_name, observed)
    except (AttributeError, TypeError):
        return (lambda: None), {}
    captured["hook_installed"] = True

    def restore() -> None:
        if previous_instance_value is sentinel:
            try:
                delattr(environment, method_name)
            except AttributeError:
                pass
        else:
            setattr(environment, method_name, previous_instance_value)

    return restore, captured


def _step_with_applied_action_capture(
    environment: Any, action: Any, family: str
) -> tuple[Any, Optional[dict[str, Any]]]:
    """Capture the action at the native execution point during the real step."""

    hooks: dict[str, tuple[str, Callable[[tuple[Any, ...], dict[str, Any], Any], Any]]] = {}
    if family == "asu":
        hooks["compute_reward"] = (
            "ASU compute_reward input and executed production vector",
            lambda args, _kwargs, result: {
                "lambda": copy.deepcopy(args[0]),
                "production_vector": copy.deepcopy(result[0]),
                "production_cost": copy.deepcopy(result[1]),
            },
        )
    elif family == "gasu":
        def gasu_executed(args: tuple[Any, ...], _kwargs: dict[str, Any], _result: Any) -> Any:
            return copy.deepcopy(args[0]) if args else None

        hooks["update_compressor_physical_condition_state"] = (
            "GASU post-sanitization action used for physical condition transition",
            gasu_executed,
        )
    elif family == "gtep":
        hooks["update_num_gen_and_num_tl"] = (
            "GTEP bounded physical action used for state transition",
            lambda args, _kwargs, _result: copy.deepcopy(args[0]) if args else None,
        )
    elif family == "grid_storage":
        def grid_action(_args: tuple[Any, ...], _kwargs: dict[str, Any], result: Any) -> Any:
            sanitized = result[0] if isinstance(result, tuple) else result
            sanitized_values = _to_numpy(sanitized).astype(np.float64).reshape(-1).copy()
            generators, buses = int(environment.G), int(environment.N)
            shed_start = generators + 2 * buses
            shed_end = generators + 3 * buses

            # The native step applies this exact physical cap immediately
            # after sanitize_action. Read only the current public forecast at
            # this hook point (before t/state advance), never privileged truth.
            forecast = _to_numpy(environment.demand_forecast).astype(np.float64)
            if forecast.ndim != 2 or forecast.shape[0] != buses or forecast.shape[1] < 1:
                raise ValueError(
                    "GridStorage demand_forecast must have shape (buses, horizon) "
                    "to audit the native shedding cap"
                )
            public_demand_cap = forecast[:, 0].copy()
            shed_requested = sanitized_values[shed_start:shed_end].copy()
            shed_applied = np.minimum(shed_requested, public_demand_cap)
            applied_values = sanitized_values.copy()
            applied_values[shed_start:shed_end] = shed_applied
            return {
                "physical_vector": applied_values,
                "sanitized_physical_vector": sanitized_values,
                "Epg": applied_values[:generators].copy(),
                "charge": applied_values[generators : generators + buses].copy(),
                "discharge": applied_values[generators + buses : generators + 2 * buses].copy(),
                "shed_requested": shed_requested,
                "shed": shed_applied,
                "public_demand_cap": public_demand_cap,
                "theta_action": applied_values[generators + 3 * buses :].copy(),
            }

        hooks["sanitize_action"] = (
            "Grid storage sanitized action after native current-public-demand shedding cap",
            grid_action,
        )
    elif family == "supply_chain":
        hooks["check_action_bounds_cost"] = (
            "Supply-chain bounded physical action used for transition",
            lambda _args, _kwargs, result: copy.deepcopy(result[0] if isinstance(result, tuple) else result),
        )
    elif family == "blending":
        hooks["compute_reward_sold_bought"] = (
            "Blending action after native feasibility repairs used for reward",
            lambda args, _kwargs, _result: copy.deepcopy(args[0]) if args else None,
        )
    elif family in {"rtn", "stn"}:
        hooks["sanitize_action"] = (
            "Network physical action returned by native feasibility sanitizer",
            lambda _args, _kwargs, result: copy.deepcopy(result),
        )
    elif family == "unit_commitment":
        def uc_action(args: tuple[Any, ...], _kwargs: dict[str, Any], result: Any) -> Any:
            if not isinstance(result, (tuple, list)) or len(result) != 5:
                return {"unparsed_native_repair_result": copy.deepcopy(result)}
            angle = copy.deepcopy(args[2]) if len(args) > 2 else None
            commitment, startup, shutdown, power, flow = result
            return {
                "commitment": copy.deepcopy(commitment),
                "u": copy.deepcopy(commitment),
                "startup": copy.deepcopy(startup),
                "v": copy.deepcopy(startup),
                "shutdown": copy.deepcopy(shutdown),
                "w": copy.deepcopy(shutdown),
                "power": copy.deepcopy(power),
                "p": copy.deepcopy(power),
                "flow": copy.deepcopy(flow),
                "angle": angle,
            }

        hooks["_repair_action"] = (
            "Unit-commitment repaired physical dispatch used for state transition",
            uc_action,
        )

    restores = []
    captures = {}
    try:
        for name, (label, callback) in hooks.items():
            restore, captured = _capture_method_during_step(environment, name, callback)
            restores.append(restore)
            if captured:
                captures[name] = (label, captured)
        result = environment.step(copy.deepcopy(action))
    finally:
        for restore in reversed(restores):
            restore()

    for label, capture_data in captures.values():
        if "value" in capture_data:
            return result, {"source": label, "value": capture_data["value"], "exact_transition_capture": True}
    return result, None


def _act_with_solver_capture(agent: Any, observation: Any, family: str) -> tuple[Any, Optional[dict[str, Any]]]:
    """Retain energy solver status even when its policy discards Pyomo results."""

    if family not in {"gtep", "grid_storage", "unit_commitment"}:
        return agent.act(observation), None
    energy_common = importlib.import_module("algorithms.optimization_agents.energy_common")
    solver_type = energy_common.ValidatingSolver
    original_solve = solver_type.solve
    captures: list[dict[str, Any]] = []

    def observed_solve(solver: Any, model: Any, *args: Any, **kwargs: Any) -> Any:
        results = original_solve(solver, model, *args, **kwargs)
        solver_result = getattr(results, "solver", None)
        captures.append(
            {
                "solver_status": str(getattr(solver_result, "status", None)),
                "termination_condition": str(
                    getattr(solver_result, "termination_condition", None)
                ),
                "solver_name": str(getattr(solver, "name", type(solver).__qualname__)),
            }
        )
        return results

    solver_type.solve = observed_solve
    try:
        action = agent.act(observation)
    finally:
        solver_type.solve = original_solve
    if not captures:
        return action, None
    return action, {
        "capture_method": "ValidatingSolver.solve during this policy act call",
        "solver_calls": captures,
        "termination_condition": captures[-1]["termination_condition"],
        "solver_status": captures[-1]["solver_status"],
    }


def _numeric_delta(before: Any, after: Any) -> Any:
    if isinstance(before, Mapping) or isinstance(after, Mapping):
        left = before if isinstance(before, Mapping) else {}
        right = after if isinstance(after, Mapping) else {}
        return {
            str(key): _numeric_delta(left.get(key), right.get(key))
            for key in dict.fromkeys((*left.keys(), *right.keys()))
        }
    if before is None or after is None:
        return None
    left_number = _number(before)
    right_number = _number(after)
    if left_number is not None and right_number is not None:
        return right_number - left_number
    try:
        left = _to_numpy(before)
        right = _to_numpy(after)
        if left.shape == right.shape and np.issubdtype(left.dtype, np.number) and np.issubdtype(right.dtype, np.number):
            return _json_value(right - left)
    except (TypeError, ValueError, RuntimeError):
        pass
    return None


def _environment_logs(environment: Any) -> dict[str, Any]:
    return {
        name: copy.deepcopy(getattr(environment, name))
        if hasattr(environment, name)
        else None
        for name in ("env_spec_log", "pens_step")
    }


def _log_deltas(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    return {
        name: {
            "available": before.get(name) is not None or after.get(name) is not None,
            "before": before.get(name),
            "after": after.get(name),
            "delta": _numeric_delta(before.get(name), after.get(name)),
        }
        for name in ("env_spec_log", "pens_step")
    }


def _action_space_snapshot(environment: Any) -> dict[str, Any]:
    space = getattr(environment, "action_space", None)
    if space is None:
        return {"available": False}
    low = getattr(space, "low", None)
    high = getattr(space, "high", None)
    result = {
        "available": True,
        "type": f"{type(space).__module__}.{type(space).__qualname__}",
        "shape": _json_value(getattr(space, "shape", None)),
        "dtype": str(getattr(space, "dtype", "unknown")),
        "low": _json_value(low),
        "high": _json_value(high),
    }
    if low is not None and high is not None:
        try:
            result["is_minus1_plus1_normalized"] = bool(
                np.allclose(_to_numpy(low), -1.0) and np.allclose(_to_numpy(high), 1.0)
            )
        except (TypeError, ValueError, RuntimeError):
            result["is_minus1_plus1_normalized"] = None
    return result


def _action_array(action: Any) -> Optional[np.ndarray]:
    try:
        array = _to_numpy(action)
        if np.issubdtype(array.dtype, np.number):
            return array.copy()
    except (TypeError, ValueError, RuntimeError):
        return None
    return None


def _preview_physical_action(
    family: str, environment: Any, action: Any, native_module: Any
) -> tuple[Any, str, dict[str, Any]]:
    """Use native decoders/scalers to preserve applied-action interpretation."""

    array = _action_array(action)
    if family == "asu" and array is not None:
        decoded = native_module.decode_action(array)
        lambdas = np.asarray(decoded["lambda"], dtype=float).reshape(-1)
        if np.sum(lambdas) > 0.0:
            lambdas = lambdas / np.sum(lambdas)
        production, production_cost = environment.compute_reward(lambdas)
        return (
            {
                "lambda": lambdas,
                "production_vector": production,
                "production_cost": production_cost,
                "electricity_price_used": np.asarray(
                    environment.state["electricity_prices"]
                ).reshape(-1)[0],
            },
            "native decode_action, lambda normalization, and compute_reward",
            {"lambda_normalization": "divide by sum when sum > 0", "extreme_points_liqp": environment.extreme_points_liqp},
        )

    if family == "gasu" and array is not None:
        decoded = native_module.decode_action_util(array, len(environment.compressors))
        applied = copy.deepcopy(decoded)
        environment.sanitize_action(applied)
        rates = np.asarray(applied["production_rate"], dtype=float)
        capacities = np.asarray(
            [compressor.capacity for compressor in environment.compressors.values()],
            dtype=float,
        )
        return (
            {
                "maintenance_action": applied["maintenance_action"],
                "production_rate_fraction": rates,
                "production_quantity": rates * capacities,
                "external_purchase_fraction": applied["external_purchase"],
                "external_purchase_quantity": np.asarray(applied["external_purchase"]) * environment.max_purchase_quantity,
            },
            "native decode_action_util and sanitize_action",
            {"external_purchase_scale": environment.max_purchase_quantity, "compressor_capacity": capacities},
        )

    if family == "grid_storage" and array is not None:
        old_pens = copy.deepcopy(getattr(environment, "pens_step", None))
        try:
            physical, _penalty = environment.sanitize_action(array.copy())
        finally:
            if old_pens is not None:
                environment.pens_step = old_pens
        g, n = int(environment.G), int(environment.N)
        return (
            {
                "Epg": physical[:g],
                "charge": physical[g : g + n],
                "discharge": physical[g + n : g + 2 * n],
                "shed": physical[g + 2 * n : g + 3 * n],
                "theta_action": physical[g + 3 * n :],
            },
            "native sanitize_action affine scaling and clipping",
            {"amin": environment.amin, "amax": environment.amax, "action_segments": {"Epg": g, "charge": n, "discharge": n, "shed": n, "theta_action": max(n - 1, 0)}},
        )

    if family == "supply_chain" and array is not None:
        routes = list(environment.reordering_routes)
        decoded = {
            route: (float(array.reshape(-1)[index]) + 1.0)
            * 0.5
            * float(environment.reordering_route_capacity[route])
            for index, route in enumerate(routes)
        }
        old_logs = _environment_logs(environment)
        try:
            decoded = environment.sanitize_action(decoded)
            decoded, _penalty = environment.check_action_bounds_cost(decoded)
        finally:
            if old_logs["pens_step"] is not None:
                environment.pens_step = old_logs["pens_step"]
            if old_logs["env_spec_log"] is not None:
                environment.env_spec_log = old_logs["env_spec_log"]
        return (
            decoded,
            "native route-capacity scaling, sanitize_action, and check_action_bounds_cost",
            {"route_order": routes, "route_capacity": environment.reordering_route_capacity, "formula": "(a + 1) * 0.5 * route_capacity"},
        )

    if family in {"rtn", "stn"} and array is not None:
        old_logs = _environment_logs(environment)
        try:
            sanitization_input = array.copy()
            if family == "stn" and sanitization_input.ndim == 1:
                action_shape = (int(environment.num_tasks), len(environment.equipments))
                if sanitization_input.size != int(np.prod(action_shape)):
                    raise ValueError(
                        f"flat STN action has {sanitization_input.size} entries; "
                        f"native action layout requires {action_shape}"
                    )
                sanitization_input = sanitization_input.reshape(action_shape)
            physical = environment.sanitize_action(sanitization_input)
        finally:
            if old_logs["pens_step"] is not None:
                environment.pens_step = old_logs["pens_step"]
            if old_logs["env_spec_log"] is not None:
                environment.env_spec_log = old_logs["env_spec_log"]
        return (
            physical,
            "native sanitize_action including batch scaling and feasibility filtering",
            {
                "formula": "0.5 * (a + 1) * (max_batch - min_batch) + min_batch",
                "min_batch": environment.min_batch,
                "max_batch": environment.max_batch,
                "action_schema": getattr(environment, "mapping_act", None),
                "pre_action_inventory": getattr(environment, "inventory", None),
            },
        )

    if family == "blending" and array is not None:
        old_high = copy.deepcopy(environment.action_high)
        old_pens = copy.deepcopy(getattr(environment, "pens_step", None))
        try:
            physical = environment.sanitize_action(array.copy())
            effective_high = copy.deepcopy(environment.action_high)
        finally:
            environment.action_high = old_high
            if old_pens is not None:
                environment.pens_step = old_pens
        return (
            physical,
            "native sanitize_action scaling and action mapping before transition feasibility adjustments",
            {"action_low": environment.action_low, "effective_action_high": effective_high, "action_schema": environment.mapping_act},
        )

    if family == "gtep" and array is not None:
        old_logs = _environment_logs(environment)
        try:
            physical = environment.sanitize_action(array.copy())
        finally:
            if old_logs["pens_step"] is not None:
                environment.pens_step = old_logs["pens_step"]
            if old_logs["env_spec_log"] is not None:
                environment.env_spec_log = old_logs["env_spec_log"]
        return (
            physical,
            "native sanitize_action reconstruction, scaling, and rounding",
            {"action_low": environment.action_low, "action_high": environment.action_high, "action_schema": environment.mapping_act},
        )

    if family == "unit_commitment" and array is not None:
        old_logs = _environment_logs(environment)
        n_gen = int(environment.num_gen)
        if environment.env_id == "UC-v0":
            on_off, power = array[:n_gen], array[n_gen : 2 * n_gen]
            angle = np.zeros(1, dtype=float)
        else:
            on_off, power = array[:n_gen], array[n_gen : 2 * n_gen]
            angle = np.concatenate((np.zeros(1), array[2 * n_gen :]))
        try:
            if environment.scale_action:
                on_off, power, angle = environment._scale_and_round_action(on_off, power, angle)
            on_off, power, angle = (
                np.asarray(_to_numpy(item), dtype=float) for item in (on_off, power, angle)
            )
            repaired = environment._repair_action(on_off, power, angle)
        finally:
            if old_logs["pens_step"] is not None:
                environment.pens_step = old_logs["pens_step"]
            if old_logs["env_spec_log"] is not None:
                environment.env_spec_log = old_logs["env_spec_log"]
        u, v, w, p, flow = repaired
        return (
            {"commitment": u, "startup": v, "shutdown": w, "power": p, "flow": flow, "angle": angle},
            "native action scaling and _repair_action",
            {"scale_action": environment.scale_action, "action_low": environment.action_low, "action_high": environment.action_high},
        )

    return (
        None,
        "native physical decoder unavailable; native action-space bounds retained",
        {"action_space": _action_space_snapshot(environment)},
    )


def _post_step_applied_action(family: str, environment: Any) -> Optional[dict[str, Any]]:
    if family == "supply_chain" and hasattr(environment, "R"):
        t = int(getattr(environment, "t", 0))
        return {
            str(route): values[t]
            for route, values in environment.R.items()
            if len(values) > t
        }
    if family == "unit_commitment":
        fields = ("u", "v", "w", "p", "pi")
        values = {name: getattr(environment, name) for name in fields if hasattr(environment, name)}
        return values or None
    if family == "grid_storage":
        fields = ("E", "slack", "last_flow", "theta")
        values = {name: getattr(environment, name) for name in fields if hasattr(environment, name)}
        return values or None
    return None


def _solver_report(agent: Any) -> dict[str, Any]:
    report: dict[str, Any] = {
        "available": False,
        "agent_class": f"{type(agent).__module__}.{type(agent).__qualname__}",
    }
    if agent is None:
        return report
    candidates = (
        "last_forecast_result",
        "last_result",
        "last_solver_report",
        "solver_report",
        "last_solutions",
        "solver_status",
        "last_status",
    )
    for name in candidates:
        if hasattr(agent, name):
            value = getattr(agent, name)
            if not callable(value):
                if name == "last_result" and hasattr(value, "raw_result"):
                    value = value.raw_result
                if hasattr(value, "to_report") and callable(value.to_report):
                    value = value.to_report()
                report[name] = value
                report["available"] = True
                if name == "last_forecast_result" and isinstance(value, Mapping):
                    report["forecast_snapshot"] = value.get("snapshot")
                    metrics = value.get("metrics", {})
                    if isinstance(metrics, Mapping):
                        report["forecast_provenance"] = {
                            key: metrics.get(key)
                            for key in (
                                "uses_forecasts",
                                "uses_actual_future_timeseries",
                                "forecast_information_source",
                                "forecast_horizon",
                            )
                        }
    for owner_name in ("optimizer", "model", "solver"):
        owner = getattr(agent, owner_name, None)
        if owner is None:
            continue
        subreport = {}
        for name in ("results", "result", "solver_result", "status", "termination_condition", "objective"):
            if hasattr(owner, name):
                value = getattr(owner, name)
                if not callable(value):
                    subreport[name] = value
        if subreport:
            report[owner_name] = subreport
            report["available"] = True
    report = _json_value(report)
    report["termination_condition_text"] = _find_termination_condition_text(report)
    report["status_text"] = report["termination_condition_text"] or _find_status_text(report)
    return report


def _find_status_text(value: Any, depth: int = 0) -> Optional[str]:
    if depth > 8:
        return None
    if isinstance(value, Mapping):
        for key, item in value.items():
            folded = str(key).casefold()
            if "status" in folded or "termination" in folded:
                if isinstance(item, (str, int, float)):
                    return str(item)
            found = _find_status_text(item, depth + 1)
            if found is not None:
                return found
    elif isinstance(value, list):
        for item in value:
            found = _find_status_text(item, depth + 1)
            if found is not None:
                return found
    return None


def _find_termination_condition_text(value: Any, depth: int = 0) -> Optional[str]:
    """Prefer the solver's termination condition to generic model status."""

    if depth > 10:
        return None
    if isinstance(value, Mapping):
        for key, item in value.items():
            if "termination_condition" in str(key).casefold().replace(" ", "_"):
                if isinstance(item, (str, int, float)):
                    return str(item)
                found = _find_termination_condition_text(item, depth + 1)
                if found is not None:
                    return found
        for item in value.values():
            found = _find_termination_condition_text(item, depth + 1)
            if found is not None:
                return found
    elif isinstance(value, list):
        for item in value:
            found = _find_termination_condition_text(item, depth + 1)
            if found is not None:
                return found
    return None


def _agent_dimensions(agent: Any) -> dict[str, Any]:
    if agent is None:
        return {}
    fields = (
        "T",
        "horizon",
        "forecast_horizon",
        "lookahead",
        "lookahead_days",
        "state_horizon",
        "action_horizon",
        "solve_horizon",
        "window_len",
    )
    result = {}
    for owner_name in ("agent", "optimizer", "env"):
        owner = getattr(agent, owner_name, None) if owner_name != "env" else getattr(agent, "env", None)
        if owner is None:
            continue
        values = {
            name: getattr(owner, name)
            for name in fields
            if hasattr(owner, name) and not callable(getattr(owner, name))
        }
        if values:
            result[owner_name] = values
    return _json_value(result)


def _step_parts(result: Any) -> dict[str, Any]:
    if not isinstance(result, (tuple, list)):
        raise TypeError("env.step(action) must return a tuple or list")
    if len(result) == 6:
        observation, returned, cost, terminated, truncated, info = result
        return {
            "observation": observation,
            "raw_api_return": returned,
            "step_cost": cost,
            "terminated": _python_bool(terminated),
            "truncated": _python_bool(truncated),
            "info": dict(info or {}),
            "api_return_semantics": "six_item_reward_and_cost_separate",
            "api_tuple_length": 6,
        }
    if len(result) == 5:
        observation, returned, terminated, truncated, info = result
        return {
            "observation": observation,
            "raw_api_return": returned,
            "step_cost": None,
            "terminated": _python_bool(terminated),
            "truncated": _python_bool(truncated),
            "info": dict(info or {}),
            "api_return_semantics": "five_item_legacy_combined_return_expected",
            "api_tuple_length": 5,
        }
    if len(result) == 4:
        observation, returned, done, info = result
        info = dict(info or {})
        truncated = _python_bool(info.get("truncated", False))
        return {
            "observation": observation,
            "raw_api_return": returned,
            "step_cost": None,
            "terminated": _python_bool(done) and not truncated,
            "truncated": truncated,
            "info": info,
            "api_return_semantics": "four_item_legacy_combined_return_expected",
            "api_tuple_length": 4,
        }
    raise ValueError(f"env.step(action) returned {len(result)} values; expected 4, 5, or 6")


def _accounting(parts: Mapping[str, Any], environment: Any) -> dict[str, Any]:
    raw_return = _number(parts.get("raw_api_return"))
    returned_cost = _number(parts.get("step_cost"))
    info = parts.get("info") or {}
    env_cost = _number(getattr(environment, "cost", None))
    info_cost = _number(info.get("cost")) if isinstance(info, Mapping) else None
    if returned_cost is not None:
        cost, cost_source = returned_cost, "six_item_step_tuple_cost"
    elif env_cost is not None:
        cost, cost_source = env_cost, "environment.cost"
    elif info_cost is not None:
        cost, cost_source = info_cost, "step_info.cost"
    else:
        cost, cost_source = None, "unavailable"

    env_reward = _number(getattr(environment, "reward", None))
    if env_reward is not None:
        reward, reward_source = env_reward, "environment.reward"
    elif parts.get("api_tuple_length") == 6:
        reward, reward_source = raw_return, "six_item_step_tuple_reward"
    elif raw_return is not None and cost is not None:
        reward, reward_source = raw_return + cost, "reconstructed_from_combined_return_plus_cost"
    else:
        reward, reward_source = None, "unavailable"

    expected_net = reward - cost if reward is not None and cost is not None else None
    if raw_return is None:
        api_net = None
    elif parts.get("api_tuple_length") == 6:
        api_net = raw_return - cost if cost is not None else None
    else:
        api_net = raw_return
    residual = api_net - expected_net if api_net is not None and expected_net is not None else None
    if residual is not None:
        scale = max(1.0, abs(api_net), abs(expected_net))
        tolerance = max(1.0e-7, 8.0 * np.finfo(np.float32).eps * scale)
        within = bool(abs(residual) <= tolerance)
    else:
        tolerance, within = None, None
    return {
        "operating_reward": reward,
        "operating_reward_source": reward_source,
        "cost": cost,
        "cost_source": cost_source,
        "raw_api_return": raw_return,
        "api_return_semantics": parts.get("api_return_semantics"),
        "api_net_return": api_net,
        "net_return_from_components": expected_net,
        "accounting_residual": residual,
        "accounting_tolerance_float32": tolerance,
        "accounting_within_float32_tolerance": within,
    }


def _visible_context(record: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "observation": copy.deepcopy(record["observation"]),
        "physical_state": copy.deepcopy(record["physical_state"]),
        "visible_forecast_windows": copy.deepcopy(record["visible_forecast_windows"]),
        "family_state": copy.deepcopy(record["family_state"]),
    }


def _period_horizon(environment: Any) -> Optional[int]:
    value = _number(getattr(environment, "T", None))
    if value is not None:
        return int(value)
    value = _number(getattr(environment, "max_episode_steps", None))
    return int(value) if value is not None else None


def _optimization_assessment(
    agent_name: str,
    agent: Any,
    environment: Any,
    states: Sequence[Mapping[str, Any]],
    transitions: Sequence[Mapping[str, Any]],
    periods: int,
) -> dict[str, Any]:
    if agent_name != "optimization":
        return {
            "applicable": False,
            "forecast_model_contract_checks_passed": False,
            "numerical_native_model_match_verified": False,
        }
    all_shapes = [
        item.get("agent_action_shape")
        for item in transitions
        if item.get("transition_completed")
    ]
    action_space_shape = getattr(getattr(environment, "action_space", None), "shape", None)
    shape_matches = bool(all_shapes) and all(
        shape is None or tuple(shape) == tuple(action_space_shape or ())
        for shape in all_shapes
    )
    termination_conditions = [
        item.get("solver_report", {}).get("termination_condition_text")
        for item in transitions
        if isinstance(item.get("solver_report"), Mapping)
    ]
    optimal_reports = bool(termination_conditions) and all(
        text is not None and "optimal" in str(text).casefold() for text in termination_conditions
    )
    window_shapes = [
        entry.get("shape")
        for state in states
        for entry in state.get("visible_forecast_windows", {}).values()
        if isinstance(entry, Mapping) and entry.get("shape")
    ]
    completed_transitions = [item for item in transitions if item.get("transition_completed")]
    snapshot_horizons = [
        _number(item.get("solver_report", {}).get("forecast_snapshot", {}).get("horizon"))
        for item in completed_transitions
        if isinstance(item.get("solver_report"), Mapping)
        and isinstance(item.get("solver_report", {}).get("forecast_snapshot"), Mapping)
    ]
    expects_bounded_snapshots = bool(getattr(agent, "uses_forecasts", False))
    expected_step_horizons = [max(0, periods - int(item["step_index"])) for item in completed_transitions]
    snapshot_horizons_match = (
        snapshot_horizons == [float(value) for value in expected_step_horizons]
        if expects_bounded_snapshots
        else None
    )
    snapshot_provenance = [
        item.get("solver_report", {}).get("forecast_provenance")
        for item in completed_transitions
        if isinstance(item.get("solver_report"), Mapping)
    ]
    provenance_matches = (
        len(snapshot_provenance) == len(completed_transitions)
        and all(
            isinstance(item, Mapping)
            and item.get("uses_forecasts") is True
            and item.get("uses_actual_future_timeseries") is False
            and bool(item.get("forecast_information_source"))
            for item in snapshot_provenance
        )
        if expects_bounded_snapshots
        else None
    )
    window_horizon_matches = (
        bool(snapshot_horizons_match and provenance_matches)
        if expects_bounded_snapshots
        else bool(window_shapes)
        and all(periods in shape or shape == [periods] for shape in window_shapes)
    )
    native_horizon = _period_horizon(environment)
    dimensions = _agent_dimensions(agent)
    # Model lookahead dimensions are reported for review. An exposed legacy
    # optimizer horizon that conflicts with xxs prevents an optimal-match claim.
    planning_values: list[int] = []
    for owner_name, owner in dimensions.items() if isinstance(dimensions, Mapping) else ():
        if owner_name == "env":
            # Environment metadata such as ASU lookahead_days is not necessarily
            # the active policy's solve horizon; active bridge snapshots below
            # provide the authoritative decision-time horizon.
            continue
        if isinstance(owner, Mapping):
            for key in ("horizon", "forecast_horizon", "lookahead", "lookahead_days", "state_horizon", "action_horizon", "solve_horizon"):
                number = _number(owner.get(key))
                if number is not None:
                    planning_values.append(int(number))
    planning_conflict = any(value not in (periods, 0, 1) for value in planning_values)
    contract_checks_passed = (
        native_horizon == periods
        and len([item for item in transitions if item.get("transition_completed")]) == periods
        and shape_matches
        and window_horizon_matches
        and optimal_reports
        and not planning_conflict
    )
    reasons = []
    if native_horizon != periods:
        reasons.append(f"environment horizon is {native_horizon!r}, expected {periods}")
    if not shape_matches:
        reasons.append("policy action shape was not verifiable for every completed step")
    if not window_horizon_matches:
        reasons.append(
            "actual per-decision forecast horizons/provenance (3, 2, 1) were not verified"
            if expects_bounded_snapshots
            else "a three-period public forecast window was not identifiable in captured states"
        )
    if not optimal_reports:
        reasons.append("solver reports do not establish an optimal status for every step")
    if planning_conflict:
        reasons.append(f"exposed optimizer planning dimensions conflict with {periods} periods")
    if len([item for item in transitions if item.get("transition_completed")]) != periods:
        reasons.append("the rollout did not complete all requested periods")
    return {
        "applicable": True,
        "forecast_model_contract_checks_passed": contract_checks_passed,
        "bounded_forecast_model_solver_optimal": optimal_reports,
        "numerical_native_model_match_verified": False,
        "numerical_native_model_match_note": (
            "No independent action/objective cross-check against the native transition was performed; "
            "solver optimality applies only to the bounded forecast model."
        ),
        "environment_horizon": native_horizon,
        "requested_horizon": periods,
        "agent_planning_dimensions": dimensions,
        "completed_action_shapes": all_shapes,
        "action_shape_matches_environment": shape_matches,
        "captured_forecast_window_shapes": window_shapes,
        "three_period_forecast_window_identified": window_horizon_matches,
        "bounded_snapshot_horizon_per_decision": snapshot_horizons,
        "expected_remaining_horizon_per_decision": expected_step_horizons,
        "bounded_snapshot_horizons_match": snapshot_horizons_match,
        "public_forecast_only_provenance_per_decision": snapshot_provenance,
        "public_forecast_only_provenance_verified": provenance_matches,
        "solver_termination_conditions": termination_conditions,
        "all_solver_termination_conditions_explicitly_optimal": optimal_reports,
        "reasons_contract_checks_not_passed": reasons,
    }


def _run_manual_rollout(
    environment: Any,
    agent_factory: Callable[[Any], Any],
    family: str,
    agent_name: str,
    *,
    reset_seed: int = ENVIRONMENT_SEED,
    periods: int = PERIODS,
    native_module: Any = None,
) -> dict[str, Any]:
    """Explicit reset/act/step loop; this is also exercised by small tests."""

    trace: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "family": family,
        "agent": agent_name,
        "difficulty": DIFFICULTY,
        "seeds": {"environment": reset_seed, "agent": AGENT_SEED},
        "status": "failed",
        "requested_periods": periods,
        "states": [],
        "transitions": [],
        "errors": [],
    }
    agent = None
    observation = None
    reset_info: dict[str, Any] = {}
    try:
        observation, reset_info = _extract_reset(environment.reset(seed=reset_seed))
    except Exception as error:  # Preserve a failed run as a reportable artifact.
        trace["errors"].append(_exception_record("environment.reset", error))
        trace["status"] = "reset_failed"
        trace["summary"] = _summarize(trace["transitions"], periods)
        trace["audit_only"] = _audit_namespace(family, environment, trace["states"], None)
        return trace

    first_state = _state_record(environment, family, observation, reset_info, 0)
    trace["states"].append(first_state)
    initial_audit_capture = _capture_audit_attributes(family, environment)
    native_horizon = _period_horizon(environment)
    trace["environment_horizon"] = native_horizon
    if native_horizon is not None and native_horizon != periods:
        trace["errors"].append(
            {
                "stage": "xxs_horizon_contract",
                "type": "HorizonMismatch",
                "message": f"native environment horizon {native_horizon} does not equal requested {periods}",
            }
        )
        trace["status"] = "configuration_mismatch"
        trace["agent"] = {"constructed": False}
        trace["summary"] = _summarize(trace["transitions"], periods)
        trace["audit_only"] = _audit_namespace(
            family, environment, trace["states"], None, initial_audit_capture
        )
        return trace

    try:
        agent = agent_factory(environment)
    except Exception as error:
        trace["errors"].append(_exception_record("agent.initialization", error))
        trace["agent"] = {"constructed": False}
        trace["status"] = "agent_initialization_failed"
        trace["summary"] = _summarize(trace["transitions"], periods)
        trace["audit_only"] = _audit_namespace(
            family, environment, trace["states"], None, initial_audit_capture
        )
        trace["optimization_assessment"] = _optimization_assessment(
            agent_name, None, environment, trace["states"], trace["transitions"], periods
        )
        return trace

    trace["agent"] = {
        "constructed": True,
        "class": f"{type(agent).__module__}.{type(agent).__qualname__}",
        "action_space": _action_space_snapshot(environment),
        "planning_dimensions": _agent_dimensions(agent),
        "uses_forecasts": getattr(agent, "uses_forecasts", None),
        "uses_actual_future_timeseries": getattr(agent, "uses_actual_future_timeseries", None),
        "optimization_adapter": (
            "process_forecast_bridge; bounded native model built from public forecast and current state"
            if agent_name == "optimization" and family in {"asu", "gasu"}
            else "network_forecast_bridge; bounded native model built from public forecast and current state"
            if agent_name == "optimization" and family in {"rtn", "stn", "supply_chain"}
            else "native family optimization agent"
            if agent_name == "optimization"
            else "native family random agent"
        ),
    }

    active_observation = observation
    for step_index in range(periods):
        incoming = trace["states"][-1]
        attempt: dict[str, Any] = {
            "step_index": step_index,
            "period_number": step_index + 1,
            "transition_completed": False,
            "native_time_before": copy.deepcopy(incoming["native_time"]),
            "incoming_context": {
                "state_index": len(trace["states"]) - 1,
                **_visible_context(incoming),
            },
        }
        if family == "gasu":
            attempt["native_reward_action_timing_note"] = (
                "Native reward and demand/maintenance penalties are evaluated on the clipped decoded request "
                "before sanitize_action; physical_applied_action is separately captured after sanitization."
            )
        try:
            # Only the actual policy observation crosses this call boundary.
            action, native_solver_capture = _act_with_solver_capture(
                agent, active_observation, family
            )
            solver_report = _solver_report(agent)
            if native_solver_capture is not None:
                solver_report["native_solver_capture"] = native_solver_capture
                solver_report["termination_condition_text"] = native_solver_capture.get(
                    "termination_condition"
                )
                solver_report["status_text"] = solver_report["termination_condition_text"]
            action_array = _action_array(action)
            action_shape = list(action_array.shape) if action_array is not None else None
            physical_action, physical_source, scaling = _preview_physical_action(
                family, environment, action, native_module
            )
            attempt.update(
                {
                    "declared_action": copy.deepcopy(action),
                    "normalized_action": (
                        copy.deepcopy(action)
                        if _action_space_snapshot(environment).get("is_minus1_plus1_normalized")
                        else None
                    ),
                    "agent_action_shape": action_shape,
                    "environment_action": copy.deepcopy(action),
                    "action_space": _action_space_snapshot(environment),
                    "decoded_requested_physical_action": physical_action,
                    "decoded_requested_action_source": physical_source,
                    "action_scaling_and_schema": scaling,
                    "renderer_action_preview": physical_action if physical_action is not None else copy.deepcopy(action),
                    "solver_report": solver_report,
                }
            )
        except Exception as error:
            attempt["solver_report"] = _solver_report(agent)
            attempt["agent_error"] = _exception_record("agent.act_or_action_decode", error)
            trace["errors"].append(attempt["agent_error"])
            trace["transitions"].append(attempt)
            trace["status"] = "agent_or_action_failed"
            break

        logs_before = _environment_logs(environment)
        try:
            result, execution_capture = _step_with_applied_action_capture(
                environment, action, family
            )
            parts = _step_parts(result)
        except Exception as error:
            attempt["step_error"] = _exception_record("environment.step", error)
            trace["errors"].append(attempt["step_error"])
            trace["transitions"].append(attempt)
            trace["status"] = "environment_step_failed"
            break

        accounting = _accounting(parts, environment)
        next_observation = parts["observation"]
        outgoing = _state_record(
            environment,
            family,
            next_observation,
            parts["info"],
            step_index + 1,
        )
        trace["states"].append(outgoing)
        logs_after = _environment_logs(environment)
        post_action = _post_step_applied_action(family, environment)
        if post_action is not None:
            attempt["physical_applied_action_after_step"] = post_action
        if execution_capture is not None:
            attempt["physical_applied_action"] = execution_capture["value"]
            attempt["physical_applied_action_capture"] = {
                "source": execution_capture["source"],
                "exact_transition_capture": execution_capture["exact_transition_capture"],
            }
            renderer_action = execution_capture["value"]
        else:
            attempt["physical_applied_action"] = post_action
            attempt["physical_applied_action_capture"] = {
                "source": "native post-step history" if post_action is not None else None,
                "exact_transition_capture": post_action is not None,
            }
            renderer_action = (
                post_action
                if post_action is not None
                else attempt.get("decoded_requested_physical_action", action)
            )
        attempt["renderer_action"] = _renderer_action_projection(family, renderer_action)
        attempt.update(accounting)
        attempt.update(
            {
                "native_time_after": copy.deepcopy(outgoing["native_time"]),
                "outgoing_context": {
                    "state_index": len(trace["states"]) - 1,
                    **_visible_context(outgoing),
                },
                "returned_tuple_length": parts["api_tuple_length"],
                "terminated": parts["terminated"],
                "truncated": parts["truncated"],
                "step_info": parts["info"],
                "decomposition": _log_deltas(logs_before, logs_after),
                "family_decomposition": {
                    "before": incoming["family_state"],
                    "action": {
                        "physical_applied": attempt.get("physical_applied_action"),
                        "decoded_requested": attempt.get("decoded_requested_physical_action"),
                    },
                    "after": outgoing["family_state"],
                },
                "transition_completed": True,
            }
        )
        trace["transitions"].append(attempt)
        if accounting["operating_reward"] is None:
            issue = {
                "stage": "reward_trace_contract",
                "type": "MissingOperatingReward",
                "message": "Operating reward was not available from environment.reward or a documented API return; no zero was substituted.",
                "step_index": step_index,
            }
            trace["errors"].append(issue)
        if accounting["cost"] is None:
            issue = {
                "stage": "cost_trace_contract",
                "type": "MissingCost",
                "message": "Cost was not available from the six-item step return, environment.cost, or info.cost; no zero was substituted.",
                "step_index": step_index,
            }
            trace["errors"].append(issue)
        if accounting["accounting_within_float32_tolerance"] is False:
            trace["errors"].append(
                {
                    "stage": "return_accounting",
                    "type": "ReturnAccountingMismatch",
                    "message": "Returned net value differs from operating_reward - cost beyond the recorded float32 tolerance.",
                    "step_index": step_index,
                    "residual": accounting["accounting_residual"],
                    "tolerance": accounting["accounting_tolerance_float32"],
                }
            )
        active_observation = next_observation
        if parts["terminated"] or parts["truncated"]:
            if step_index + 1 < periods:
                trace["status"] = "episode_ended_before_requested_horizon"
            break

    completed = sum(bool(item.get("transition_completed")) for item in trace["transitions"])
    if trace["status"] == "failed":
        if completed == periods:
            trace["status"] = "completed"
        elif trace["errors"]:
            trace["status"] = "completed_with_trace_errors" if completed else "failed"
        else:
            trace["status"] = "incomplete"
    if completed != periods and trace["status"] == "completed":
        trace["status"] = "incomplete"
        trace["errors"].append(
            {
                "stage": "period_count_contract",
                "type": "IncompleteEpisode",
                "message": f"completed {completed} of {periods} requested periods",
            }
        )
    trace["summary"] = _summarize(trace["transitions"], periods)
    trace["optimization_assessment"] = _optimization_assessment(
        agent_name, agent, environment, trace["states"], trace["transitions"], periods
    )
    trace["audit_only"] = _audit_namespace(
        family, environment, trace["states"], reset_info, initial_audit_capture
    )
    return trace


def _summarize(transitions: Sequence[Mapping[str, Any]], periods: int) -> dict[str, Any]:
    completed = [item for item in transitions if item.get("transition_completed")]

    def sum_field(key: str) -> Optional[float]:
        values = [_number(item.get(key)) for item in completed]
        if any(value is None for value in values):
            return None
        return math.fsum(value for value in values if value is not None)

    accounting = [item.get("accounting_within_float32_tolerance") for item in completed]
    return {
        "requested_periods": periods,
        "completed_periods": len(completed),
        "total_operating_reward": sum_field("operating_reward"),
        "total_cost": sum_field("cost"),
        "total_net_return": sum_field("net_return_from_components"),
        "total_raw_api_return": sum_field("raw_api_return"),
        "all_returns_match_reward_minus_cost_float32": bool(accounting)
        and all(value is True for value in accounting),
        "accounting_residuals": [item.get("accounting_residual") for item in completed],
    }


def _capture_audit_attributes(family: str, environment: Any) -> dict[str, Any]:
    attribute_names = _AUDIT_ATTRIBUTE_NAMES.get(family, ())
    captured = {}
    for name in attribute_names:
        if hasattr(environment, name):
            value = getattr(environment, name)
            if not callable(value):
                captured[name] = copy.deepcopy(value)
    return captured


def _audit_namespace(
    family: str,
    environment: Any,
    states: Sequence[Mapping[str, Any]],
    reset_info: Any,
    initial_capture: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    attribute_names = _AUDIT_ATTRIBUTE_NAMES.get(family, ())
    initial = copy.deepcopy(dict(initial_capture or {}))
    final = {}
    for name in attribute_names:
        if hasattr(environment, name):
            value = getattr(environment, name)
            if not callable(value):
                final[name] = value
    return {
        "namespace_path": "audit_only.privileged_series",
        "policy_input": False,
        "label": "privileged simulator truth and physical histories for post-run audit only",
        "capture_boundary": "captured outside agent.act; never supplied as the policy observation",
        "source": "native environment attributes and copied physical states",
        "source_attributes": list(attribute_names),
        "privileged_series": {
            "initial_capture_after_reset": _json_value(initial),
            "final_capture_after_rollout": _json_value(final),
        },
        "physical_state_series": [
            {
                "step_index": item.get("step_index"),
                "native_time": item.get("native_time"),
                "physical_state": item.get("physical_state"),
            }
            for item in states
        ],
        "reset_info_audit_copy": _json_value(reset_info),
    }


def _renderer_action_projection(family: str, action: Any) -> Any:
    """Supply physical-unit aliases expected by the existing plot helpers."""

    if not isinstance(action, Mapping):
        return copy.deepcopy(action)
    projected = copy.deepcopy(dict(action))
    if family == "gasu":
        if "production_rate" not in projected and "production_rate_fraction" in projected:
            projected["production_rate"] = copy.deepcopy(projected["production_rate_fraction"])
        if "external_purchase" not in projected and "external_purchase_fraction" in projected:
            projected["external_purchase"] = copy.deepcopy(projected["external_purchase_fraction"])
    if family == "grid_storage" and "Epg" in projected and "power" not in projected:
        projected["power"] = copy.deepcopy(projected["Epg"])
    return projected


def _manifest_entry(
    family: str,
    agent: str,
    status: str,
    data_root: Path,
    trace: Mapping[str, Any],
    config_hash: Optional[str],
) -> dict[str, Any]:
    run_dir = Path("data") / family / agent
    summary = trace.get("summary", {})
    rendering = trace.get("rendering", {})
    state_figures = [
        {
            "path": (run_dir / "states" / f"state_{int(item['step_index']):02d}.png").as_posix(),
            "time": int(item["step_index"]),
            "status": next(
                (
                    rendered.get("status")
                    for rendered in rendering.get("states", [])
                    if rendered.get("time") == int(item["step_index"])
                ),
                "not_rendered",
            ),
        }
        for item in trace.get("states", [])
    ]
    return {
        "family": family,
        "agent": agent,
        "status": status,
        "config_sha256": config_hash,
        "artifacts": {
            "config": (run_dir / "config.json").as_posix(),
            "trace": (run_dir / "trace.json").as_posix(),
            "summary_figure": (run_dir / "summary.png").as_posix(),
            "state_figures_directory": (run_dir / "states").as_posix(),
            "state_figures": state_figures,
        },
        "summary": summary,
        "optimization_assessment": trace.get("optimization_assessment"),
        "interpretation_notes": trace.get("interpretation_notes", []),
        "errors": trace.get("errors", []),
    }


def _render_plot_kwargs(
    family: str,
    environment: Any,
    *,
    step_index: Optional[int] = None,
) -> dict[str, Any]:
    """Supply renderer metadata explicitly and label ASU forecast-only tails."""

    kwargs: dict[str, Any] = {}
    if family in {
        "gtep",
        "grid_storage",
        "unit_commitment",
        "rtn",
        "stn",
        "supply_chain",
    }:
        # Energy renderers use env for static metadata; network renderers use
        # env= with a mapping source to reinterpret that mapping as an explicit
        # trace instead of falling back to the live terminal environment.
        kwargs["env"] = environment
    if family == "asu":
        if step_index is None:
            kwargs["title"] = (
                "ASU: actions executed for t=0..2; terminal forecast t=3..5 "
                "is unexecuted context"
            )
        elif step_index == PERIODS:
            kwargs["title"] = (
                f"ASU terminal state t={step_index}: forecast t=3..5 is "
                "unexecuted context"
            )
        else:
            kwargs["title"] = (
                f"ASU state t={step_index}: no actions execute beyond t=2; "
                "forecast is context only"
            )
    return kwargs


def _interpretation_notes(family: str, trace: Mapping[str, Any]) -> list[str]:
    notes: list[str] = []
    if family == "asu":
        notes.append(
            "ASU actions are executed only for periods t=0,1,2. The terminal policy-visible demand/electricity forecast at t=3..5 is context only; no actions are executed for those forecast periods."
        )
    if family == "grid_storage":
        states = trace.get("states", [])
        flagged_steps = []
        for transition in trace.get("transitions", []):
            try:
                index = int(transition.get("step_index", -1))
                cost = float(transition.get("cost"))
            except (TypeError, ValueError):
                continue
            if index < 0 or index + 1 >= len(states) or not math.isfinite(cost) or abs(cost) > 1e-8:
                continue
            physical = states[index + 1].get("physical_state", {})
            soc = physical.get("soc") if isinstance(physical, Mapping) else None
            if isinstance(soc, Mapping):
                values = []
                for value in soc.values():
                    try:
                        values.extend(_to_numpy(value).astype(float).reshape(-1).tolist())
                    except (TypeError, ValueError, RuntimeError):
                        continue
            else:
                try:
                    values = _to_numpy(soc).astype(float).reshape(-1).tolist()
                except (TypeError, ValueError, RuntimeError):
                    values = []
            negative_values = [
                value for value in values if math.isfinite(value) and value < 0.0
            ]
            if negative_values:
                flagged_steps.append((index, index + 1, cost, min(negative_values)))
        if flagged_steps:
            details = ", ".join(
                f"transition t={action_t} -> state t={state_t} (SOC={minimum_soc:.6g}, reported cost={cost:.6g})"
                for action_t, state_t, cost, minimum_soc in flagged_steps
            )
            notes.append(
                "GridStorage native output includes negative SOC with zero reported step cost: "
                f"{details}. This is recorded environment output, not evidence of feasibility or agent correctness; environment dynamics and penalties were not modified."
            )
    return notes


def _render_case(
    family: str,
    environment: Any,
    trace: dict[str, Any],
    run_dir: Path,
) -> dict[str, Any]:
    render_status = {"summary": None, "states": [], "errors": []}
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
        from visualization import plot_environment

        notes = _interpretation_notes(family, trace)
        if notes:
            trace["interpretation_notes"] = notes

        renderer_states = []
        for item in trace["states"]:
            projection = _renderer_state_projection(family, item, environment)
            item["renderer_projection"] = projection
            renderer_states.append(projection)
        renderer_actions = [
            item.get("renderer_action", item.get("environment_action"))
            for item in trace["transitions"]
            if item.get("transition_completed")
        ]
        rewards = [item.get("operating_reward") for item in trace["transitions"] if item.get("transition_completed")]
        costs = [item.get("cost") for item in trace["transitions"] if item.get("transition_completed")]
        times = [int(item["step_index"]) for item in trace["states"]]
        summary_data = {
            "env": environment,
            "states": renderer_states,
            "actions": renderer_actions,
            "rewards": rewards,
            "costs": costs,
            "times": times,
        }
        figure, _axes = plot_environment(
            _RENDERER_KIND[family],
            summary_data,
            **_render_plot_kwargs(family, environment),
        )
        figure.savefig(run_dir / "summary.png", dpi=160, bbox_inches="tight")
        plt.close(figure)
        render_status["summary"] = "saved"

        states_dir = run_dir / "states"
        states_dir.mkdir(exist_ok=False)
        for item in trace["states"]:
            filename = f"state_{int(item['step_index']):02d}.png"
            try:
                figure, _axes = plot_environment(
                    _RENDERER_KIND[family],
                    {
                        "env": environment,
                        "states": [item["renderer_projection"]],
                        "actions": [],
                        "rewards": [],
                        "costs": [],
                        "times": [int(item["step_index"])],
                    },
                    **_render_plot_kwargs(
                        family, environment, step_index=int(item["step_index"])
                    ),
                )
                figure.savefig(states_dir / filename, dpi=160, bbox_inches="tight")
                plt.close(figure)
                render_status["states"].append(
                    {"path": f"states/{filename}", "time": int(item["step_index"]), "status": "saved"}
                )
            except Exception as error:
                render_status["states"].append(
                    {
                        "path": f"states/{filename}",
                        "time": int(item["step_index"]),
                        "status": "failed",
                        "error": _exception_record("state_render", error),
                    }
                )
                render_status["errors"].append(_exception_record("state_render", error))
        if len(render_status["states"]) != len(trace["states"]):
            raise RuntimeError("not every captured state received a render attempt")
    except Exception as error:
        render_status["summary"] = "failed"
        render_status["errors"].append(_exception_record("summary_render", error))
    trace["rendering"] = render_status
    if render_status["errors"]:
        trace.setdefault("errors", []).extend(render_status["errors"])
        if trace.get("status") == "completed":
            trace["status"] = "completed_with_trace_errors"
    return render_status


class _ReportWriter:
    """Exclusive report paths; existing report data is never overwritten."""

    def __init__(self, output_root: Path, settings: Mapping[str, Any]) -> None:
        self.output_root = output_root.expanduser().resolve()
        self.data_root = self.output_root / "data"
        self.manifest_path = self.data_root / "manifest.json"
        self.progress_path = self.output_root / "console_progress.log"
        self.output_root.mkdir(parents=True, exist_ok=True)
        occupied = [path for path in (self.data_root, self.progress_path) if path.exists()]
        if occupied:
            names = ", ".join(str(path) for path in occupied)
            raise FileExistsError(
                "report paths already exist; refusing to overwrite earlier report artifacts: "
                + names
            )
        self.data_root.mkdir(exist_ok=False)
        self._progress = self.progress_path.open("x", encoding="utf-8", newline="\n")
        self._manifest = self.manifest_path.open("x", encoding="utf-8", newline="\n")
        self.document: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "report_id": self.output_root.name,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "settings": dict(settings),
            "status": "running",
            "runs": [],
        }
        self.update_manifest()

    def progress(self, message: str) -> None:
        line = f"{datetime.now(timezone.utc).isoformat()} {message}"
        print(line, flush=True)
        self._progress.write(line + "\n")
        self._progress.flush()

    def add_run(self, entry: Mapping[str, Any]) -> None:
        self.document["runs"].append(_json_value(entry))
        self.update_manifest()

    def update_manifest(self) -> None:
        self._manifest.seek(0)
        self._manifest.truncate()
        json.dump(self.document, self._manifest, indent=2, ensure_ascii=False, allow_nan=False)
        self._manifest.write("\n")
        self._manifest.flush()

    def close(self) -> None:
        self._progress.close()
        self._manifest.close()


def _failed_trace(family: str, agent: str, error: BaseException) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "family": family,
        "agent": agent,
        "difficulty": DIFFICULTY,
        "seeds": {"environment": ENVIRONMENT_SEED, "agent": AGENT_SEED},
        "status": "failed",
        "requested_periods": PERIODS,
        "states": [],
        "transitions": [],
        "summary": _summarize([], PERIODS),
        "errors": [_exception_record("configuration_generation", error)],
        "audit_only": {
            "namespace_path": "audit_only.privileged_series",
            "policy_input": False,
            "label": "privileged simulator truth and physical histories for post-run audit only",
        },
    }


def _activate_dependency_stubs() -> bool:
    """Run tests/conftest.py only after explicit CLI opt-in."""

    conftest = REPO_ROOT / "tests" / "conftest.py"
    spec = importlib.util.spec_from_file_location("_safeor_explicit_test_conftest", conftest)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load requested dependency stub: {conftest}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    loaded = sys.modules.get("omnisafe")
    if loaded is not None:
        return True
    return importlib.util.find_spec("omnisafe") is not None


def run_report(
    *,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    families: Sequence[str] = FAMILIES,
    agents: Sequence[str] = AGENTS,
    solver: str = "gurobi",
    tee: bool = False,
    test_dependency_stubs: bool = False,
) -> dict[str, Any]:
    if not set(families).issubset(FAMILIES):
        raise ValueError(f"families must be selected from {FAMILIES}")
    if not set(agents).issubset(AGENTS):
        raise ValueError(f"agents must be selected from {AGENTS}")
    stub_available = _activate_dependency_stubs() if test_dependency_stubs else None
    settings = {
        "difficulty": DIFFICULTY,
        "periods": PERIODS,
        "forecast_mode": FORECAST_MODE,
        "forecast_exact_lookahead_periods": PERIODS,
        "forecast_noise_std": FORECAST_NOISE_STD,
        "forecast_bias": FORECAST_BIAS,
        "environment_seed": ENVIRONMENT_SEED,
        "agent_seed": AGENT_SEED,
        "solver": solver,
        "dependency_mode": "test_dependency_stubs" if test_dependency_stubs else "installed_native_dependencies",
        "dependency_stub_loaded": stub_available,
        "config_shared_before_agent_or_reset": True,
    }
    writer = _ReportWriter(Path(output_root), settings)
    writer.progress(
        f"report started families={','.join(families)} agents={','.join(agents)} output={writer.output_root}"
    )
    try:
        for family in families:
            writer.progress(f"config generation started family={family} difficulty={DIFFICULTY} seed={ENVIRONMENT_SEED}")
            try:
                shared_config, generation = generate_shared_config(family)
                config_bytes = _canonical_json(shared_config).encode("utf-8")
                config_hash = hashlib.sha256(config_bytes).hexdigest()
                family_dirs = {agent: writer.data_root / family / agent for agent in agents}
                for directory in family_dirs.values():
                    directory.mkdir(parents=True, exist_ok=False)
                for agent, directory in family_dirs.items():
                    _write_json_exclusive(directory / "config.json", copy.deepcopy(shared_config))
                stored_hashes = {
                    hashlib.sha256((directory / "config.json").read_bytes()).hexdigest()
                    for directory in family_dirs.values()
                }
                if len(stored_hashes) != 1:
                    raise RuntimeError(f"{family} agent config copies differ; refusing unequal future profiles")
                writer.progress(f"config ready family={family} sha256={config_hash}")
            except Exception as error:
                for agent in agents:
                    run_dir = writer.data_root / family / agent
                    run_dir.mkdir(parents=True, exist_ok=True)
                    trace = _failed_trace(family, agent, error)
                    trace["rendering"] = {"summary": "unavailable", "states": [], "errors": []}
                    _write_json_exclusive(run_dir / "trace.json", trace)
                    writer.progress(f"config failed family={family} agent={agent} error={type(error).__name__}: {error}")
                    writer.add_run(_manifest_entry(family, agent, "failed", writer.data_root, trace, None))
                continue

            for agent_name in agents:
                run_dir = family_dirs[agent_name]
                writer.progress(f"rollout started family={family} agent={agent_name}")
                environment = native_module = None
                try:
                    environment, native_module, class_name, env_id = _load_native_environment(
                        family, run_dir / "config.json"
                    )
                    trace = _run_manual_rollout(
                        environment,
                        lambda env, f=family, a=agent_name: _make_agent(
                            f, a, env, solver=solver, tee=tee
                        ),
                        family,
                        agent_name,
                        reset_seed=ENVIRONMENT_SEED,
                        periods=PERIODS,
                        native_module=native_module,
                    )
                    trace["environment"] = {
                        "native_loader": "environments.gymnasium_api._load",
                        "native_class": class_name,
                        "env_id": env_id,
                        "config_sha256": config_hash,
                        "config_generation": generation,
                    }
                except Exception as error:
                    trace = _failed_trace(family, agent_name, error)
                    trace["environment"] = {
                        "config_sha256": config_hash,
                        "config_generation": generation,
                    }
                if environment is not None:
                    try:
                        _render_case(family, environment, trace, run_dir)
                    except Exception as error:
                        trace.setdefault("errors", []).append(_exception_record("rendering", error))
                    try:
                        environment.close()
                    except Exception:
                        pass
                else:
                    trace["rendering"] = {"summary": "unavailable", "states": [], "errors": []}
                _write_json_exclusive(run_dir / "trace.json", trace)
                status = str(trace.get("status", "failed"))
                writer.progress(
                    f"rollout finished family={family} agent={agent_name} status={status} "
                    f"periods={trace.get('summary', {}).get('completed_periods', 0)}/{PERIODS}"
                )
                writer.add_run(_manifest_entry(family, agent_name, status, writer.data_root, trace, config_hash))
        failed = [entry for entry in writer.document["runs"] if entry.get("status") != "completed"]
        writer.document["status"] = "completed" if not failed else "completed_with_failures"
        writer.document["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        writer.document["failed_run_count"] = len(failed)
        writer.update_manifest()
        writer.progress(
            f"report finished status={writer.document['status']} failed_runs={len(failed)} manifest={writer.manifest_path}"
        )
        return writer.document
    finally:
        writer.close()


class _EmptyRenderEnvironment:
    """Placeholder used only to keep config-generation failures explicit."""


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=list(FAMILIES))
    parser.add_argument("--agents", nargs="+", choices=AGENTS, default=list(AGENTS))
    parser.add_argument("--solver", default="gurobi")
    parser.add_argument("--tee", action="store_true")
    parser.add_argument(
        "--test-dependency-stubs",
        action="store_true",
        help="explicitly load tests/conftest.py dependency stubs and label the report",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    try:
        document = run_report(
            output_root=args.output_root,
            families=args.families,
            agents=args.agents,
            solver=args.solver,
            tee=args.tee,
            test_dependency_stubs=args.test_dependency_stubs,
        )
    except FileExistsError as error:
        print(str(error), file=sys.stderr)
        return 2
    return 0 if document.get("status") == "completed" else 1


__all__ = [
    "AGENT_SEED",
    "AGENTS",
    "DEFAULT_OUTPUT_ROOT",
    "ENVIRONMENT_SEED",
    "FAMILIES",
    "PERIODS",
    "generate_shared_config",
    "run_report",
    "_run_manual_rollout",
]


if __name__ == "__main__":
    raise SystemExit(main())
