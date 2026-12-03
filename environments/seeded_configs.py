"""Topology-preserving composition of independently seeded family configs.

Each native generator uses one seed for several unrelated draws. This adapter
generates candidates with the requested component seed and copies only the
family-specific fields owned by that component onto the parameter-seeded
configuration. It never changes graph, task, route, or horizon structure.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from numbers import Real
from typing import Any

from .config_generators import (
    ASUConfigGenerator,
    BlendingConfigGenerator,
    GASUConfigGenerator,
    GTEPConfigGenerator,
    GridStorageConfigGenerator,
    RTNConfigGenerator,
    STNConfigGenerator,
    SupplyChainConfigGenerator,
    UnitCommitmentConfigGenerator,
    get_difficulty,
)


_GENERATORS = {
    "rtn": RTNConfigGenerator,
    "stn": STNConfigGenerator,
    "supply_chain": SupplyChainConfigGenerator,
    "asu": ASUConfigGenerator,
    "gasu": GASUConfigGenerator,
    "blending": BlendingConfigGenerator,
    "gtep": GTEPConfigGenerator,
    "grid_storage": GridStorageConfigGenerator,
    "unit_commitment": UnitCommitmentConfigGenerator,
}

# These are the only scenario fields transplanted from a role-specific native
# candidate. Wildcards traverse an existing dict or list without changing it.
_ROLE_PATHS: dict[str, dict[str, tuple[tuple[str, ...], ...]]] = {
    "rtn": {
        "initial_state": (
            ("reactants", "*", "X0"),
            ("intermediates", "*", "X0"),
            ("products", "*", "X0"),
        ),
        "demand": (("demand",),),
        "prices": (("utility_costs",),),
        "parameters": (("tasks", "*", "Vmax"),),
    },
    "stn": {
        "initial_state": (
            ("reactants", "*", "X0"),
            ("intermediates", "*", "X0"),
            ("products", "*", "X0"),
        ),
        "demand": (("demand",),),
        "prices": (("utility_costs",),),
        "parameters": (("tasks", "*", "Vmax"),),
    },
    "supply_chain": {
        "initial_state": (("env_init_cfgs", "initial_inv"),),
        "demand": (("env_init_cfgs", "demand_parameters", "seed"),),
        "prices": (),
        "parameters": (),
    },
    "asu": {
        "initial_state": (
            ("IV_i",),
            ("benchmark", "initial_state"),
        ),
        "demand": (
            ("demand",),
            ("benchmark", "demand_profile"),
        ),
        "prices": (
            ("price",),
            ("benchmark", "price_profile"),
        ),
        "parameters": (),
    },
    "gasu": {
        "initial_state": (
            ("compressors", "*", "TLCM"),
            ("compressors", "*", "TSLM"),
            ("compressors", "*", "CDM"),
            ("benchmark", "initial_state"),
        ),
        "demand": (
            ("demand",),
            ("benchmark", "demand_profile"),
        ),
        "prices": (
            ("electricity_prices",),
            ("benchmark", "price_profile"),
        ),
        "parameters": (),
    },
    "blending": {
        "initial_state": (),
        "demand": (
            ("env_init_cfgs", "tau0"),
            ("env_init_cfgs", "delta0"),
            ("env_init_cfgs", "benchmark", "supply_profile"),
            ("env_init_cfgs", "benchmark", "demand_profile"),
        ),
        "prices": (),
        "parameters": (),
    },
    "gtep": {
        "initial_state": (),
        "demand": (("env_init_cfgs", "demand"),),
        "prices": (),
        "parameters": (
            ("env_init_cfgs", "maxgen"),
            ("env_init_cfgs", "tlcap"),
        ),
    },
    "grid_storage": {
        "initial_state": (("env_init_cfgs", "BatteryInitialCharge"),),
        "demand": (("env_init_cfgs", "PowerDemandAtBus"),),
        "prices": (),
        "parameters": (),
    },
    "unit_commitment": {
        "initial_state": (
            ("common", "p0"),
            ("common", "p0_prev"),
        ),
        "demand": (
            ("{env_id}", "deterministic_demand"),
            ("{env_id}", "loc"),
            ("{env_id}", "scale"),
        ),
        "prices": (),
        "parameters": (),
    },
}

_FORECAST_PATHS: dict[str, tuple[str, ...] | None] = {
    "rtn": ("forecast", "seed"),
    "stn": ("forecast", "seed"),
    "supply_chain": ("env_init_cfgs", "demand_parameters", "forecast_seed"),
    "asu": ("benchmark", "forecast", "seed"),
    "gasu": ("benchmark", "forecast", "seed"),
    "blending": ("env_init_cfgs", "benchmark", "forecast", "seed"),
    "gtep": None,
    "grid_storage": None,
    "unit_commitment": None,
}

_FORECAST_OPTION_PATHS: dict[str, dict[str, tuple[tuple[str, ...], ...]]] = {
    "rtn": {
        "forecast_mode": (("forecast", "mode"), ("forecast", "known_steps")),
        "forecast_noise_std": (("forecast", "noise_std"),),
        "forecast_bias": (("forecast", "bias"),),
    },
    "stn": {
        "forecast_mode": (("forecast", "mode"), ("forecast", "known_steps")),
        "forecast_noise_std": (("forecast", "noise_std"),),
        "forecast_bias": (("forecast", "bias"),),
    },
    "supply_chain": {
        "forecast_mode": (
            ("env_init_cfgs", "demand_parameters", "forecast_mode"),
            ("env_init_cfgs", "demand_parameters", "forecast_known_steps"),
        ),
        "forecast_noise_std": (
            ("env_init_cfgs", "demand_parameters", "forecast_noise_std"),
        ),
        "forecast_bias": (
            ("env_init_cfgs", "demand_parameters", "forecast_bias"),
        ),
    },
    "asu": {
        "forecast_mode": (
            ("benchmark", "forecast", "mode"),
            ("benchmark", "forecast", "known_steps"),
        ),
        "forecast_noise_std": (("benchmark", "forecast", "noise_std"),),
        "forecast_bias": (("benchmark", "forecast", "bias"),),
        "clip_min": (("benchmark", "forecast", "clip_min"),),
    },
    "gasu": {
        "forecast_mode": (
            ("benchmark", "forecast", "mode"),
            ("benchmark", "forecast", "known_steps"),
        ),
        "forecast_noise_std": (("benchmark", "forecast", "noise_std"),),
        "forecast_bias": (("benchmark", "forecast", "bias"),),
        "clip_min": (("benchmark", "forecast", "clip_min"),),
    },
    "blending": {
        "forecast_mode": (
            ("env_init_cfgs", "benchmark", "forecast", "mode"),
            ("env_init_cfgs", "benchmark", "forecast", "known_steps"),
        ),
        "forecast_noise_std": (
            ("env_init_cfgs", "benchmark", "forecast", "noise_std"),
        ),
        "forecast_bias": (("env_init_cfgs", "benchmark", "forecast", "bias"),),
        "clip_min": (("env_init_cfgs", "benchmark", "forecast", "clip_min"),),
    },
    "gtep": {
        "forecast_mode": (
            ("env_init_cfgs", "forecast_mode"),
            ("env_init_cfgs", "forecast_known_steps"),
        ),
        "forecast_noise_std": (("env_init_cfgs", "forecast_noise_std"),),
        "forecast_bias": (("env_init_cfgs", "forecast_bias"),),
    },
    "grid_storage": {
        "forecast_mode": (
            ("env_init_cfgs", "forecast_mode"),
            ("env_init_cfgs", "forecast_known_steps"),
        ),
        "forecast_noise_std": (("env_init_cfgs", "forecast_noise_std"),),
        "forecast_bias": (("env_init_cfgs", "forecast_bias"),),
    },
    "unit_commitment": {
        "forecast_mode": (
            ("common", "forecast_mode"),
            ("common", "forecast_known_steps"),
            ("common", "model_type"),
        ),
        "forecast_noise_std": (("common", "forecast_noise_std"),),
        "forecast_bias": (("common", "forecast_bias"),),
    },
}

_STATUS = {
    "initial_state": {
        "rtn": "consumed",
        "stn": "consumed",
        "supply_chain": "consumed",
        "asu": "consumed",
        "gasu": "consumed",
        "blending": "degenerate",
        "gtep": "unsupported",
        "grid_storage": "consumed",
        "unit_commitment": "consumed",
    },
    "demand": {family: "consumed" for family in _GENERATORS},
    "prices": {
        "rtn": "consumed",
        "stn": "consumed",
        "supply_chain": "degenerate",
        "asu": "consumed",
        "gasu": "consumed",
        "blending": "unsupported",
        "gtep": "unsupported",
        "grid_storage": "unsupported",
        "unit_commitment": "unsupported",
    },
    "parameters": {
        "rtn": "consumed",
        "stn": "consumed",
        "supply_chain": "degenerate",
        "asu": "degenerate",
        "gasu": "degenerate",
        "blending": "degenerate",
        "gtep": "consumed",
        "grid_storage": "degenerate",
        "unit_commitment": "degenerate",
    },
}

_NOTES = {
    ("rtn", "prices"): "Utility-cost profiles are seeded; elec_cost is constant.",
    ("stn", "prices"): "Utility-cost profiles are seeded; elec_cost is constant.",
    ("supply_chain", "prices"): "Route unit_price values are deterministic constants, not a seeded price profile.",
    ("supply_chain", "parameters"): "Native numerical parameters are deterministic; the seed changes provenance metadata only.",
    ("blending", "demand"): "The native demand seed also drives source availability; both native availability profiles are copied.",
    ("blending", "initial_state"): "The native initial material state is always empty.",
    ("blending", "parameters"): "Native numerical parameters are deterministic; the seed changes provenance metadata only.",
    ("blending", "prices"): "The generated family config has no exogenous price series.",
    ("asu", "parameters"): "Native numerical parameters are deterministic; the seed changes provenance metadata only.",
    ("gasu", "parameters"): "Native numerical parameters are deterministic; the seed changes provenance metadata only.",
    ("gtep", "initial_state"): "The existing helper returns tuple-keyed state, which this JSON-ready config API does not serialize.",
    ("gtep", "prices"): "The generated family config has no exogenous price series.",
    ("gtep", "parameters"): "maxgen and transmission capacities are parameter-seeded and remain fixed when only demand changes.",
    ("grid_storage", "prices"): "The generated family config has no exogenous price series.",
    ("grid_storage", "parameters"): "dmax_global is a fixed reference normalizer, not a seeded plant parameter.",
    ("unit_commitment", "initial_state"): "Initial dispatch p0 is transplanted from the initial-state candidate; commitment history remains fixed.",
    ("unit_commitment", "prices"): "A price profile is optional caller data; the family generator does not seed one.",
    ("unit_commitment", "parameters"): "Numerical plant parameters and commitment history are deterministic.",
}

_PARAMETER_METADATA_PATHS = {
    "rtn": ("seed",),
    "stn": ("seed",),
    "supply_chain": ("seed",),
    "asu": ("benchmark.seed",),
    "gasu": ("benchmark.seed",),
    "blending": ("env_init_cfgs.benchmark.seed",),
}

_STRUCTURAL_VALUE_KEYS = {
    "T",
    "time_periods",
    "episode_horizon",
    "forecast_horizon",
    "lookahead_horizon",
    "window_len",
    "forecast_length",
    "state_horizon",
    "DemandForecastHorizon",
    "num_gen",
    "num_bus",
    "num_line",
    "num_markets",
    "num_retailers",
    "num_distributors",
    "num_producers",
    "num_raw_distributors",
    "n_raw",
    "n_prod",
    "n_int_react",
    "n_int_prod",
    "n_equipment",
    "n_utility",
    "tau",
    "p",
    "raw_dist",
    "prod_dist",
    "int_react_dist",
    "int_prod_dist",
    "sigma",
    "sigma_lb",
    "sigma_ub",
}
_STRUCTURAL_ID_KEYS = {
    "Buses",
    "Generators",
    "TransmissionLines",
    "regions",
    "connections",
    "j_in",
    "j_out",
    "gen_bus",
    "bus_gen",
    "line_bus",
    "BusGeneratorLink",
    "raws",
    "prods",
    "int_react",
    "int_prod",
}
_SEED_METADATA_KEYS = {"seed", "difficulty", "family", "mode", "forecast_mode", "model_type"}


def _canonical_family(family: str) -> str:
    key = str(family).strip().lower()
    if key not in _GENERATORS:
        raise ValueError(f"unknown family {family!r}; choose one of {tuple(_GENERATORS)}")
    return key


def _resolve_seed(seeds: Mapping[str, Any], *path: str) -> int:
    value: Any = seeds
    for key in path:
        if not isinstance(value, Mapping) or key not in value:
            raise ValueError(f"missing seed value at {'.'.join(path)}")
        value = value[key]
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 0
        or value > 2**31 - 1
    ):
        raise ValueError(
            f"seed at {'.'.join(path)} must be an integer in [0, {2**31 - 1}]"
        )
    return value


def _native_forecast_kwargs(
    family: str, forecast_kwargs: Mapping[str, Any]
) -> dict[str, Any]:
    """Normalize shared forecast names to each native generator signature."""

    options = dict(forecast_kwargs)
    aliases = (("forecast_noise_std", "noise_std"), ("forecast_bias", "bias"))
    for shared_name, family_name in aliases:
        if shared_name in options and family_name in options:
            if not _equal_values(options[shared_name], options[family_name]):
                raise ValueError(
                    f"conflicting forecast options {shared_name!r} and {family_name!r}"
                )
            options.pop(family_name)
        elif family_name in options:
            options[shared_name] = options.pop(family_name)

    if family in {"asu", "gasu", "blending"}:
        options["noise_std"] = options.pop("forecast_noise_std", None)
        options["bias"] = options.pop("forecast_bias", None)
        if options["noise_std"] is None:
            options.pop("noise_std")
        if options["bias"] is None:
            options.pop("bias")
    return options


def _generate(
    family: str, difficulty: str, seed: int, forecast_kwargs: Mapping[str, Any]
) -> dict[str, Any]:
    generator = _GENERATORS[family](difficulty=difficulty, seed=seed)
    return generator.generate_config(seed=seed, **forecast_kwargs)


def _set_path(config: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    current = config
    for part in path[:-1]:
        child = current.get(part)
        if not isinstance(child, dict):
            raise ValueError(f"native config is missing declared field {'.'.join(path)}")
        current = child
    current[path[-1]] = int(value)


def _set_forecast_seed(config: dict[str, Any], family: str, seed: int) -> None:
    path = _FORECAST_PATHS[family]
    if path is not None:
        _set_path(config, path, seed)


def _copy_path(destination: Any, source: Any, path: tuple[str, ...], offset: int = 0) -> None:
    if offset == len(path):
        raise AssertionError("a copy path must end at a value")
    part = path[offset]
    if part == "*":
        if isinstance(destination, dict) and isinstance(source, Mapping):
            if destination.keys() != source.keys():
                raise ValueError("seed candidate changed mapping keys in a declared copy field")
            for key in destination:
                _copy_path(destination[key], source[key], path, offset + 1)
            return
        if isinstance(destination, list) and isinstance(source, list):
            if len(destination) != len(source):
                raise ValueError("seed candidate changed list length in a declared copy field")
            for index in range(len(destination)):
                _copy_path(destination[index], source[index], path, offset + 1)
            return
        raise ValueError("seed candidate has an incompatible wildcard copy field")

    if isinstance(destination, dict) and isinstance(source, Mapping):
        if part not in destination or part not in source:
            raise ValueError(f"seed candidate is missing declared field {'.'.join(path)}")
        if offset == len(path) - 1:
            destination[part] = deepcopy(source[part])
        else:
            _copy_path(destination[part], source[part], path, offset + 1)
        return

    if isinstance(destination, list) and isinstance(source, list):
        try:
            index = int(part)
        except ValueError as error:
            raise ValueError(f"invalid list index in copy path {'.'.join(path)}") from error
        if index >= len(destination) or index >= len(source):
            raise ValueError(f"seed candidate is missing declared field {'.'.join(path)}")
        if offset == len(path) - 1:
            destination[index] = deepcopy(source[index])
        else:
            _copy_path(destination[index], source[index], path, offset + 1)
        return

    raise ValueError(f"seed candidate is missing declared field {'.'.join(path)}")


def _equal_values(left: Any, right: Any) -> bool:
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(
            _equal_values(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            _equal_values(a, b) for a, b in zip(left, right)
        )
    try:
        return bool(left == right)
    except (TypeError, ValueError):
        return False


def _structure_difference(
    left: Any, right: Any, path: tuple[str, ...] = (), key: str | None = None
) -> tuple[str, ...] | None:
    if key in _STRUCTURAL_VALUE_KEYS or key in _STRUCTURAL_ID_KEYS:
        return None if _equal_values(left, right) else path

    if isinstance(left, Mapping) or isinstance(right, Mapping):
        if not isinstance(left, Mapping) or not isinstance(right, Mapping):
            return path
        if left.keys() != right.keys():
            return path
        for child in left:
            difference = _structure_difference(
                left[child], right[child], path + (str(child),), str(child)
            )
            if difference is not None:
                return difference
        return None

    if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
        if not isinstance(left, (list, tuple)) or not isinstance(right, (list, tuple)):
            return path
        if len(left) != len(right):
            return path
        for index, (left_item, right_item) in enumerate(zip(left, right)):
            difference = _structure_difference(
                left_item, right_item, path + (str(index),), None
            )
            if difference is not None:
                return difference
        return None

    if isinstance(left, Real) and not isinstance(left, bool):
        return None if isinstance(right, Real) and not isinstance(right, bool) else path
    if isinstance(left, str) and key in _SEED_METADATA_KEYS:
        return None if isinstance(right, str) else path
    if type(left) is not type(right):
        return path
    if isinstance(left, str) and left != right:
        return path
    return None


def _with_disposal_defaults(config: Mapping[str, Any]) -> Mapping[str, Any]:
    """Normalize optional RTN/STN rates for structure checks only."""
    products = config.get("products")
    if not isinstance(products, Mapping):
        return config
    return {
        **config,
        "products": {
            name: {"disposal_cost": 0.0, **product} if isinstance(product, Mapping) else product
            for name, product in products.items()
        },
    }


def _assert_compatible(
    reference: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    family: str,
    difficulty: str,
    label: str,
) -> None:
    if family in ("rtn", "stn"):
        reference = _with_disposal_defaults(reference)
        candidate = _with_disposal_defaults(candidate)
    else:
        reference = {"surplus_charge": 0.0, **reference}
        candidate = {"surplus_charge": 0.0, **candidate}
    difference = _structure_difference(reference, candidate)
    if difference is not None:
        field = ".".join(difference) or "<root>"
        raise ValueError(
            f"{label} is incompatible with the generated {family!r} "
            f"{difficulty!r} structure at {field}"
        )


def _resolved_paths(
    family: str, role: str, forecast_kwargs: Mapping[str, Any]
) -> tuple[tuple[str, ...], ...]:
    paths = _ROLE_PATHS[family].get(role, ())
    env_id = str(forecast_kwargs.get("env_id", "UC-v0"))
    return tuple(tuple(part.format(env_id=env_id) for part in path) for path in paths)


def _apply_grid_initial_state(
    config: dict[str, Any], difficulty: str, seed: int
) -> None:
    generator = GridStorageConfigGenerator(difficulty=difficulty, seed=seed)
    point = generator.generate_initial_point(seed=seed)
    config["env_init_cfgs"]["BatteryInitialCharge"] = {
        str(bus): float(value) for bus, value in point["soc"].items()
    }


def _capability(
    status: str,
    paths: tuple[tuple[str, ...], ...] = (),
    *,
    note: str = "",
    metadata_paths: tuple[str, ...] = (),
) -> dict[str, Any]:
    return {
        "status": status,
        "paths": tuple(".".join(path) for path in paths),
        "metadata_paths": metadata_paths,
        "note": note,
    }


def seed_capabilities(family: str) -> dict[str, Any]:
    """Describe which resolved seed roles each native family can consume.

    Consumed means the seed changes a declared native field. Degenerate means
    the native generator has that concept but the seed leaves its scenario
    values unchanged. Unsupported means the generated family has no such
    seeded field. Forecast-error seeds are stored explicitly even when a
    deterministic forecast mode makes them observationally inactive.
    """

    family = _canonical_family(family)
    result: dict[str, Any] = {"physical_world": {}, "information": {}}
    for role in ("initial_state", "demand", "prices", "parameters"):
        result["physical_world"][role] = _capability(
            _STATUS[role][family],
            _ROLE_PATHS[family].get(role, ()),
            note=_NOTES.get((family, role), ""),
            metadata_paths=(
                _PARAMETER_METADATA_PATHS.get(family, ())
                if role == "parameters"
                else ()
            ),
        )
    forecast_path = _FORECAST_PATHS[family]
    result["information"]["forecast_error"] = _capability(
        "consumed",
        (forecast_path,) if forecast_path is not None else (),
        note=(
            "Controls forecast-error randomness only; it does not change stored truth."
            if forecast_path is not None
            else "Consumed by SeededNativeEnv.reset using the resolved forecast_error seed; this family has no legacy config field."
        ),
    )
    return result


def generate_seeded_config(
    family: str,
    difficulty: str = "m",
    *,
    seeds: dict[str, Any],
    base_config: dict[str, Any] | None = None,
    **forecast_kwargs: Any,
) -> dict[str, Any]:
    """Compose one JSON-ready config from independent resolved seed roles.

    Seeds must contain physical_world values for initial_state, demand,
    prices, and parameters, plus information.forecast_error. Structural
    transfer is intentionally outside this API.
    """

    family = _canonical_family(family)
    level = get_difficulty(difficulty).name
    component_seeds = {
        role: _resolve_seed(seeds, "physical_world", role)
        for role in ("initial_state", "demand", "prices", "parameters")
    }
    forecast_seed = _resolve_seed(seeds, "information", "forecast_error")

    # GridStorage dmax_global is a profile-derived observation normalizer.
    # Keep its reference profile fixed even when callers vary the parameters
    # seed; a supplied base config may provide its own fixed reference value.
    parameter_seed = 0 if family == "grid_storage" else component_seeds["parameters"]
    generated = _generate(
        family, level, parameter_seed, _native_forecast_kwargs(family, forecast_kwargs)
    )
    _set_forecast_seed(generated, family, 0)
    if base_config is None:
        result = deepcopy(generated)
    else:
        result = deepcopy(base_config)
        # This metadata slot is part of this API; older hand-authored configs
        # with the same native topology may omit it.
        _set_forecast_seed(result, family, 0)
        _assert_compatible(
            generated,
            result,
            family=family,
            difficulty=level,
            label="base_config",
        )

    if _STATUS["parameters"][family] == "consumed":
        for path in _resolved_paths(family, "parameters", forecast_kwargs):
            _copy_path(result, generated, path)
    for path in _PARAMETER_METADATA_PATHS.get(family, ()):
        _copy_path(result, generated, tuple(path.split(".")))

    native_options = _native_forecast_kwargs(family, forecast_kwargs)
    explicit_options = {
        "forecast_mode": "forecast_mode" in forecast_kwargs,
        "forecast_noise_std": (
            "forecast_noise_std" in forecast_kwargs or "noise_std" in forecast_kwargs
        ),
        "forecast_bias": "forecast_bias" in forecast_kwargs or "bias" in forecast_kwargs,
        "clip_min": "clip_min" in forecast_kwargs,
    }
    for option, was_explicit in explicit_options.items():
        if not was_explicit:
            continue
        for path in _FORECAST_OPTION_PATHS[family].get(option, ()):
            _copy_path(result, generated, path)

    for role in ("initial_state", "demand", "prices"):
        if _STATUS[role][family] != "consumed":
            continue
        seed = component_seeds[role]
        candidate = _generate(
            family,
            level,
            seed,
            native_options,
        )
        _set_forecast_seed(candidate, family, 0)
        _assert_compatible(
            generated,
            candidate,
            family=family,
            difficulty=level,
            label=f"{role} seed candidate",
        )
        if family == "grid_storage" and role == "initial_state":
            _apply_grid_initial_state(result, level, seed)
        else:
            for path in _resolved_paths(family, role, forecast_kwargs):
                _copy_path(result, candidate, path)

    _set_forecast_seed(result, family, forecast_seed)
    return result


__all__ = ["generate_seeded_config", "seed_capabilities"]
