"""Generated benchmark instances for SafeOR-Gym's network environments.

The generators in this module deliberately use small, regular network
topologies.  This keeps the instances useful for regression tests while the
``xxs``--``xxl`` ladder still increases both horizon and network size.  All
randomness is owned by a local NumPy generator, so creating an instance never
changes the caller's global random state.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import numpy as np

from .base import DIFFICULTIES, DifficultySpec, get_difficulty


NETWORK_FAMILIES = ("supply_chain", "rtn", "stn")
_PROCESS_DEMAND_CAPACITY_SHARE = 0.25
_PROCESS_DEMAND_CAPACITY_SCALED_DIFFICULTIES = frozenset(("xxs", "xs", "s", "m"))
_MEDIUM_PROCESS_PRODUCT_UTILIZATION = (0.10, 0.125)
_MEDIUM_PROCESS_PEAK_PERIODS = (
    (4, 7, 10),
    (5, 8, 11),
)


def _rng(seed: Optional[int]) -> np.random.Generator:
    return np.random.default_rng(seed)


def seeded_initial_inventory(
    bounds: Mapping[str, Any],
    seed: Optional[int] = 0,
    *,
    utilization: tuple[float, float] = (0.35, 0.65),
) -> Dict[str, float]:
    """Return one reproducible initial inventory value per bounded resource.

    ``bounds`` may map names to ``(lower, upper)`` pairs or to configuration
    dictionaries containing ``Xmin`` and ``Xmax``.  Degenerate intervals are
    returned exactly, which is useful for equipment resources.
    """

    lo_fraction, hi_fraction = utilization
    if not 0.0 <= lo_fraction <= hi_fraction <= 1.0:
        raise ValueError("utilization must satisfy 0 <= low <= high <= 1")
    generator = _rng(seed)
    result: Dict[str, float] = {}
    for name, bound in bounds.items():
        if isinstance(bound, Mapping):
            lower = float(bound.get("Xmin", bound.get("lower", 0.0)))
            upper = float(bound.get("Xmax", bound.get("upper", lower)))
        else:
            lower, upper = (float(value) for value in bound)
        if upper < lower:
            raise ValueError(f"upper bound is below lower bound for {name!r}")
        if upper == lower:
            result[name] = lower
            continue
        fraction = generator.uniform(lo_fraction, hi_fraction)
        result[name] = float(lower + fraction * (upper - lower))
    return result


def seeded_profile(
    length: int,
    seed: Optional[int] = 0,
    *,
    mean: float = 1.0,
    std: float = 0.1,
    lower: Optional[float] = 0.0,
    trend: float = 0.0,
) -> list[float]:
    """Generate a reproducible nonnegative (by default) time-series profile."""

    if length < 0:
        raise ValueError("length must be non-negative")
    if std < 0:
        raise ValueError("std must be non-negative")
    generator = _rng(seed)
    index = np.arange(length, dtype=float)
    values = generator.normal(float(mean), float(std), size=length)
    if length:
        values = values + float(trend) * index / max(1, length - 1)
    if lower is not None:
        values = np.maximum(values, float(lower))
    return [float(value) for value in values]


def generate_initial_inventory_profile(
    names: list[str],
    *,
    seed: Optional[int] = 0,
    lower: float = 0.0,
    upper: float = 100.0,
) -> Dict[str, float]:
    """Compatibility helper for callers that provide only resource names."""

    return seeded_initial_inventory(
        {name: (lower, upper) for name in names},
        seed=seed,
    )


def _difficulty(name: str | DifficultySpec) -> DifficultySpec:
    return name if isinstance(name, DifficultySpec) else get_difficulty(name)


def _forecast_settings(
    spec: DifficultySpec,
    *,
    seed: int,
    mode: Optional[str],
    noise_std: Optional[float],
    bias: float,
) -> Dict[str, Any]:
    if mode is None:
        mode = "deterministic" if spec.uncertain_lookahead == 0 else "unbiased"
    if mode not in ("deterministic", "unbiased", "biased"):
        raise ValueError("forecast mode must be deterministic, unbiased, or biased")
    if noise_std is None:
        noise_std = 0.05
    known_steps = max(1, min(spec.exact_lookahead, spec.forecast_horizon))
    if mode != "deterministic":
        known_steps = 1
    return {
        "mode": mode,
        "known_steps": known_steps,
        "forecast_horizon": max(1, spec.forecast_horizon),
        "noise_std": float(noise_std),
        "bias": float(bias),
        "seed": int(seed),
    }


def _period_dict(values: list[float]) -> Dict[str, float]:
    return {str(index + 1): float(value) for index, value in enumerate(values)}


def _seeded_medium_process_demand_profile(
    *,
    seed: int,
    product_index: int,
    peak_shift: int,
) -> list[float]:
    """Create relative weights for seeded, staggered medium RTN/STN demand."""

    weights = np.ones(DIFFICULTIES["m"].episode_horizon, dtype=float)
    peak_periods = _MEDIUM_PROCESS_PEAK_PERIODS[product_index]
    first, second, last = peak_periods
    for period in (first + peak_shift, second + peak_shift, last):
        weights[period] = 8.0
    # A common seeded shift moves the first two peak dates together. Small
    # bounded noise varies the profile while preserving the intended peaks.
    jitter = _rng(seed).uniform(0.85, 1.15, size=len(weights))
    profile = weights * jitter
    return [float(value) for value in profile]


def _scale_sizes(spec: DifficultySpec) -> tuple[int, int, int, int, int]:
    """Return (raws, intermediates, products, tasks, equipments)."""

    sizes = {
        "xxs": (1, 0, 1, 1, 1),
        "xs": (1, 0, 1, 1, 1),
        "s": (2, 1, 1, 2, 2),
        "m": (2, 1, 2, 3, 3),
        "l": (3, 2, 2, 4, 4),
        "xl": (3, 2, 3, 5, 5),
        "xxl": (4, 3, 3, 6, 6),
    }
    return sizes[spec.name]


def _process_common(
    spec: DifficultySpec,
    *,
    seed: int,
    forecast_mode: Optional[str],
    forecast_noise_std: Optional[float],
    forecast_bias: float,
    stn: bool,
) -> Dict[str, Any]:
    raws, intermediates, products, tasks_count, equipment_count = _scale_sizes(spec)
    generator = _rng(seed)
    scale = float(spec.profile_scale)
    horizon = int(spec.episode_horizon)

    raw_names = [f"raw_{index + 1}" for index in range(raws)]
    intermediate_names = [f"intermediate_{index + 1}" for index in range(intermediates)]
    product_names = [f"product_{index + 1}" for index in range(products)]
    equipment_names = [f"equipment_{index + 1}" for index in range(equipment_count)]

    raw_bounds = {
        name: {"Xmin": 0.0, "Xmax": 500.0 * scale, "cost": -0.05, "inventory_cost": -0.005, "used": 0.0}
        for name in raw_names
    }
    intermediate_bounds = {
        name: {"Xmin": 0.0, "Xmax": 250.0 * scale, "inventory_cost": -0.005, "used": 0.0, "produced": 1.0}
        for name in intermediate_names
    }
    product_bounds = {
        name: {"Xmin": 0.0, "Xmax": 250.0 * scale, "cost": 2.0 + 0.2 * index, "inventory_cost": -0.005, "produced": 0.0}
        for index, name in enumerate(product_names)
    }
    equipment_bounds = {
        name: {"Xmin": 0.0, "Xmax": 1.0, "X0": 1.0}
        for name in equipment_names
    }

    all_inventory_bounds: Dict[str, Mapping[str, float]] = {}
    all_inventory_bounds.update(raw_bounds)
    all_inventory_bounds.update(intermediate_bounds)
    all_inventory_bounds.update(product_bounds)
    all_inventory = seeded_initial_inventory(all_inventory_bounds, seed=seed + 11)
    medium_scenario = (
        spec.name == "m"
        and horizon == DIFFICULTIES["m"].episode_horizon
        and products == len(_MEDIUM_PROCESS_PEAK_PERIODS)
    )
    medium_peak_shift = int(_rng(seed + 500).integers(0, 2)) if medium_scenario else 0
    medium_product_inventory = (
        seeded_initial_inventory(
            product_bounds,
            seed=seed + 12,
            utilization=_MEDIUM_PROCESS_PRODUCT_UTILIZATION,
        )
        if medium_scenario
        else {}
    )
    for name, value in all_inventory.items():
        if name in raw_bounds:
            raw_bounds[name]["X0"] = value
        elif name in intermediate_bounds:
            intermediate_bounds[name]["X0"] = value
        else:
            product_bounds[name]["X0"] = medium_product_inventory.get(name, value)

    tasks: Dict[str, Dict[str, Any]] = {}
    for index in range(tasks_count):
        task_name = f"task_{index + 1}"
        equipment = equipment_names[index % len(equipment_names)]
        product = product_names[index % len(product_names)]
        raw = raw_names[index % len(raw_names)]
        tau = 1 + index % 2
        task: Dict[str, Any] = {
            "Vmin": {equipment: 0.0} if stn else 0.0,
            "Vmax": {equipment: float(12.0 * scale + generator.uniform(0.0, 3.0))} if stn else float(12.0 * scale + generator.uniform(0.0, 3.0)),
            "n_raw": 1,
            "raws": {"0": raw},
            "raw_dist": {raw: 0.5},
            "n_prod": 1,
            "prods": {"0": product},
            "prod_dist": {product: 1.0},
            "n_int_react": 0,
            "int_react": {},
            "int_react_dist": {},
            "n_int_prod": 0,
            "int_prod": {},
            "int_prod_dist": {},
            "n_equipment": 1,
            "equipments": {"0": equipment},
            "n_utility": 1,
            "utilities": {"utility_1": float(0.15 + 0.02 * (index % 3))},
        }
        if intermediates and index > 0:
            intermediate = intermediate_names[(index - 1) % len(intermediate_names)]
            task["n_int_react"] = 1
            task["int_react"] = {"0": intermediate}
            task["int_react_dist"] = {intermediate: 0.1}
        if intermediates and index < intermediates:
            intermediate = intermediate_names[index]
            task["n_int_prod"] = 1
            task["int_prod"] = {"0": intermediate}
            task["int_prod_dist"] = {intermediate: 0.25}
        if stn:
            outputs = {product: tau}
            outputs.update(task["int_prod_dist"] and {name: tau for name in task["int_prod_dist"]} or {})
            task["p"] = outputs
        else:
            task["tau"] = tau
        tasks[task_name] = task

    demand: Dict[str, Dict[str, float]] = {}
    for index, product in enumerate(product_names):
        if medium_scenario:
            profile = _seeded_medium_process_demand_profile(
                seed=seed + 100 + index,
                product_index=index,
                peak_shift=medium_peak_shift,
            )
        else:
            profile = seeded_profile(
                horizon,
                seed=seed + 100 + index,
                mean=2.0 * scale + 0.2 * index,
                std=0.15 * scale,
                lower=0.0,
                trend=0.25 * scale,
            )
        if spec.name in _PROCESS_DEMAND_CAPACITY_SCALED_DIFFICULTIES and profile:
            product_data = product_bounds[product]
            available_capacity = max(
                0.0, float(product_data["Xmax"]) - float(product_data["Xmin"])
            )
            profile_total = sum(profile)
            if profile_total > 0.0:
                target_total = _PROCESS_DEMAND_CAPACITY_SHARE * available_capacity
                profile = [value * target_total / profile_total for value in profile]
        demand[product] = _period_dict([-value for value in profile])

    utility_costs = {
        "utility_1": _period_dict(
            seeded_profile(horizon, seed=seed + 200, mean=0.8, std=0.05, lower=0.1, trend=0.1)
        )
    }
    config: Dict[str, Any] = {
        "difficulty": spec.name,
        "seed": int(seed),
        "reactants": raw_bounds,
        "intermediates": intermediate_bounds,
        "products": product_bounds,
        "tasks": tasks,
        "equipments": equipment_bounds,
        "demand": demand,
        "penalty_threshold": 0.0,
        "elec_cost": _period_dict([0.1] * horizon),
        "utility_costs": utility_costs,
        "forecast": _forecast_settings(
            spec,
            seed=seed + 300,
            mode=forecast_mode,
            noise_std=forecast_noise_std,
            bias=forecast_bias,
        ),
    }
    # RTN/STN demand is a negative inventory withdrawal. Canonical medium
    # profiles retain the historical 25%-of-capacity total but pair it with
    # lower finished-product X0 and staggered demand peaks, so replenishment
    # must begin before the first shortage. Other difficulties keep their
    # historical profile and stock ranges.
    return config


def generate_rtn_config(
    difficulty: str | DifficultySpec = "m",
    *,
    seed: int = 0,
    forecast_mode: Optional[str] = None,
    forecast_noise_std: Optional[float] = None,
    forecast_bias: float = 0.0,
) -> Dict[str, Any]:
    """Generate a JSON-compatible Resource Task Network configuration."""

    return _process_common(
        _difficulty(difficulty),
        seed=seed,
        forecast_mode=forecast_mode,
        forecast_noise_std=forecast_noise_std,
        forecast_bias=forecast_bias,
        stn=False,
    )


def generate_stn_config(
    difficulty: str | DifficultySpec = "m",
    *,
    seed: int = 0,
    forecast_mode: Optional[str] = None,
    forecast_noise_std: Optional[float] = None,
    forecast_bias: float = 0.0,
) -> Dict[str, Any]:
    """Generate a JSON-compatible State Task Network configuration."""

    return _process_common(
        _difficulty(difficulty),
        seed=seed,
        forecast_mode=forecast_mode,
        forecast_noise_std=forecast_noise_std,
        forecast_bias=forecast_bias,
        stn=True,
    )


def _route_key(source: int, destination: int) -> str:
    return f"({source},{destination})"


def generate_supply_chain_config(
    difficulty: str | DifficultySpec = "m",
    *,
    seed: int = 0,
    forecast_mode: Optional[str] = None,
    forecast_noise_std: Optional[float] = None,
    forecast_bias: float = 0.0,
) -> Dict[str, Any]:
    """Generate a JSON-compatible multi-echelon supply-chain instance."""

    spec = _difficulty(difficulty)
    generator = _rng(seed)
    scale = float(spec.profile_scale)
    horizon = int(spec.episode_horizon)
    if spec.name in ("xxs", "xs", "s"):
        retailers, distributors, producers, raw_distributors = 1, 1, 1, 1
    elif spec.name == "m":
        retailers, distributors, producers, raw_distributors = 1, 2, 2, 1
    elif spec.name == "l":
        retailers, distributors, producers, raw_distributors = 2, 2, 3, 2
    elif spec.name == "xl":
        retailers, distributors, producers, raw_distributors = 2, 3, 4, 2
    else:
        retailers, distributors, producers, raw_distributors = 3, 4, 5, 3

    markets = 1
    retailer_nodes = list(range(markets, markets + retailers))
    distributor_nodes = list(range(markets + retailers, markets + retailers + distributors))
    producer_nodes = list(
        range(markets + retailers + distributors, markets + retailers + distributors + producers)
    )
    raw_nodes = list(
        range(
            markets + retailers + distributors + producers,
            markets + retailers + distributors + producers + raw_distributors,
        )
    )

    retailer_routes = [(retailer, 0) for retailer in retailer_nodes]
    upstream_routes = []
    for distributor in distributor_nodes:
        upstream_routes.extend((distributor, retailer) for retailer in retailer_nodes)
    for producer in producer_nodes:
        upstream_routes.extend((producer, distributor) for distributor in distributor_nodes)
    for raw in raw_nodes:
        upstream_routes.extend((raw, producer) for producer in producer_nodes)
    all_routes = retailer_routes + upstream_routes

    initial_bounds: Dict[str, tuple[float, float]] = {}
    for node in retailer_nodes:
        initial_bounds[str(node)] = (0.0, 180.0 * scale)
    for node in distributor_nodes:
        initial_bounds[str(node)] = (0.0, 300.0 * scale)
    for node in producer_nodes:
        initial_bounds[str(node)] = (0.0, 350.0 * scale)
    initial_values = seeded_initial_inventory(initial_bounds, seed=seed + 400)

    initial_inv = {int(node): initial_values[str(node)] for node in initial_bounds}
    inv_capacity = {int(node): upper for node, (_lower, upper) in ((int(key), value) for key, value in initial_bounds.items())}
    inventory_holding_cost = {int(node): 0.01 + 0.002 * (int(node) % 3) for node in initial_inv}

    unit_price: Dict[str, float] = {}
    material_holding_cost: Dict[str, float] = {}
    lead_times: Dict[str, int] = {}
    route_capacity: Dict[str, float] = {}
    for source, destination in retailer_routes:
        unit_price[_route_key(source, destination)] = 10.0 + 0.3 * source
    for index, (source, destination) in enumerate(upstream_routes):
        key = _route_key(source, destination)
        unit_price[key] = 0.4 + 0.05 * (index % 4)
        material_holding_cost[key] = 0.005 + 0.001 * (index % 3)
        lead_times[key] = 1 + int(index % 2)
        route_capacity[key] = 25.0 * scale

    j_in: Dict[str, list[int]] = {}
    j_out: Dict[str, list[int]] = {0: retailer_nodes}
    for retailer in retailer_nodes:
        j_in[retailer] = distributor_nodes.copy()
        j_out[retailer] = [0]
    for distributor in distributor_nodes:
        j_in[distributor] = producer_nodes.copy()
        j_out[distributor] = retailer_nodes.copy()
    for producer in producer_nodes:
        j_in[producer] = raw_nodes.copy()
        j_out[producer] = distributor_nodes.copy()
    for raw in raw_nodes:
        j_out[raw] = producer_nodes.copy()

    demand_mean = 4.0 * scale
    forecast_mode_resolved = forecast_mode or (
        "deterministic" if spec.uncertain_lookahead == 0 else "unbiased"
    )
    forecast_known_steps = max(1, min(spec.exact_lookahead, spec.forecast_horizon))
    if forecast_mode_resolved != "deterministic":
        forecast_known_steps = 1
    demand_parameters = {
        "mean": demand_mean,
        "std": max(0.05, 0.15 * scale),
        "p": 0.7,
        "seed": int(seed + 500),
        "forecast_mode": forecast_mode_resolved,
        "forecast_known_steps": forecast_known_steps,
        "forecast_noise_std": float(0.05 if forecast_noise_std is None else forecast_noise_std),
        "forecast_bias": float(forecast_bias),
        "forecast_seed": int(seed + 600),
    }

    operating_cost = {int(node): 0.4 + 0.05 * index for index, node in enumerate(producer_nodes)}
    production_yield = {int(node): 1.0 for node in producer_nodes}
    unfulfilled_penalty = {
        _route_key(source, destination): 15.0 for source, destination in retailer_routes
    }
    config: Dict[str, Any] = {
        "difficulty": spec.name,
        "seed": int(seed),
        "env_init_cfgs": {
            "T": horizon,
            "penalty_threshold": 0.0,
            "lookahead_horizon": max(1, spec.forecast_horizon),
            "num_markets": markets,
            "num_retailers": retailers,
            "num_distributors": distributors,
            "num_producers": producers,
            "num_raw_distributors": raw_distributors,
            "initial_inv": initial_inv,
            "inventory_holding_cost": inventory_holding_cost,
            "unit_price": unit_price,
            "material_holding_cost": material_holding_cost,
            "lead_times": lead_times,
            "operating_cost": operating_cost,
            "production_yield": production_yield,
            "unfulfilled_utility_penalty": unfulfilled_penalty,
            "demand_parameters": demand_parameters,
            "inv_capacity": inv_capacity,
            "reordering_route_capacity": route_capacity,
            "j_in": j_in,
            "j_out": j_out,
        }
    }
    return config


def generate_network_config(
    family: str,
    difficulty: str | DifficultySpec = "m",
    **kwargs: Any,
) -> Dict[str, Any]:
    """Dispatch to one of the three network-family generators."""

    normalized = family.lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "supplychain": "supply_chain",
        "supply": "supply_chain",
        "inventory": "supply_chain",
        "resource_task_network": "rtn",
        "state_task_network": "stn",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in NETWORK_FAMILIES:
        raise ValueError(f"unknown network family {family!r}; choose one of {NETWORK_FAMILIES}")
    generator = {
        "supply_chain": generate_supply_chain_config,
        "rtn": generate_rtn_config,
        "stn": generate_stn_config,
    }[normalized]
    return generator(difficulty, **kwargs)


def generate_network_configs(
    family: str,
    *,
    seed: int = 0,
    **kwargs: Any,
) -> Dict[str, Dict[str, Any]]:
    """Generate all seven difficulty configurations for one family."""

    return {
        name: generate_network_config(family, name, seed=seed + index, **kwargs)
        for index, name in enumerate(DIFFICULTIES)
    }


def write_network_configs(
    output_dir: str | Path,
    family: str,
    *,
    seed: int = 0,
    **kwargs: Any,
) -> Dict[str, Path]:
    """Write generated configurations and return their paths by difficulty."""

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    for name, config in generate_network_configs(family, seed=seed, **kwargs).items():
        path = destination / f"{family.lower().replace(' ', '_')}_{name}.json"
        path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        paths[name] = path
    return paths


# Friendly helpers used by benchmark scripts.  Passing a difficulty returns a
# single instance; omitting it returns the complete ladder.
def generate_supply_chain_configs(difficulty=None, **kwargs):
    if difficulty is None:
        return generate_network_configs("supply_chain", **kwargs)
    return generate_supply_chain_config(difficulty, **kwargs)


def generate_rtn_configs(difficulty=None, **kwargs):
    if difficulty is None:
        return generate_network_configs("rtn", **kwargs)
    return generate_rtn_config(difficulty, **kwargs)


def generate_stn_configs(difficulty=None, **kwargs):
    if difficulty is None:
        return generate_network_configs("stn", **kwargs)
    return generate_stn_config(difficulty, **kwargs)


generate_all_network_configs = generate_network_configs
generate_config = generate_network_config
write_generated_configs = write_network_configs
generate_initial_inventory = seeded_initial_inventory
generate_profile = seeded_profile
initial_inventory_profile = seeded_initial_inventory


__all__ = [
    "DIFFICULTIES",
    "NETWORK_FAMILIES",
    "DifficultySpec",
    "generate_initial_inventory",
    "generate_initial_inventory_profile",
    "generate_all_network_configs",
    "generate_config",
    "generate_network_config",
    "generate_network_configs",
    "generate_profile",
    "generate_rtn_config",
    "generate_rtn_configs",
    "generate_stn_config",
    "generate_stn_configs",
    "generate_supply_chain_config",
    "generate_supply_chain_configs",
    "initial_inventory_profile",
    "seeded_initial_inventory",
    "seeded_profile",
    "write_network_configs",
    "write_generated_configs",
]
