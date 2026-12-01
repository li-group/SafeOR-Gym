"""Generated ASU benchmark instances and policy adapters.

The public ASU configuration predates the benchmark ladder and intentionally
remains untouched by the generated instances in this module.  Generated
instances use one decision per period, which makes the information pattern
easy to audit: the first forecast value is the realized next-period value and
only the farther horizon is perturbed.
"""

from __future__ import annotations

import json
from importlib import import_module
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

import numpy as np

from environments.config_generators import get_difficulty
from environments.exogenous import episode_rng
from environments.forecasting import ForecastConfig, ForecastModel


def _forecast_settings(
    mode: str,
    *,
    scale: float,
    known_steps: int,
    bias: Optional[float],
    noise_std: Optional[float],
    clip_min: Optional[float],
) -> Dict[str, Any]:
    """Return JSON-compatible forecast settings for a generated instance."""

    return {
        "mode": mode,
        "known_steps": int(known_steps),
        "bias": float(0.10 * scale if bias is None and mode == "biased" else (bias or 0.0)),
        "noise_std": float(0.05 * scale if noise_std is None and mode != "deterministic" else (noise_std or 0.0)),
        # Nonnegative projection is deliberate for prices/demand.  It is kept
        # in the generated config so experiments can report the projection.
        "clip_min": clip_min,
    }


def generate_asu_initial_state(seed: int = 0, *, products: Iterable[str] = ("LIN", "LOX", "LAR")) -> Dict[str, Dict[str, float]]:
    """Generate a reproducible initial liquid inventory state."""

    rng = episode_rng(seed, "truth:initial_inventory")
    inventory = {product: float(rng.uniform(0.0, 0.5)) for product in products}
    return {"IV": inventory}


def generate_asu_profile(
    difficulty: str = "m",
    seed: int = 0,
    *,
    products: Iterable[str] = ("LIN", "LOX", "LAR"),
) -> Dict[str, Any]:
    """Generate a seeded price/demand profile for one ASU instance.

    The returned arrays include enough tail values for the final rolling
    forecast.  Values are stored as ordinary Python lists so the result can be
    serialized directly to JSON.
    """

    spec = get_difficulty(difficulty)
    price_rng = episode_rng(seed, "truth:price")
    demand_rng = episode_rng(seed, "truth:demand")
    product_names = list(products)
    length = spec.episode_horizon + max(spec.forecast_horizon, 1) + 1
    t = np.arange(length, dtype=float)
    scale = float(spec.profile_scale)
    base_price = 1.0 + 0.10 * np.sin(2.0 * np.pi * t / max(length, 2))
    prices = np.maximum(0.05, base_price + price_rng.normal(0.0, 0.015 * scale, length))

    total_demand = np.maximum(
        0.05,
        0.65 * scale
        + 0.15 * scale * np.sin(2.0 * np.pi * (t + 1.0) / max(length, 2))
        + demand_rng.normal(0.0, 0.04 * scale, length),
    )
    shares = demand_rng.dirichlet(np.ones(len(product_names)))
    demand = {product: (total_demand * share).tolist() for product, share in zip(product_names, shares)}
    return {"prices": prices.tolist(), "demand": demand}


def generate_asu_config(
    difficulty: str = "m",
    seed: int = 0,
    *,
    forecast_mode: str = "deterministic",
    bias: Optional[float] = None,
    noise_std: Optional[float] = None,
    clip_min: Optional[float] = 0.0,
) -> Dict[str, Any]:
    """Create a JSON-compatible ASU configuration for a ladder level."""

    spec = get_difficulty(difficulty)
    profile = generate_asu_profile(difficulty, seed)
    initial = generate_asu_initial_state(seed)
    products = ["LIN", "LOX", "LAR"]
    scale = float(spec.profile_scale)
    capacity = 1.5 * scale
    points = [
        (0.0, 0.0, 0.0),
        (capacity, 0.0, 0.0),
        (0.0, capacity, 0.0),
        (0.0, 0.0, capacity),
    ]
    profile_length = len(profile["prices"])
    demand = {
        str(period + 1): {product: float(profile["demand"][product][period]) for product in products}
        for period in range(profile_length)
    }
    price = {
        str(period + 1): {str(hour): float(profile["prices"][period]) for hour in range(1, 25)}
        for period in range(profile_length)
    }
    benchmark = {
        "family": "ASU",
        "difficulty": spec.name,
        "seed": int(seed),
        "episode_horizon": int(spec.episode_horizon),
        "forecast_horizon": int(max(spec.forecast_horizon, 1)),
        "known_steps": int(spec.exact_lookahead),
        "exact_lookahead": int(spec.exact_lookahead),
        "uncertain_lookahead": int(spec.uncertain_lookahead),
        "period_hours": 1,
        "forecast": _forecast_settings(
            forecast_mode,
            scale=scale,
            known_steps=spec.exact_lookahead,
            bias=bias,
            noise_std=noise_std,
            clip_min=clip_min,
        ),
        "forecast_mode": forecast_mode,
        "price_profile": profile["prices"],
        "demand_profile": profile["demand"],
        "initial_state": initial,
    }
    z_history = {}
    for mode_pair in ("OFF_Liquid_SU", "Liquid_SU_Liquid_Prod", "Liquid_Prod_OFF"):
        z_history.update({f"{mode_pair}_{period}": 0 for period in (-4, -3, -2, -1)})
    return {
        "price": price,
        "demand": demand,
        "products": products,
        "IV_u": {product: float(4.0 * scale) for product in products},
        "IV_i": initial["IV"],
        "fixed_cost": [0.2],
        "dynamic_cost": [0.8],
        "liq_prod_data": {
            product: {str(index): float(point[col]) for index, point in enumerate(points)}
            for col, product in enumerate(products)
        },
        # The fields below keep the generated file consumable by the existing
        # full-space model, while ``benchmark`` carries the period view used by
        # the environment.
        "delta": {"OFF": 0.0, "Liquid_SU": 0.0, "Liquid_Prod": 0.0},
        "gamma": {f"{mode}_{product}": (0.8 if mode == "Liquid_Prod" else 0.0) for mode in ("OFF", "Liquid_SU", "Liquid_Prod") for product in products},
        "y_i": {"OFF": 1, "Liquid_SU": 0, "Liquid_Prod": 0},
        "IV_l": {product: 0.0 for product in products},
        "IV_f": {product: 0.0 for product in products},
        "theta_minon": [0, 1, 2, 3, 4],
        "theta_minoff": [0, 1, 2, 3, 4],
        "theta_startup": [0, 1],
        "total_hours": [int(max(spec.episode_horizon, 1))],
        "interval_hours": [1],
        "z_history": z_history,
        "benchmark": benchmark,
    }


def write_asu_config(config: Mapping[str, Any], path: str | Path) -> Path:
    """Write a generated ASU config and return its resolved path."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return destination.resolve()


# Friendly aliases used by benchmark scripts.
make_config = generate_asu_config
generate_config = generate_asu_config
initial_state_generator = generate_asu_initial_state
profile_generator = generate_asu_profile

_POLICY_EXPORTS = {
    "_asu_candidates": ("algorithms.greedy_agents.asu_agent", "_asu_candidates"),
    "_make_asu_optimizer": ("algorithms.optimization_agents.asu_agent", "_make_asu_optimizer"),
    "ASUOptimizationAgent": ("algorithms.optimization_agents.asu_agent", "ASURollingOptimizationAgent"),
    "ASURollingOptimizationAgent": ("algorithms.optimization_agents.asu_agent", "ASURollingOptimizationAgent"),
    "greedy_asu_action": ("algorithms.greedy_agents.asu_agent", "greedy_asu_action"),
    "make_asu_greedy_agent": ("algorithms.greedy_agents.asu_agent", "make_asu_greedy_agent"),
    "make_greedy_agent": ("algorithms.greedy_agents.asu_agent", "make_asu_greedy_agent"),
    "make_asu_optimization_agent": ("algorithms.optimization_agents.asu_agent", "make_asu_optimization_agent"),
    "make_optimization_agent": ("algorithms.optimization_agents.asu_agent", "make_asu_optimization_agent"),
}


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute_name = _POLICY_EXPORTS[name]
    except KeyError as error:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from error
    value = getattr(import_module(module_name), attribute_name)
    globals()[name] = value
    return value


__all__ = [
    "ASUOptimizationAgent",
    "ASURollingOptimizationAgent",
    "generate_asu_config",
    "generate_asu_initial_state",
    "generate_asu_profile",
    "write_asu_config",
    "make_asu_greedy_agent",
    "greedy_asu_action",
    "make_asu_optimization_agent",
    "make_config",
    "generate_config",
    "initial_state_generator",
    "profile_generator",
    "make_greedy_agent",
    "make_optimization_agent",
    "ForecastConfig",
    "ForecastModel",
]
