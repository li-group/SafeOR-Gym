"""Generated GASU instances, greedy diagnostics, and optimization adapter."""

from __future__ import annotations

import json
from importlib import import_module
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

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
    return {
        "mode": mode,
        "known_steps": int(known_steps),
        "bias": float(0.10 * scale if bias is None and mode == "biased" else (bias or 0.0)),
        "noise_std": float(0.05 * scale if noise_std is None and mode != "deterministic" else (noise_std or 0.0)),
        "clip_min": clip_min,
    }


def generate_gasu_initial_state(seed: int = 0, *, compressor_count: int = 3) -> list[dict[str, Any]]:
    """Generate reproducible compressor health states."""

    rng = episode_rng(seed, "physics:initial_compressors")
    states = []
    for index in range(compressor_count):
        tslm = int(rng.integers(0, 3)) if index else 1
        states.append({"TLCM": 0, "TSLM": tslm, "CDM": int(tslm >= 1)})
    return states


def generate_gasu_profile(difficulty: str = "m", seed: int = 0) -> Dict[str, list[float]]:
    """Generate seeded demand and electricity price profiles."""

    spec = get_difficulty(difficulty)
    demand_rng = episode_rng(seed, "truth:demand")
    price_rng = episode_rng(seed, "truth:price")
    length = spec.episode_horizon + max(spec.forecast_horizon, 1) + 1
    t = np.arange(length, dtype=float)
    scale = float(spec.profile_scale)
    demand = np.maximum(
        0.1,
        1.2 * scale
        + 0.25 * scale * np.sin(2.0 * np.pi * (t + 1.0) / max(length, 2))
        + demand_rng.normal(0.0, 0.06 * scale, length),
    )
    prices = np.maximum(
        0.05,
        1.0 + 0.15 * np.cos(2.0 * np.pi * t / max(length, 2))
        + price_rng.normal(0.0, 0.02 * scale, length),
    )
    return {"demand": demand.tolist(), "electricity_prices": prices.tolist()}


def generate_gasu_config(
    difficulty: str = "m",
    seed: int = 0,
    *,
    forecast_mode: str = "deterministic",
    bias: Optional[float] = None,
    noise_std: Optional[float] = None,
    clip_min: Optional[float] = 0.0,
) -> Dict[str, Any]:
    """Create a JSON-compatible GASU configuration for a ladder level."""

    spec = get_difficulty(difficulty)
    profile = generate_gasu_profile(difficulty, seed)
    initial_states = generate_gasu_initial_state(seed)
    scale = float(spec.profile_scale)
    compressor_specs = []
    capacities = (1.0, 1.5, 2.0)
    energies = (1.0, 1.5, 2.0)
    for index, (capacity, energy, state) in enumerate(zip(capacities, energies, initial_states), start=1):
        compressor_specs.append(
            {
                "comp_id": f"C{index}",
                "capacity": float(capacity * scale),
                "specific_energy": float(energy * 750.0),
                "mttf": int(max(spec.episode_horizon + 2, 8)),
                "mttr": 2,
                "mntr": 1 if index == 1 else 2,
                **state,
            }
        )
    benchmark = {
        "family": "GASU",
        "difficulty": spec.name,
        "seed": int(seed),
        "episode_horizon": int(spec.episode_horizon),
        "forecast_horizon": int(max(spec.forecast_horizon, 1)),
        "known_steps": int(spec.exact_lookahead),
        "exact_lookahead": int(spec.exact_lookahead),
        "uncertain_lookahead": int(spec.uncertain_lookahead),
        "forecast": _forecast_settings(
            forecast_mode,
            scale=scale,
            known_steps=spec.exact_lookahead,
            bias=bias,
            noise_std=noise_std,
            clip_min=clip_min,
        ),
        "forecast_mode": forecast_mode,
        "demand_profile": profile["demand"],
        "price_profile": profile["electricity_prices"],
        "initial_state": {"compressors": initial_states},
    }
    return {
        "demand": profile["demand"],
        "electricity_prices": profile["electricity_prices"],
        "compressors": compressor_specs,
        "benchmark": benchmark,
        "T": int(spec.episode_horizon),
        "state_horizon": int(max(spec.forecast_horizon, 1)),
    }


def write_gasu_config(config: Mapping[str, Any], path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return destination.resolve()


make_config = generate_gasu_config
generate_config = generate_gasu_config
initial_state_generator = generate_gasu_initial_state
profile_generator = generate_gasu_profile

_POLICY_EXPORTS = {
    "_gasu_candidates": ("algorithms.greedy_agents.gasu_agent", "_gasu_candidates"),
    "_make_gasu_optimizer": ("algorithms.optimization_agents.gasu_agent", "_make_gasu_optimizer"),
    "GASUOptimizationAgent": ("algorithms.optimization_agents.gasu_agent", "GASURollingOptimizationAgent"),
    "GASURollingOptimizationAgent": ("algorithms.optimization_agents.gasu_agent", "GASURollingOptimizationAgent"),
    "greedy_gasu_action": ("algorithms.greedy_agents.gasu_agent", "greedy_gasu_action"),
    "make_gasu_greedy_agent": ("algorithms.greedy_agents.gasu_agent", "make_gasu_greedy_agent"),
    "make_greedy_agent": ("algorithms.greedy_agents.gasu_agent", "make_gasu_greedy_agent"),
    "make_gasu_optimization_agent": ("algorithms.optimization_agents.gasu_agent", "make_gasu_optimization_agent"),
    "make_optimization_agent": ("algorithms.optimization_agents.gasu_agent", "make_gasu_optimization_agent"),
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
    "GASUOptimizationAgent",
    "GASURollingOptimizationAgent",
    "generate_gasu_config",
    "generate_gasu_initial_state",
    "generate_gasu_profile",
    "write_gasu_config",
    "make_gasu_greedy_agent",
    "greedy_gasu_action",
    "make_gasu_optimization_agent",
    "make_config",
    "generate_config",
    "initial_state_generator",
    "profile_generator",
    "make_greedy_agent",
    "make_optimization_agent",
    "ForecastConfig",
    "ForecastModel",
]
