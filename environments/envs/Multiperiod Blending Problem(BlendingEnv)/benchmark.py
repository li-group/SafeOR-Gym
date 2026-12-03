"""Generated blending instances and solver-free/optimization baselines."""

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


def generate_blending_initial_state(seed: int = 0) -> Dict[str, Dict[str, float]]:
    """Return a reproducible, empty initial material state."""

    # Keeping inventories empty makes material balance checks independent of a
    # solver and leaves all stochasticity in the generated availability profile.
    return {"sources": {"s1": 0.0}, "blenders": {"j1": 0.0}, "demands": {"p1": 0.0}}


def generate_blending_profile(difficulty: str = "m", seed: int = 0) -> Dict[str, list[float]]:
    """Generate seeded supply and demand availability profiles."""

    spec = get_difficulty(difficulty)
    supply_rng = episode_rng(seed, "truth:supply")
    demand_rng = episode_rng(seed, "truth:demand")
    length = spec.episode_horizon + max(spec.forecast_horizon, 1) + 1
    t = np.arange(length, dtype=float)
    scale = float(spec.profile_scale)
    supply = np.maximum(
        0.1,
        1.5 * scale + 0.2 * scale * np.sin(2.0 * np.pi * t / max(length, 2))
        + supply_rng.normal(0.0, 0.04 * scale, length),
    )
    demand = np.maximum(
        0.0,
        1.2 * scale + 0.15 * scale * np.cos(2.0 * np.pi * (t + 1) / max(length, 2))
        + demand_rng.normal(0.0, 0.04 * scale, length),
    )
    return {"supply": supply.tolist(), "demand": demand.tolist()}


def generate_blending_config(
    difficulty: str = "m",
    seed: int = 0,
    *,
    forecast_mode: str = "deterministic",
    bias: Optional[float] = None,
    noise_std: Optional[float] = None,
    clip_min: Optional[float] = 0.0,
) -> Dict[str, Any]:
    """Create a compact, JSON-compatible blending configuration."""

    spec = get_difficulty(difficulty)
    profile = generate_blending_profile(difficulty, seed)
    scale = float(spec.profile_scale)
    length = len(profile["supply"])
    tau = {"s1": {str(index): float(profile["supply"][index]) for index in range(length)}}
    delta = {"p1": {str(index): float(profile["demand"][index]) for index in range(length)}}
    initial = generate_blending_initial_state(seed)
    env_init_cfgs = {
        "illegal_act_handling": "prop",
        "T": int(spec.episode_horizon),
        "MAXFLOW": float(max(2.0, 2.5 * scale)),
        "window_len": int(max(spec.forecast_horizon, 1)),
        "tau0": tau,
        "delta0": delta,
        "sigma": {"s1": {"q1": 0.5}},
        "sigma_lb": {"p1": {"q1": 0.0}},
        "sigma_ub": {"p1": {"q1": 1.0}},
        "s_inv_lb": {"s1": 0.0},
        "s_inv_ub": {"s1": float(max(3.0, 3.0 * scale))},
        "d_inv_lb": {"p1": 0.0},
        "d_inv_ub": {"p1": float(max(3.0, 3.0 * scale))},
        "b_inv_lb": {"j1": 0.0},
        "b_inv_ub": {"j1": float(max(3.0, 3.0 * scale))},
        "betaT_d": {"p1": 4.0},
        "betaT_s": {"s1": 1.0},
        "action_sample": {
            "source_blend": {"s1": {"j1": 1}},
            "blend_blend": {},
            "blend_demand": {"j1": {"p1": 1}},
            "tau": {"s1": 1},
            "delta": {"p1": 1},
        },
        "connections": {
            "source_blend": {"s1": ["j1"]},
            "blend_blend": {"j1": []},
            "blend_demand": {"j1": ["p1"]},
        },
        "benchmark": {
            "family": "Blending",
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
            "supply_profile": profile["supply"],
            "demand_profile": profile["demand"],
            "initial_state": initial,
        },
    }
    return {"env_init_cfgs": env_init_cfgs}


def write_blending_config(config: Mapping[str, Any], path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return destination.resolve()


make_config = generate_blending_config
generate_config = generate_blending_config
initial_state_generator = generate_blending_initial_state
profile_generator = generate_blending_profile

_POLICY_EXPORTS = {
    "_raw_action": ("algorithms.greedy_agents.blending_agent", "_raw_action"),
    "_blending_candidates": ("algorithms.greedy_agents.blending_agent", "_blending_candidates"),
    "_extract_blending_action": ("algorithms.optimization_agents.blending_agent", "_extract_blending_action"),
    "BlendingOptimizationAgent": ("algorithms.optimization_agents.blending_agent", "BlendingRollingOptimizationAgent"),
    "BlendingRollingOptimizationAgent": ("algorithms.optimization_agents.blending_agent", "BlendingRollingOptimizationAgent"),
    "greedy_blending_action": ("algorithms.greedy_agents.blending_agent", "greedy_blending_action"),
    "make_blending_greedy_agent": ("algorithms.greedy_agents.blending_agent", "make_blending_greedy_agent"),
    "make_greedy_agent": ("algorithms.greedy_agents.blending_agent", "make_blending_greedy_agent"),
    "make_blending_optimization_agent": ("algorithms.optimization_agents.blending_agent", "make_blending_optimization_agent"),
    "make_optimization_agent": ("algorithms.optimization_agents.blending_agent", "make_blending_optimization_agent"),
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
    "BlendingOptimizationAgent",
    "BlendingRollingOptimizationAgent",
    "generate_blending_config",
    "generate_blending_initial_state",
    "generate_blending_profile",
    "write_blending_config",
    "make_blending_greedy_agent",
    "greedy_blending_action",
    "make_blending_optimization_agent",
    "make_config",
    "generate_config",
    "initial_state_generator",
    "profile_generator",
    "make_greedy_agent",
    "make_optimization_agent",
    "ForecastConfig",
    "ForecastModel",
]
