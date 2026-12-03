"""Seeded instance generators for the energy benchmark family.

The legacy environments intentionally keep their hand-authored default
configuration files.  This module supplies a separate, JSON-serialisable
factory for controlled benchmark ladders so that experiments can vary the
episode horizon and profile difficulty without mutating those defaults.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np

from .base import DIFFICULTIES, DifficultySpec, get_difficulty


ENERGY_FAMILIES = ("gtep", "grid_storage", "unit_commitment")
_FAMILY_ALIASES = {
    "gtep": "gtep",
    "generation": "gtep",
    "generation_transmission": "gtep",
    "grid": "grid_storage",
    "storage": "grid_storage",
    "grid_storage": "grid_storage",
    "gridstorage": "grid_storage",
    "uc": "unit_commitment",
    "unit_commitment": "unit_commitment",
    "unitcommitment": "unit_commitment",
}


def _canonical_family(family: str) -> str:
    try:
        return _FAMILY_ALIASES[str(family).strip().lower()]
    except KeyError as error:
        raise ValueError(
            f"unknown energy family {family!r}; choose one of {ENERGY_FAMILIES}"
        ) from error


def _spec(difficulty: Union[str, DifficultySpec]) -> DifficultySpec:
    return difficulty if isinstance(difficulty, DifficultySpec) else get_difficulty(difficulty)


def generate_load_profile(
    horizon: int,
    *,
    seed: Optional[int] = 0,
    series: int = 1,
    base: float = 100.0,
    amplitude: float = 0.15,
    trend: float = 0.0,
    noise_std: float = 0.0,
    minimum: float = 0.0,
) -> np.ndarray:
    """Return a reproducible positive load profile.

    The first axis is time.  A one-series request returns a one-dimensional
    array; multiple series return ``(horizon, series)``.  The local random
    generator means calling this helper does not alter NumPy's global random
    state or the random state of an environment.
    """

    horizon = int(horizon)
    series = int(series)
    if horizon <= 0 or series <= 0:
        raise ValueError("horizon and series must be positive")
    if base < 0 or amplitude < 0 or noise_std < 0:
        raise ValueError("base, amplitude, and noise_std must be non-negative")

    rng = np.random.default_rng(seed)
    time = np.arange(horizon, dtype=np.float64)[:, None]
    phase = rng.uniform(0.0, 2.0 * np.pi, size=series)[None, :]
    series_offset = (1.0 + 0.06 * np.arange(series, dtype=np.float64))[None, :]
    seasonal = 1.0 + amplitude * np.sin(2.0 * np.pi * time / max(horizon, 4) + phase)
    values = base * series_offset * seasonal + trend * time
    if noise_std:
        values = values + rng.normal(0.0, noise_std, size=values.shape)
    values = np.maximum(values, minimum)
    return values[:, 0] if series == 1 else values


def seeded_profile(
    horizon: int,
    *,
    seed: Optional[int] = 0,
    series: int = 1,
    base: float = 100.0,
    amplitude: float = 0.15,
    trend: float = 0.0,
    noise_std: float = 0.0,
    minimum: float = 0.0,
) -> np.ndarray:
    """Alias for :func:`generate_load_profile` used by benchmark scripts."""

    return generate_load_profile(
        horizon,
        seed=seed,
        series=series,
        base=base,
        amplitude=amplitude,
        trend=trend,
        noise_std=noise_std,
        minimum=minimum,
    )


def generate_initial_state(
    family: str,
    difficulty: Union[str, DifficultySpec] = "m",
    *,
    seed: Optional[int] = 0,
    num_regions: Optional[int] = None,
    num_buses: Optional[int] = None,
    num_generators: Optional[int] = None,
) -> Dict[str, Any]:
    """Create a seeded, valid-looking initial state for an energy family.

    The returned state is deliberately independent from a Gym environment;
    callers may use it to initialise a generated instance or to create a
    reproducible rollout fixture.  No tuple-key conversion is performed so
    GTEP's native state representation can be used directly.
    """

    family = _canonical_family(family)
    spec = _spec(difficulty)
    level = list(DIFFICULTIES).index(spec.name)
    rng = np.random.default_rng(seed)

    if family == "gtep":
        regions = int(num_regions or min(6, 1 + level // 2))
        generators = int(num_generators or (1 if level < 3 else 2))
        region_names = [f"r{i + 1}" for i in range(regions)]
        generator_names = [f"i{i + 1}" for i in range(generators)]
        return {
            "num_gen": {
                (generator, region): int(rng.integers(0, 2))
                for generator in generator_names
                for region in region_names
            },
            "num_tl": {},
            "t": 0,
        }

    if family == "grid_storage":
        buses = int(num_buses or min(5, 1 + level // 2))
        bus_names = list(range(1, buses + 1))
        return {
            "soc": {bus: float(rng.uniform(0.35, 0.65)) for bus in bus_names},
            "theta": {},
            "flow_ratio": {},
            "flow": {},
            "slack": {bus: 0.0 for bus in bus_names},
            "tau": 0.0,
            "t": 1,
        }

    generators = int(num_generators or min(6, max(1, 1 + level // 2)))
    on = np.zeros(generators, dtype=np.int8)
    on[0] = 1
    return {
        "u": on,
        "u_prev": on.copy(),
        "p": np.zeros(generators, dtype=np.float32),
        "p_prev": np.zeros(generators, dtype=np.float32),
        "t": 0,
    }


def _forecast_fields(
    spec: DifficultySpec,
    *,
    forecast_mode: str,
    forecast_noise_std: Optional[float],
    forecast_bias: Optional[float],
) -> Dict[str, Any]:
    if forecast_mode not in ("deterministic", "unbiased", "biased"):
        raise ValueError("forecast_mode must be deterministic, unbiased, or biased")
    default_noise = 0.05 * spec.profile_scale
    return {
        "forecast_mode": forecast_mode,
        # Stochastic forecasts reveal only the first lead even for xxs, whose
        # deterministic benchmark intentionally exposes all three periods.
        "forecast_known_steps": int(
            1 if forecast_mode in ("unbiased", "biased") else spec.exact_lookahead
        ),
        "forecast_noise_std": float(
            default_noise if forecast_noise_std is None else forecast_noise_std
        ),
        "forecast_bias": float(
            (0.10 * spec.profile_scale if forecast_bias is None else forecast_bias)
        ),
    }


def _gtep_config(
    spec: DifficultySpec,
    *,
    seed: Optional[int],
    forecast_mode: str,
    forecast_noise_std: Optional[float],
    forecast_bias: Optional[float],
) -> Dict[str, Any]:
    level = list(DIFFICULTIES).index(spec.name)
    num_regions = min(6, 1 + level // 2)
    num_generators = 1 if level < 3 else 2
    regions = [f"r{i + 1}" for i in range(num_regions)]
    generators = [f"i{i + 1}" for i in range(num_generators)]
    profile = generate_load_profile(
        spec.episode_horizon,
        seed=seed,
        series=num_regions,
        base=8.0 * spec.profile_scale,
        amplitude=0.20,
        trend=0.015 * spec.profile_scale,
        noise_std=0.05 * spec.profile_scale,
        minimum=1.0,
    )
    if profile.ndim == 1:
        profile = profile[:, None]
    demand = {
        region: {
            str(t + 1): float(profile[t, r])
            for t in range(spec.episode_horizon)
        }
        for r, region in enumerate(regions)
    }
    gencap = {generator: float(12.0 * spec.profile_scale * (1.0 + 0.15 * i))
              for i, generator in enumerate(generators)}
    max_demand = max(max(values.values()) for values in demand.values())
    maxgen = {
        generator: {
            region: int(max(2, np.ceil(max_demand / gencap[generator]) + 2))
            for region in regions
        }
        for generator in generators
    }
    transmission = {}
    for i, left in enumerate(regions):
        for right in regions[i + 1:]:
            transmission[f"{left}_{right}"] = float(max(5.0, max_demand))
    action_sample = {
        "addgen": {
            generator: {region: 0 for region in regions} for generator in generators
        },
        "powflow": {line: 0.0 for line in transmission},
    }
    installcost = {
        "generators": {generator: float(3.0 + 1.5 * i) for i, generator in enumerate(generators)},
        "transmission": {line: 0.5 for line in transmission},
    }
    cfg = {
        "action_sample": action_sample,
        "T": int(spec.episode_horizon),
        "window_len": int(max(1, spec.forecast_horizon)),
        "gencap": gencap,
        "maxgen": maxgen,
        "tlcap": transmission,
        "installcost": installcost,
        "demand": demand,
    }
    cfg.update(_forecast_fields(
        spec,
        forecast_mode=forecast_mode,
        forecast_noise_std=forecast_noise_std,
        forecast_bias=forecast_bias,
    ))
    return {"env_init_cfgs": cfg}


def _grid_config(
    spec: DifficultySpec,
    *,
    seed: Optional[int],
    forecast_mode: str,
    forecast_noise_std: Optional[float],
    forecast_bias: Optional[float],
) -> Dict[str, Any]:
    level = list(DIFFICULTIES).index(spec.name)
    num_buses = min(5, 1 + level // 2)
    buses = list(range(1, num_buses + 1))
    generators = list(buses)
    lines = [(buses[i], buses[(i + 1) % num_buses]) for i in range(num_buses)] if num_buses > 1 else []
    profile = generate_load_profile(
        spec.episode_horizon,
        seed=seed,
        series=num_buses,
        base=7.0 * spec.profile_scale,
        amplitude=0.20,
        trend=0.01 * spec.profile_scale,
        noise_std=0.03 * spec.profile_scale,
        minimum=1.0,
    )
    if profile.ndim == 1:
        profile = profile[:, None]
    demand = {
        str(bus): {str(t + 1): float(profile[t, b]) for t in range(spec.episode_horizon)}
        for b, bus in enumerate(buses)
    }
    line_keys = [str(line) for line in lines]
    gen_upper = {str(generator): float(18.0 * spec.profile_scale) for generator in generators}
    gen_lower = {str(generator): 0.0 for generator in generators}
    initial = {str(bus): float(0.45 + 0.04 * (bus - 1)) for bus in buses}
    cfg = {
        "time_periods": int(spec.episode_horizon),
        "Buses": buses,
        "Generators": generators,
        "TransmissionLines": [list(line) for line in lines],
        "DeEnergizedLines": [],
        "BusGeneratorLink": {str(generator): generator for generator in generators},
        "PowerDemandAtBus": demand,
        "LineSusceptance": {key: 10.0 for key in line_keys},
        "LinePowerFlowLimit": {key: 100.0 for key in line_keys},
        "LineUpperVoltageAngle": {key: 0.30 for key in line_keys},
        "LineLowerVoltageAngle": {key: -0.30 for key in line_keys},
        "GeneratorUpperLimit": gen_upper,
        "GeneratorLowerLimit": gen_lower,
        "BatteryUpLimit": {str(bus): 1.0 for bus in buses},
        "BatteryLowLimit": {str(bus): 0.0 for bus in buses},
        "BatteryInitialCharge": initial,
        "LowerBatteryChargeRate": {str(bus): 0.0 for bus in buses},
        "UpperBatteryChargeRate": {str(bus): 3.0 for bus in buses},
        "LowerBatteryDischargeRate": {str(bus): 0.0 for bus in buses},
        "UpperBatteryDischargeRate": {str(bus): 3.0 for bus in buses},
        "ChargeEfficiency": 1.0,
        "CarryOverRate": 1.0,
        "PolynomialDegree": 1,
        "GeneratorCost": {f"({generator},0)": 1.0 + 0.1 * i for i, generator in enumerate(generators)},
        "Kls": 20.0,
        "Kslack": 20.0,
        "ThetaMax": 0.30,
        "DemandForecastHorizon": int(max(1, spec.forecast_horizon)),
        "smax": 100.0,
        "dmax_global": float(max(max(row) for row in profile) * 1.5),
        "PhiBalance": 100.0,
        "PhiThetaAction": 1000.0,
        "PhiPower": 10.0,
        "PhiCharge": 1000.0,
        "PhiDischarge": 1000.0,
        "PhiSlack": 100.0,
        "PhiShed": 25.0,
        "PhiSOC": 1000.0,
        "PhiTheta": 1000.0,
        "PhiFlowRatio": 100.0,
    }
    cfg.update(_forecast_fields(
        spec,
        forecast_mode=forecast_mode,
        forecast_noise_std=forecast_noise_std,
        forecast_bias=forecast_bias,
    ))
    return {"env_init_cfgs": cfg}


def _unit_commitment_config(
    spec: DifficultySpec,
    *,
    seed: Optional[int],
    env_id: str,
    forecast_mode: str,
    forecast_noise_std: Optional[float],
    forecast_bias: Optional[float],
    production_price_profile: Any = None,
) -> Dict[str, Any]:
    level = list(DIFFICULTIES).index(spec.name)
    num_generators = min(6, max(1, 1 + level // 2))
    num_bus = 1 if env_id == "UC-v0" else min(4, max(2, 1 + level // 2))
    generator_ids = list(range(num_generators))
    gen_bus = {str(i): (0 if num_bus == 1 else i % num_bus) for i in generator_ids}
    bus_gen = {
        str(bus): [i for i in generator_ids if gen_bus[str(i)] == bus]
        for bus in range(num_bus)
    }
    profile = generate_load_profile(
        spec.episode_horizon,
        seed=seed,
        series=num_bus,
        base=18.0 * spec.profile_scale / max(1, num_bus),
        amplitude=0.20,
        trend=0.02 * spec.profile_scale,
        noise_std=0.04 * spec.profile_scale,
        minimum=1.0,
    )
    if profile.ndim == 1:
        profile = profile[:, None]
    p_max = np.array([35.0 * spec.profile_scale * (1.0 + 0.08 * i) for i in generator_ids])
    p_min = np.array([0.0 if i else 2.0 for i in generator_ids])
    ut = np.array([1 + (i % 3) for i in generator_ids], dtype=int)
    dt = np.array([1 + (i % 3) for i in generator_ids], dtype=int)
    zeros = np.zeros(num_generators)
    on = np.zeros(num_generators)
    on[0] = 1.0
    p0 = np.minimum(p_max, np.maximum(p_min, np.sum(profile[0]) * on))
    u0_seq = {
        str(i): ([1.0] * (int(max(ut[i], dt[i])) + 1) if on[i] else
                 [0.0] * (int(max(ut[i], dt[i])) + 1))
        for i in generator_ids
    }
    lines = []
    if num_bus > 1:
        lines = [(bus, (bus + 1) % num_bus) for bus in range(num_bus)]
    common = {
        "penalty_factor_UT": 1.0,
        "penalty_factor_DT": 1.0,
        "penalty_factor_RampUp": 0.1,
        "penalty_factor_RampDown": 0.1,
        "penalty_factor_fmin": 0.1,
        "penalty_factor_fmax": 0.1,
        "T": int(spec.episode_horizon),
        "num_gen": int(num_generators),
        "model_type": "deterministic" if forecast_mode == "deterministic" else forecast_mode,
        "forecast_length": int(max(1, spec.forecast_horizon)),
        "P_max": p_max.tolist(),
        "P_min": p_min.tolist(),
        "a": [0.0005 + 0.0001 * i for i in generator_ids],
        "b": [10.0 + 0.5 * i for i in generator_ids],
        "c": [10.0 + i for i in generator_ids],
        "UT": ut.tolist(),
        "DT": dt.tolist(),
        "RU": p_max.tolist(),
        "RD": p_max.tolist(),
        "SU": p_max.tolist(),
        "SD": p_max.tolist(),
        "hot_cost": [5.0 + i for i in generator_ids],
        "cold_cost": [10.0 + i for i in generator_ids],
        "cold_hrs": [2 for _ in generator_ids],
        "C_SD": [0.0 for _ in generator_ids],
        "C_LS": 100.0,
        "C_RP": 10.0,
        "R": 2.0,
        "scale_action": False,
        "no_change_before_0": True,
        "u0_seq": u0_seq,
        "u0_prev": on.tolist(),
        "u0": on.tolist(),
        "p0_prev": p0.tolist(),
        "p0": p0.tolist(),
    }
    common.update(_forecast_fields(
        spec,
        forecast_mode=forecast_mode,
        forecast_noise_std=forecast_noise_std,
        forecast_bias=forecast_bias,
    ))
    if production_price_profile is not None:
        price = np.asarray(production_price_profile, dtype=np.float64)
        if price.ndim == 0:
            price = np.full(spec.episode_horizon, float(price), dtype=np.float64)
        if price.shape != (spec.episode_horizon,):
            raise ValueError(
                "production_price_profile must be a scalar or have one multiplier per period"
            )
        if not np.all(np.isfinite(price)) or np.any(price < 0.0):
            raise ValueError("production_price_profile multipliers must be finite and non-negative")
        common["production_price_profile"] = price.tolist()
    section = {
        "num_bus": int(num_bus),
        "gen_bus": gen_bus,
        "bus_gen": bus_gen,
        "num_line": len(lines),
        "line_bus": {str(i): list(line) for i, line in enumerate(lines)},
        "B": [20.0 for _ in lines] or [20.0],
        "F_max": [100.0 for _ in lines] or [0.0],
        "F_min": [-100.0 for _ in lines] or [0.0],
        "Pi_max": ([0.0] + [0.2] * (num_bus - 1)),
        "Pi_min": ([0.0] + [-0.2] * (num_bus - 1)),
        "pi0": [0.0 for _ in range(num_bus)],
        "loc": np.mean(profile, axis=0).tolist(),
        "scale": np.maximum(np.std(profile, axis=0), 1.0).tolist(),
        "deterministic_demand": profile.tolist(),
    }
    return {"common": common, env_id: section}


def generate_gtep_config(
    difficulty: Union[str, DifficultySpec] = "m",
    *,
    seed: Optional[int] = 0,
    forecast_mode: str = "deterministic",
    forecast_noise_std: Optional[float] = None,
    forecast_bias: Optional[float] = None,
) -> Dict[str, Any]:
    """Generate a JSON-ready GTEP configuration for a difficulty level."""

    return _gtep_config(
        _spec(difficulty),
        seed=seed,
        forecast_mode=forecast_mode,
        forecast_noise_std=forecast_noise_std,
        forecast_bias=forecast_bias,
    )


def generate_grid_storage_config(
    difficulty: Union[str, DifficultySpec] = "m",
    *,
    seed: Optional[int] = 0,
    forecast_mode: str = "deterministic",
    forecast_noise_std: Optional[float] = None,
    forecast_bias: Optional[float] = None,
) -> Dict[str, Any]:
    """Generate a JSON-ready GridStorage configuration for a difficulty level."""

    return _grid_config(
        _spec(difficulty),
        seed=seed,
        forecast_mode=forecast_mode,
        forecast_noise_std=forecast_noise_std,
        forecast_bias=forecast_bias,
    )


def generate_unit_commitment_config(
    difficulty: Union[str, DifficultySpec] = "m",
    *,
    seed: Optional[int] = 0,
    env_id: str = "UC-v0",
    forecast_mode: str = "deterministic",
    forecast_noise_std: Optional[float] = None,
    forecast_bias: Optional[float] = None,
    production_price_profile: Any = None,
) -> Dict[str, Any]:
    """Generate a JSON-ready UnitCommitment configuration.

    An explicitly supplied ``production_price_profile`` is a per-period,
    dimensionless multiplier on the existing generation production-cost
    expression. Omitting it preserves the benchmark's original economics and
    does not add a price observation. If stochastic price forecasts are
    selected, ``forecast_noise_std`` and ``forecast_bias`` are expressed in
    these dimensionless multiplier units for that channel.
    """

    if env_id not in ("UC-v0", "UC-v1"):
        raise ValueError("env_id must be 'UC-v0' or 'UC-v1'")
    return _unit_commitment_config(
        _spec(difficulty),
        seed=seed,
        env_id=env_id,
        forecast_mode=forecast_mode,
        forecast_noise_std=forecast_noise_std,
        forecast_bias=forecast_bias,
        production_price_profile=production_price_profile,
    )


def generate_energy_config(
    family: str,
    difficulty: Union[str, DifficultySpec] = "m",
    **kwargs: Any,
) -> Dict[str, Any]:
    """Dispatch to one of the three energy-family configuration factories."""

    factory = {
        "gtep": generate_gtep_config,
        "grid_storage": generate_grid_storage_config,
        "unit_commitment": generate_unit_commitment_config,
    }[_canonical_family(family)]
    return factory(difficulty, **kwargs)


def make_energy_config(family: str, difficulty: Union[str, DifficultySpec] = "m", **kwargs: Any) -> Dict[str, Any]:
    """Readable alias for :func:`generate_energy_config`."""

    return generate_energy_config(family, difficulty, **kwargs)


def generate_profile(horizon: int, **kwargs: Any) -> np.ndarray:
    """Short alias for :func:`generate_load_profile`."""

    return generate_load_profile(horizon, **kwargs)


def generate_energy_configs(
    family: str,
    *,
    seed: Optional[int] = 0,
    **kwargs: Any,
) -> Dict[str, Dict[str, Any]]:
    """Generate one config for every named difficulty level."""

    return {
        name: generate_energy_config(family, name, seed=seed, **kwargs)
        for name in DIFFICULTIES
    }


def generate_config(family: str, difficulty: Union[str, DifficultySpec] = "m", **kwargs: Any) -> Dict[str, Any]:
    """Generic alias for :func:`generate_energy_config`."""

    return generate_energy_config(family, difficulty, **kwargs)


def generate_gtep_initial_state(
    difficulty: Union[str, DifficultySpec] = "m", *, seed: Optional[int] = 0
) -> Dict[str, Any]:
    return generate_initial_state("gtep", difficulty, seed=seed)


def generate_grid_storage_initial_state(
    difficulty: Union[str, DifficultySpec] = "m", *, seed: Optional[int] = 0
) -> Dict[str, Any]:
    return generate_initial_state("grid_storage", difficulty, seed=seed)


def generate_unit_commitment_initial_state(
    difficulty: Union[str, DifficultySpec] = "m", *, seed: Optional[int] = 0
) -> Dict[str, Any]:
    return generate_initial_state("unit_commitment", difficulty, seed=seed)


def write_energy_config(
    path: Union[str, Path],
    family: str,
    difficulty: Union[str, DifficultySpec] = "m",
    **kwargs: Any,
) -> Path:
    """Generate and write one energy configuration, returning its path."""

    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(generate_energy_config(family, difficulty, **kwargs), indent=2),
        encoding="utf-8",
    )
    return target


def write_gtep_config(path: Union[str, Path], difficulty: Union[str, DifficultySpec] = "m", **kwargs: Any) -> Path:
    return write_energy_config(path, "gtep", difficulty, **kwargs)


def write_grid_storage_config(path: Union[str, Path], difficulty: Union[str, DifficultySpec] = "m", **kwargs: Any) -> Path:
    return write_energy_config(path, "grid_storage", difficulty, **kwargs)


def write_unit_commitment_config(path: Union[str, Path], difficulty: Union[str, DifficultySpec] = "m", **kwargs: Any) -> Path:
    return write_energy_config(path, "unit_commitment", difficulty, **kwargs)


__all__ = [
    "DIFFICULTIES",
    "ENERGY_FAMILIES",
    "DifficultySpec",
    "generate_energy_config",
    "generate_energy_configs",
    "generate_config",
    "generate_gtep_config",
    "generate_gtep_initial_state",
    "generate_grid_storage_config",
    "generate_grid_storage_initial_state",
    "generate_initial_state",
    "generate_load_profile",
    "generate_profile",
    "generate_unit_commitment_config",
    "generate_unit_commitment_initial_state",
    "make_energy_config",
    "seeded_profile",
    "write_energy_config",
    "write_gtep_config",
    "write_grid_storage_config",
    "write_unit_commitment_config",
]
