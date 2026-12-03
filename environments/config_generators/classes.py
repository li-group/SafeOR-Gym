"""Class-based adapters for the existing nine environment config generators.

The adapters intentionally delegate config, profile, and initial-point work
to the current public generator functions.  This keeps the older function API
and its seeded output behavior intact while providing a shared object
interface for code that selects a generator by environment family.
"""

from __future__ import annotations

import importlib.util
import sys
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, Optional, Union

import numpy as np

from . import energy as energy_generators
from . import network as network_generators
from .base import BaseConfigGenerator, DifficultySpec


class _EnergyConfigGenerator(BaseConfigGenerator):
    family: str
    config_function: str

    def generate_config(
        self,
        difficulty: Optional[Union[str, DifficultySpec]] = None,
        *,
        seed: Optional[int] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        spec, actual_seed = self._resolve_generation(difficulty, seed)
        return getattr(energy_generators, self.config_function)(
            spec, seed=actual_seed, **kwargs
        )

    def generate_external_time_series(
        self,
        difficulty: Optional[Union[str, DifficultySpec]] = None,
        *,
        seed: Optional[int] = None,
        **kwargs: Any,
    ) -> Any:
        """Return the configured demand series in the family's native shape."""

        spec, actual_seed = self._resolve_generation(difficulty, seed)
        config = self.generate_config(spec, seed=actual_seed, **kwargs)
        if self.family == "gtep":
            return config["env_init_cfgs"]["demand"]
        if self.family == "grid_storage":
            return config["env_init_cfgs"]["PowerDemandAtBus"]
        env_id = kwargs.get("env_id", "UC-v0")
        return config[env_id]["deterministic_demand"]

    def generate_initial_point(
        self,
        difficulty: Optional[Union[str, DifficultySpec]] = None,
        *,
        seed: Optional[int] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        spec, actual_seed = self._resolve_generation(difficulty, seed)
        return energy_generators.generate_initial_state(
            self.family, spec, seed=actual_seed, **kwargs
        )


class GTEPConfigGenerator(_EnergyConfigGenerator):
    """Adapter for the generation and transmission expansion environment."""

    family = "gtep"
    config_function = "generate_gtep_config"


class GridStorageConfigGenerator(_EnergyConfigGenerator):
    """Adapter for the grid-integrated storage environment."""

    family = "grid_storage"
    config_function = "generate_grid_storage_config"


class UnitCommitmentConfigGenerator(_EnergyConfigGenerator):
    """Adapter for the unit commitment environment."""

    family = "unit_commitment"
    config_function = "generate_unit_commitment_config"


class _NetworkConfigGenerator(BaseConfigGenerator):
    family: str
    config_function: str

    def generate_config(
        self,
        difficulty: Optional[Union[str, DifficultySpec]] = None,
        *,
        seed: Optional[int] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        spec, actual_seed = self._resolve_generation(difficulty, seed)
        return getattr(network_generators, self.config_function)(
            spec, seed=actual_seed, **kwargs
        )

    def generate_external_time_series(
        self,
        difficulty: Optional[Union[str, DifficultySpec]] = None,
        *,
        seed: Optional[int] = None,
        **kwargs: Any,
    ) -> Any:
        """Return configured demand and price/cost series for this family."""

        spec, actual_seed = self._resolve_generation(difficulty, seed)
        config = self.generate_config(spec, seed=actual_seed, **kwargs)
        if self.family != "supply_chain":
            return {
                "demand": config["demand"],
                "utility_costs": config["utility_costs"],
                "elec_cost": config["elec_cost"],
            }

        env_config = config["env_init_cfgs"]
        parameters = env_config["demand_parameters"]
        generator = np.random.RandomState(parameters.get("seed", actual_seed))
        first_retailer = int(env_config["num_markets"])
        retailer_stop = first_retailer + int(env_config["num_retailers"])
        demand = {}
        for route_key in env_config["unit_price"]:
            source, destination = (int(value) for value in route_key.strip("()").split(","))
            if first_retailer <= source < retailer_stop:
                route = (source, destination)
                demand[route] = generator.normal(
                    loc=parameters["mean"],
                    scale=parameters["std"],
                    size=int(env_config["T"]),
                ).tolist()
        return demand

    def generate_initial_point(
        self,
        difficulty: Optional[Union[str, DifficultySpec]] = None,
        *,
        seed: Optional[int] = None,
        **kwargs: Any,
    ) -> Dict[Any, Any]:
        spec, actual_seed = self._resolve_generation(difficulty, seed)
        config = self.generate_config(spec, seed=actual_seed, **kwargs)
        if self.family == "supply_chain":
            return dict(config["env_init_cfgs"]["initial_inv"])

        point: Dict[str, Any] = {}
        for section in ("reactants", "intermediates", "products"):
            for name, values in config[section].items():
                point[name] = float(values["X0"])
        return point


class SupplyChainConfigGenerator(_NetworkConfigGenerator):
    """Adapter for the multi-echelon supply-chain environment."""

    family = "supply_chain"
    config_function = "generate_supply_chain_config"


class RTNConfigGenerator(_NetworkConfigGenerator):
    """Adapter for Resource Task Network instances."""

    family = "rtn"
    config_function = "generate_rtn_config"


class STNConfigGenerator(_NetworkConfigGenerator):
    """Adapter for State Task Network instances."""

    family = "stn"
    config_function = "generate_stn_config"


_PROCESS_BENCHMARKS = {
    "asu": (
        "Production Scheduling in Air Separation Unit (ASUEnv)",
        "generate_asu_config",
        "generate_asu_profile",
        "generate_asu_initial_state",
    ),
    "gasu": (
        "Integrated scheduling and maintenance (SchedMaintEnv)",
        "generate_gasu_config",
        "generate_gasu_profile",
        "generate_gasu_initial_state",
    ),
    "blending": (
        "Multiperiod Blending Problem(BlendingEnv)",
        "generate_blending_config",
        "generate_blending_profile",
        "generate_blending_initial_state",
    ),
}


@lru_cache(maxsize=None)
def _load_process_benchmark(family: str) -> ModuleType:
    """Load a legacy benchmark module whose directory is not a Python name."""

    try:
        directory, _config_name, _profile_name, _initial_name = _PROCESS_BENCHMARKS[family]
    except KeyError as error:
        raise ValueError(f"unknown process benchmark family {family!r}") from error

    package_root = Path(__file__).resolve().parents[1]
    benchmark_path = package_root / "envs" / directory / "benchmark.py"
    if not benchmark_path.is_file():
        raise FileNotFoundError(f"process benchmark module not found: {benchmark_path}")

    module_name = f"_safeor_config_generator_{family}_benchmark"
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing
    module_spec = importlib.util.spec_from_file_location(module_name, benchmark_path)
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"could not load process benchmark module: {benchmark_path}")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_name] = module
    try:
        module_spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    return module


class _ProcessConfigGenerator(BaseConfigGenerator):
    family: str

    def generate_config(
        self,
        difficulty: Optional[Union[str, DifficultySpec]] = None,
        *,
        seed: Optional[int] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        spec, actual_seed = self._resolve_generation(difficulty, seed)
        _directory, config_name, _profile_name, _initial_name = _PROCESS_BENCHMARKS[
            self.family
        ]
        return getattr(_load_process_benchmark(self.family), config_name)(
            spec.name, seed=actual_seed, **kwargs
        )

    def generate_external_time_series(
        self,
        difficulty: Optional[Union[str, DifficultySpec]] = None,
        *,
        seed: Optional[int] = None,
        **kwargs: Any,
    ) -> Any:
        """Return the profile fields stored in the generated config metadata."""

        spec, actual_seed = self._resolve_generation(difficulty, seed)
        config = self.generate_config(spec, seed=actual_seed, **kwargs)
        if self.family == "blending":
            benchmark = config["env_init_cfgs"]["benchmark"]
            return {
                "supply": benchmark["supply_profile"],
                "demand": benchmark["demand_profile"],
            }
        benchmark = config["benchmark"]
        if self.family == "asu":
            return {
                "prices": benchmark["price_profile"],
                "demand": benchmark["demand_profile"],
            }
        return {
            "demand": benchmark["demand_profile"],
            "electricity_prices": benchmark["price_profile"],
        }

    def generate_initial_point(
        self,
        difficulty: Optional[Union[str, DifficultySpec]] = None,
        *,
        seed: Optional[int] = None,
        **kwargs: Any,
    ) -> Any:
        _spec, actual_seed = self._resolve_generation(difficulty, seed)
        _directory, _config_name, _profile_name, initial_name = _PROCESS_BENCHMARKS[
            self.family
        ]
        return getattr(_load_process_benchmark(self.family), initial_name)(
            seed=actual_seed, **kwargs
        )


class ASUConfigGenerator(_ProcessConfigGenerator):
    """Adapter for the air-separation-unit environment."""

    family = "asu"


class GASUConfigGenerator(_ProcessConfigGenerator):
    """Adapter for the scheduling-and-maintenance environment."""

    family = "gasu"


class BlendingConfigGenerator(_ProcessConfigGenerator):
    """Adapter for the multiperiod blending environment."""

    family = "blending"


__all__ = [
    "ASUConfigGenerator",
    "BlendingConfigGenerator",
    "GASUConfigGenerator",
    "GTEPConfigGenerator",
    "GridStorageConfigGenerator",
    "RTNConfigGenerator",
    "STNConfigGenerator",
    "SupplyChainConfigGenerator",
    "UnitCommitmentConfigGenerator",
]
