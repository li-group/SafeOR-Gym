"""Contracts for the class-based adapters over all nine config families."""

from __future__ import annotations

import importlib.util
import inspect
import sys
from pathlib import Path

import numpy as np
import pytest

from environments.config_generators import (
    ASUConfigGenerator,
    BaseConfigGenerator,
    BlendingConfigGenerator,
    GASUConfigGenerator,
    GTEPConfigGenerator,
    GridStorageConfigGenerator,
    RTNConfigGenerator,
    STNConfigGenerator,
    SupplyChainConfigGenerator,
    UnitCommitmentConfigGenerator,
)
from environments.config_generators import energy, network


PROCESS_BENCHMARKS = {
    "asu": "Production Scheduling in Air Separation Unit (ASUEnv)",
    "gasu": "Integrated scheduling and maintenance (SchedMaintEnv)",
    "blending": "Multiperiod Blending Problem(BlendingEnv)",
}


def _load_benchmark(family: str):
    directory = PROCESS_BENCHMARKS[family]
    path = (
        Path(__file__).resolve().parents[2]
        / "environments"
        / "envs"
        / directory
        / "benchmark.py"
    )
    module_name = f"test_generator_classes_{family}_benchmark"
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


GENERATORS = [
    ("gtep", GTEPConfigGenerator),
    ("grid_storage", GridStorageConfigGenerator),
    ("unit_commitment", UnitCommitmentConfigGenerator),
    ("rtn", RTNConfigGenerator),
    ("stn", STNConfigGenerator),
    ("supply_chain", SupplyChainConfigGenerator),
    ("asu", ASUConfigGenerator),
    ("gasu", GASUConfigGenerator),
    ("blending", BlendingConfigGenerator),
]


def _assert_nested_equal(actual, expected):
    if isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(actual, expected)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_nested_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for actual_value, expected_value in zip(actual, expected):
            _assert_nested_equal(actual_value, expected_value)
    else:
        assert actual == expected


def test_base_generator_declares_the_shared_abstract_interface():
    assert inspect.isabstract(BaseConfigGenerator)
    assert {
        "generate_config",
        "generate_external_time_series",
        "generate_initial_point",
    }.issubset(BaseConfigGenerator.__abstractmethods__)


@pytest.mark.parametrize("family,generator_type", GENERATORS)
def test_class_config_matches_the_existing_public_generator(family, generator_type):
    generator = generator_type("s", seed=27)
    assert isinstance(generator, BaseConfigGenerator)

    if family in energy.ENERGY_FAMILIES:
        expected = getattr(energy, f"generate_{family}_config")("s", seed=27)
    elif family in network.NETWORK_FAMILIES:
        expected = getattr(network, f"generate_{family}_config")("s", seed=27)
    else:
        benchmark = _load_benchmark(family)
        expected = getattr(benchmark, f"generate_{family}_config")("s", seed=27)

    assert generator.generate_config() == expected
    assert generator.generate_config("m", seed=31) == generator_type(
        "m", seed=31
    ).generate_config()


@pytest.mark.parametrize(
    "family,generator_type",
    [entry for entry in GENERATORS if entry[0] in energy.ENERGY_FAMILIES],
)
def test_energy_series_match_config_and_initial_point_adapts_existing_helper(
    family, generator_type
):
    generator = generator_type("s", seed=19)
    config = generator.generate_config(forecast_mode="biased", forecast_bias=1.5)
    actual_profile = generator.generate_external_time_series(
        forecast_mode="biased", forecast_bias=1.5
    )
    if family == "gtep":
        expected_profile = config["env_init_cfgs"]["demand"]
    elif family == "grid_storage":
        expected_profile = config["env_init_cfgs"]["PowerDemandAtBus"]
    else:
        expected_profile = config["UC-v0"]["deterministic_demand"]
    assert actual_profile == expected_profile
    _assert_nested_equal(
        generator.generate_initial_point(),
        energy.generate_initial_state(family, "s", seed=19),
    )


def test_unit_commitment_external_series_tracks_selected_environment_config():
    generator = UnitCommitmentConfigGenerator("m", seed=41)
    config = generator.generate_config(env_id="UC-v1")

    assert generator.generate_external_time_series(env_id="UC-v1") == config[
        "UC-v1"
    ]["deterministic_demand"]


@pytest.mark.parametrize(
    "family,generator_type",
    [entry for entry in GENERATORS if entry[0] in network.NETWORK_FAMILIES],
)
def test_network_series_match_config_and_initial_point_is_seeded(family, generator_type):
    generator = generator_type("s", seed=19)
    config = getattr(network, f"generate_{family}_config")("s", seed=19)
    if family == "supply_chain":
        expected_point = config["env_init_cfgs"]["initial_inv"]
        env_config = config["env_init_cfgs"]
        parameters = env_config["demand_parameters"]
        rng = np.random.RandomState(parameters["seed"])
        first_retailer = env_config["num_markets"]
        retailer_stop = first_retailer + env_config["num_retailers"]
        expected_profile = {}
        for route_key in env_config["unit_price"]:
            source, destination = (int(value) for value in route_key.strip("()").split(","))
            if first_retailer <= source < retailer_stop:
                expected_profile[(source, destination)] = rng.normal(
                    parameters["mean"],
                    parameters["std"],
                    size=env_config["T"],
                ).tolist()
    else:
        expected_point = {
            name: float(values["X0"])
            for section in ("reactants", "intermediates", "products")
            for name, values in config[section].items()
        }
        expected_profile = {
            "demand": config["demand"],
            "utility_costs": config["utility_costs"],
            "elec_cost": config["elec_cost"],
        }
    assert generator.generate_external_time_series() == expected_profile
    assert generator.generate_initial_point() == expected_point


@pytest.mark.parametrize(
    "family,generator_type",
    [entry for entry in GENERATORS if entry[0] in PROCESS_BENCHMARKS],
)
def test_process_series_match_config_and_initial_point_adapts_benchmark(family, generator_type):
    generator = generator_type("s", seed=19)
    benchmark = _load_benchmark(family)
    config = generator.generate_config()
    actual_profile = generator.generate_external_time_series()
    if family == "asu":
        metadata = config["benchmark"]
        expected_profile = {
            "prices": metadata["price_profile"],
            "demand": metadata["demand_profile"],
        }
    elif family == "gasu":
        metadata = config["benchmark"]
        expected_profile = {
            "demand": metadata["demand_profile"],
            "electricity_prices": metadata["price_profile"],
        }
    else:
        metadata = config["env_init_cfgs"]["benchmark"]
        expected_profile = {
            "supply": metadata["supply_profile"],
            "demand": metadata["demand_profile"],
        }
    assert actual_profile == expected_profile
    assert actual_profile == getattr(benchmark, f"generate_{family}_profile")(
        "s", seed=19
    )
    assert generator.generate_initial_point() == getattr(
        benchmark, f"generate_{family}_initial_state"
    )(seed=19)
