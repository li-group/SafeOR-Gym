"""Episode-fixed truth and forecast isolation contracts for energy environments."""

from __future__ import annotations

import json

import numpy as np
import pytest

from conftest import load_environment_module
from environments.config_generators.energy import (
    generate_gtep_config,
    generate_grid_storage_config,
    generate_unit_commitment_config,
)
from environments.exogenous import EpisodeExogenousData, episode_rng


GTEP = "Generation and Transmission Expansion Planning(GTEPEnv)"
GRID = "Grid Integrated Energy Storage (GridStorageEnv)"


def _write_config(tmp_path, name, config):
    path = tmp_path / name
    path.write_text(json.dumps(config), encoding="utf-8")
    return str(path)


def _construct_energy_env(tmp_path, directory, factory, class_name, env_id, name):
    module = load_environment_module(directory)
    config_path = _write_config(tmp_path, name, factory("s", seed=19))
    return getattr(module, class_name)(env_id, config_file=config_path, device="cpu")


def test_episode_exogenous_data_copies_freezes_and_separates_named_streams():
    source = np.arange(6.0).reshape(3, 2)
    data = EpisodeExogenousData({"demand": source}, seed=13)
    source[0, 0] = 99.0

    assert data.horizon == 3
    assert data.names == ("demand",)
    np.testing.assert_array_equal(data.at(0)["demand"], [0.0, 1.0])
    assert not data.series["demand"].flags.writeable
    with pytest.raises(ValueError):
        data.series["demand"].setflags(write=True)
    snapshot = data.oracle_snapshot()
    snapshot["demand"][0, 0] = -1.0
    assert data.at(0)["demand"][0] == 0.0

    truth_a = episode_rng(13, "truth:demand").normal(size=8)
    _ = episode_rng(13, "forecast:demand").normal(size=40)
    truth_b = episode_rng(13, "truth:demand").normal(size=8)
    np.testing.assert_array_equal(truth_a, truth_b)
    np.testing.assert_array_equal(data.rng("truth:demand").normal(size=8), truth_a)


def test_energy_generated_lookahead_keeps_stochastic_first_lead_exact():
    deterministic = generate_unit_commitment_config("xxs", seed=4)
    stochastic = generate_unit_commitment_config(
        "xxs", seed=4, forecast_mode="unbiased", forecast_noise_std=1.0
    )

    assert deterministic["common"]["forecast_length"] == 3
    assert deterministic["common"]["forecast_known_steps"] == 3
    assert stochastic["common"]["forecast_length"] == 3
    assert stochastic["common"]["forecast_known_steps"] == 1


@pytest.mark.parametrize(
    ("directory", "factory", "class_name", "env_id", "filename"),
    [
        (GTEP, generate_gtep_config, "Generator_transmission_expansion_env", "Capacity-Expansion", "gtep.json"),
        (GRID, generate_grid_storage_config, "BatteryOperationEnv", "Battery-v0", "grid.json"),
    ],
)
def test_energy_truth_is_read_only_and_forecast_reads_are_stable(
    tmp_path, directory, factory, class_name, env_id, filename
):
    env = _construct_energy_env(
        tmp_path, directory, factory, class_name, env_id, filename
    )
    env.reset(seed=31)
    truth = env.actual_truth.copy()
    if directory == GTEP:
        region = env.regions[0]
        first = env._forecast_region(region)
        repeated = env._forecast_region(region)
    else:
        bus = env.Buses[0]
        first = env._forecast_bus(bus)
        repeated = env._forecast_bus(bus)

    np.testing.assert_array_equal(first, repeated)
    np.testing.assert_array_equal(env.actual_truth, truth)
    assert not env.actual_truth.flags.writeable
    assert "actual_truth" not in env.reset(seed=31)[1]


def _normal_uc_config(*, forecast_mode, noise_std, price_profile=None):
    config = generate_unit_commitment_config(
        "s",
        seed=7,
        forecast_mode=forecast_mode,
        forecast_noise_std=noise_std,
        production_price_profile=price_profile,
    )
    # Exercise the legacy normal model type: its full truth is sampled once at
    # reset, independently of how the observation forecast is generated.
    config["common"]["model_type"] = "normal"
    return config


def _load_uc(tmp_path, name, config, *, seed=23):
    module = load_environment_module("UnitCommitment")
    path = _write_config(tmp_path, name, config)
    return module.UnitCommitmentMasterEnv(
        "UC-v0", config_file=path, device="cpu", seed=seed
    )


def test_uc_normal_truth_is_fixed_and_independent_of_forecast_mode(tmp_path):
    deterministic = _load_uc(
        tmp_path,
        "uc_deterministic.json",
        _normal_uc_config(forecast_mode="deterministic", noise_std=0.0),
    )
    stochastic = _load_uc(
        tmp_path,
        "uc_stochastic.json",
        _normal_uc_config(forecast_mode="unbiased", noise_std=2.0),
    )
    deterministic.reset(seed=23)
    stochastic.reset(seed=23)

    np.testing.assert_array_equal(deterministic.actual_truth, stochastic.actual_truth)
    np.testing.assert_array_equal(stochastic.D_forecast, stochastic._forecast_demand())
    np.testing.assert_array_equal(stochastic.D_forecast[0], stochastic.actual_truth[0])
    assert not np.array_equal(stochastic.D_forecast[1:], stochastic.actual_truth[1:3])

    fixed_truth = stochastic.actual_truth.copy()
    stochastic.reset(seed=23)
    np.testing.assert_array_equal(stochastic.actual_truth, fixed_truth)
    stochastic.reset(seed=24)
    assert not np.array_equal(stochastic.actual_truth, fixed_truth)


def test_uc_price_forecast_is_opt_in_and_uses_its_own_forecast_stream(tmp_path):
    profile = [0.8, 1.2, 0.9, 1.1, 1.0]
    stochastic = _load_uc(
        tmp_path,
        "uc_price.json",
        _normal_uc_config(
            forecast_mode="unbiased", noise_std=0.4, price_profile=profile
        ),
    )
    no_price = _load_uc(
        tmp_path,
        "uc_no_price.json",
        generate_unit_commitment_config("s", seed=7),
    )
    no_noise = _load_uc(
        tmp_path,
        "uc_price_no_noise.json",
        _normal_uc_config(
            forecast_mode="unbiased", noise_std=0.0, price_profile=profile
        ),
    )
    stochastic.reset(seed=23)
    no_price.reset(seed=23)
    no_noise.reset(seed=23)

    state = stochastic._get_state(mode="dict")
    price_truth = stochastic.exogenous.oracle_snapshot()["production_price_profile"]
    price_forecast = state["production_price_forecast"]
    assert "production_price_forecast" not in no_price._get_state(mode="dict")
    np.testing.assert_array_equal(price_truth, profile)
    assert price_forecast[0] == profile[0]
    assert price_forecast[1] != profile[1]
    np.testing.assert_array_equal(
        price_forecast, stochastic._forecast_production_price()
    )
    np.testing.assert_array_equal(
        stochastic.actual_truth, no_noise.actual_truth
    )
    np.testing.assert_array_equal(
        stochastic.exogenous.oracle_snapshot()["production_price_profile"],
        no_noise.exogenous.oracle_snapshot()["production_price_profile"],
    )
    assert not np.array_equal(
        price_forecast, no_noise.production_price_forecast
    )

    generation = np.ones(stochastic.num_gen)
    base_cost = np.sum(
        stochastic.a * generation**2 + stochastic.b * generation + stochastic.c
    )
    assert stochastic._compute_production_reward(generation) == pytest.approx(
        -profile[0] * base_cost
    )
