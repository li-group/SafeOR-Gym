"""Generated-instance, forecast, policy, and device contracts for energy."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from algorithms.greedy_agents.gtep_agent import (
    GTEPGreedyAgent,
    gtep_greedy_action,
    gtep_greedy_candidates,
    make_gtep_greedy_agent,
)
from algorithms.greedy_agents.grid_storage_agent import (
    GridStorageGreedyAgent,
    grid_storage_greedy_action,
    grid_storage_greedy_candidates,
    make_grid_storage_greedy_agent,
)
from algorithms.greedy_agents.unit_commitment_agent import (
    UnitCommitmentGreedyAgent,
    unit_commitment_greedy_action,
    unit_commitment_greedy_candidates,
    make_unit_commitment_greedy_agent,
)
from conftest import load_environment_module
from environments.config_generators.energy import (
    DIFFICULTIES,
    generate_gtep_config,
    generate_grid_storage_config,
    generate_initial_state,
    generate_load_profile,
    generate_unit_commitment_config,
)


def _write(tmp_path, name, config):
    path = tmp_path / name
    path.write_text(json.dumps(config), encoding="utf-8")
    return str(path)


def test_seeded_profile_and_initial_state_are_reproducible():
    first = generate_load_profile(12, seed=14, series=2)
    second = generate_load_profile(12, seed=14, series=2)
    other = generate_load_profile(12, seed=15, series=2)
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, other)
    assert generate_initial_state("gtep", "m", seed=8) == generate_initial_state("gtep", "m", seed=8)


@pytest.mark.parametrize("difficulty", tuple(DIFFICULTIES))
def test_energy_generators_cover_xxs_through_xxl(difficulty):
    gtep = generate_gtep_config(difficulty, seed=3)
    grid = generate_grid_storage_config(difficulty, seed=3)
    uc = generate_unit_commitment_config(difficulty, seed=3)
    spec = DIFFICULTIES[difficulty]
    assert gtep["env_init_cfgs"]["T"] == spec.episode_horizon
    assert grid["env_init_cfgs"]["time_periods"] == spec.episode_horizon
    assert uc["common"]["T"] == spec.episode_horizon
    assert gtep["env_init_cfgs"]["window_len"] == spec.forecast_horizon
    assert grid["env_init_cfgs"]["DemandForecastHorizon"] == spec.forecast_horizon
    assert uc["common"]["forecast_length"] == spec.forecast_horizon


@pytest.mark.parametrize("mode", ["deterministic", "unbiased", "biased"])
def test_gtep_forecast_modes_keep_next_period_exact(tmp_path, mode):
    config = generate_gtep_config(
        "m", seed=4, forecast_mode=mode, forecast_noise_std=100.0, forecast_bias=3.0
    )
    path = _write(tmp_path, f"gtep_{mode}.json", config)
    module = load_environment_module("Generation and Transmission Expansion Planning(GTEPEnv)")
    env = module.Generator_transmission_expansion_env("Capacity-Expansion", config_file=path, device="cpu", seed=9)
    env.reset(seed=9)
    truth = env.demand[env.regions[0]]["1"]
    assert env.state["Dem"][env.regions[0], 0] == pytest.approx(truth)
    if mode == "deterministic":
        np.testing.assert_allclose(
            [env.state["Dem"][env.regions[0], i] for i in range(env.window_len)],
            [env.demand[env.regions[0]][str(i + 1)] for i in range(env.window_len)],
        )
    else:
        assert any(
            env.state["Dem"][env.regions[0], i]
            != pytest.approx(env.demand[env.regions[0]].get(str(i + 1), 0.0))
            for i in range(1, env.window_len)
        )


def test_generated_energy_instances_run_on_cpu_and_greedy_actions_are_meaningful(tmp_path):
    gtep_module = load_environment_module("Generation and Transmission Expansion Planning(GTEPEnv)")
    gtep = gtep_module.Generator_transmission_expansion_env(
        "Capacity-Expansion", config_file=_write(tmp_path, "gtep.json", generate_gtep_config("xxs", seed=2)), device="cpu"
    )
    gtep_obs, _ = gtep.reset(seed=2)
    gtep_action = GTEPGreedyAgent(gtep).act(gtep_obs)
    np.testing.assert_array_equal(gtep_action, gtep_greedy_action(gtep, gtep_obs))
    assert isinstance(gtep_obs, torch.Tensor) and gtep_obs.device.type == "cpu"
    assert gtep_action.shape == gtep.action_space.shape
    assert np.all(np.isfinite(gtep_action))
    assert np.any(gtep_action > -0.99)

    grid_module = load_environment_module("Grid Integrated Energy Storage (GridStorageEnv)")
    grid = grid_module.BatteryOperationEnv(
        "Battery-v0", config_file=_write(tmp_path, "grid.json", generate_grid_storage_config("m", seed=2)), device="cpu"
    )
    grid_obs, _ = grid.reset(seed=2)
    grid_action = GridStorageGreedyAgent(grid).act(grid_obs)
    np.testing.assert_array_equal(
        grid_action, grid_storage_greedy_action(grid, grid_obs)
    )
    assert isinstance(grid_obs, torch.Tensor) and grid_obs.device.type == "cpu"
    assert grid_action.shape == grid.action_space.shape
    assert np.all(np.isfinite(grid_action))
    assert np.any(grid_action > -0.99)

    uc_module = load_environment_module("UnitCommitment")
    uc = uc_module.UnitCommitmentMasterEnv(
        "UC-v0", config_file=_write(tmp_path, "uc.json", generate_unit_commitment_config("xxs", seed=2)), device="cpu"
    )
    uc_obs, _ = uc.reset(seed=2)
    uc_action = UnitCommitmentGreedyAgent(uc).act(uc_obs)
    np.testing.assert_array_equal(
        uc_action, unit_commitment_greedy_action(uc, uc_obs)
    )
    assert isinstance(uc_obs, np.ndarray)
    assert uc_action.shape == uc.action_space.shape
    assert np.all(np.isfinite(uc_action))
    assert np.any(uc_action[:uc.num_gen] > 0.0)


def test_energy_greedy_helpers_are_available_from_canonical_family_modules():
    assert callable(gtep_greedy_candidates)
    assert callable(grid_storage_greedy_candidates)
    assert callable(unit_commitment_greedy_candidates)
    assert callable(make_gtep_greedy_agent)
    assert callable(make_grid_storage_greedy_agent)
    assert callable(make_unit_commitment_greedy_agent)


def test_unit_commitment_unbiased_forecast_is_seeded_and_exact_first_value(tmp_path):
    config = generate_unit_commitment_config(
        "s", seed=7, forecast_mode="unbiased", forecast_noise_std=100.0
    )
    path = _write(tmp_path, "uc_unbiased.json", config)
    module = load_environment_module("UnitCommitment")
    first = module.UnitCommitmentMasterEnv("UC-v0", config_file=path, device="cpu", seed=10)
    second = module.UnitCommitmentMasterEnv("UC-v0", config_file=path, device="cpu", seed=10)
    first.reset(seed=10)
    second.reset(seed=10)
    np.testing.assert_array_equal(first.D_forecast, second.D_forecast)
    np.testing.assert_allclose(first.D_forecast[0], first.deterministic_demand[0])
    assert not np.array_equal(first.D_forecast[1:], first.deterministic_demand[1:])
