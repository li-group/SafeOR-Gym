"""Focused contracts for generated network benchmarks."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
from pyomo.opt import TerminationCondition

from conftest import load_environment_module
from environments.config_generators.network import (
    DIFFICULTIES,
    generate_rtn_config,
    generate_stn_config,
    generate_supply_chain_config,
    write_network_configs,
)
from algorithms.optimization_agents.network_common import require_optimal_status


def _write(path, config):
    path.write_text(json.dumps(config), encoding="utf-8")
    return str(path)


def test_network_generators_are_seeded_and_cover_all_difficulties(tmp_path):
    for family, generator in (
        ("rtn", generate_rtn_config),
        ("stn", generate_stn_config),
        ("supply_chain", generate_supply_chain_config),
    ):
        first = generator("m", seed=17)
        second = generator("m", seed=17)
        assert first == second
        paths = write_network_configs(tmp_path / family, family, seed=17)
        assert tuple(paths) == tuple(DIFFICULTIES)
        assert all(path.is_file() for path in paths.values())


@pytest.mark.parametrize(
    ("directory", "class_name", "generator"),
    [
        ("Resource Task Network", "RTNEnv", generate_rtn_config),
        ("State Task Network", "STNEnv", generate_stn_config),
    ],
)
@pytest.mark.parametrize("difficulty", ["xxs", "m"])
def test_generated_process_networks_step_on_cpu(
    tmp_path, directory, class_name, generator, difficulty
):
    config_path = _write(tmp_path / f"{class_name}_{difficulty}.json", generator(difficulty, seed=5))
    cls = getattr(load_environment_module(directory), class_name)
    env = cls("generated", config_file=config_path, device="cpu")
    observation, _ = env.reset(seed=9)
    assert observation.device.type == "cpu"
    forecast_start = len(env.resources) + env.max_tau * len(env.pending_resources)
    assert observation[forecast_start].item() == pytest.approx(env.demand[env.products[0]][0])
    action = env.greedy_action(observation)
    next_observation, returned, terminated, truncated, _ = env.step(action)
    assert next_observation.device.type == "cpu"
    assert returned.device.type == "cpu"
    assert next_observation[forecast_start].item() == pytest.approx(
        env.demand[env.products[0]][1]
    )
    assert not bool(truncated.item())
    assert np.all(np.isfinite(next_observation.numpy()))
    assert np.all(np.isfinite(action))


@pytest.mark.parametrize(
    ("directory", "class_name", "generator"),
    [
        ("Resource Task Network", "RTNEnv", generate_rtn_config),
        ("State Task Network", "STNEnv", generate_stn_config),
    ],
)
@pytest.mark.parametrize("mode", ["deterministic", "unbiased", "biased"])
def test_process_forecast_modes_keep_next_period_exact(
    tmp_path, directory, class_name, generator, mode
):
    config_path = _write(
        tmp_path / f"{class_name}_{mode}.json",
        generator("m", seed=12, forecast_mode=mode, forecast_noise_std=0.5, forecast_bias=2.0),
    )
    cls = getattr(load_environment_module(directory), class_name)
    env = cls("forecast", config_file=config_path, device="cpu")
    observation, _ = env.reset(seed=2)
    forecast_start = len(env.resources) + env.max_tau * len(env.pending_resources)
    assert observation[forecast_start].item() == pytest.approx(env.demand[env.products[0]][0])


@pytest.mark.parametrize("difficulty", ["xxs", "m"])
def test_supply_chain_generator_steps_and_greedy_action_on_cpu(tmp_path, difficulty):
    config_path = _write(
        tmp_path / f"supply_{difficulty}.json",
        generate_supply_chain_config(difficulty, seed=8),
    )
    cls = load_environment_module("Multi-Echelon Supply Chain (InvMgmtEnv)").InvMgmtEnv
    env = cls("generated", config_file=config_path, device="cpu")
    observation, _ = env.reset(seed=3)
    action = env.greedy_action(observation)
    next_observation, returned, *_ = env.step(action)
    assert observation.device.type == "cpu"
    assert next_observation.device.type == "cpu"
    assert returned.device.type == "cpu"
    assert action.shape == env.action_space.shape
    assert np.all(np.isfinite(next_observation.numpy()))


def test_supply_chain_biased_forecast_preserves_next_period_truth(tmp_path):
    config = generate_supply_chain_config(
        "m", seed=13, forecast_mode="biased", forecast_noise_std=0.0, forecast_bias=2.0
    )
    config_path = _write(tmp_path / "supply_forecast.json", config)
    cls = load_environment_module("Multi-Echelon Supply Chain (InvMgmtEnv)").InvMgmtEnv
    env = cls("forecast", config_file=config_path, device="cpu")
    env.reset(seed=2)
    route = env.retailer_routes[0]
    window = env.state["demand_window"][route]
    assert window[0] == pytest.approx(env.demand[route][0])
    assert window[1] == pytest.approx(env.demand[route][1] + 2.0)


def test_optimal_status_requires_global_optimum():
    require_optimal_status(SimpleNamespace(solver=SimpleNamespace(termination_condition=TerminationCondition.optimal)))
    with pytest.raises(RuntimeError, match="termination condition"):
        require_optimal_status(SimpleNamespace(solver=SimpleNamespace(termination_condition=TerminationCondition.feasible)))


def test_moderate_full_space_models_build(tmp_path):
    cases = [
        (
            "Resource Task Network",
            "RTNEnv",
            generate_rtn_config,
            "build_optimization_model",
        ),
        (
            "State Task Network",
            "STNEnv",
            generate_stn_config,
            "build_optimization_model",
        ),
        (
            "Multi-Echelon Supply Chain (InvMgmtEnv)",
            "InvMgmtEnv",
            generate_supply_chain_config,
            "create_model",
        ),
    ]
    for directory, class_name, generator, builder_name in cases:
        gym_module = load_environment_module(directory)
        optimizer_module = load_environment_module(directory, "full_space_opt")
        path = _write(tmp_path / f"{class_name}_model.json", generator("m", seed=4))
        env_class = getattr(gym_module, class_name)
        env = env_class("model", config_file=path, device="cpu")
        if class_name == "InvMgmtEnv":
            model = getattr(optimizer_module, builder_name)(env, env.demand)
        else:
            model = getattr(optimizer_module, builder_name)(path, env.T)
        assert model is not None
