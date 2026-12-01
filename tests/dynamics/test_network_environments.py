"""Solver-free diagnostics for inventory and process-network environments."""

import numpy as np
import pytest

from conftest import load_environment_module


def scalar(value):
    return value.detach().cpu().item() if hasattr(value, "detach") else float(value)


@pytest.mark.parametrize(
    ("directory", "class_name", "zero_name", "positive_name"),
    [
        ("Resource Task Network", "RTNEnv", "easy_zero_environment_config.json", "easy_environment_config.json"),
        ("State Task Network", "STNEnv", "easy_zero_environment_config.json", "easy_environment_config.json"),
    ],
)
def test_easy_zero_means_zero_minimum_batch_not_zero_state(
    repo_root, directory, class_name, zero_name, positive_name
):
    module = load_environment_module(directory)
    cls = getattr(module, class_name)
    root = repo_root / "environments" / "envs" / directory
    zero_env = cls("diagnostic", config_file=str(root / zero_name), device="cpu")
    positive_env = cls("diagnostic", config_file=str(root / positive_name), device="cpu")

    assert np.all(zero_env.min_batch == 0.0)
    assert np.any(positive_env.min_batch > 0.0)
    assert np.any(zero_env.inventory > 0.0)
    assert any(np.any(np.asarray(values) != 0.0) for values in zero_env.demand.values())


@pytest.mark.parametrize(
    ("directory", "class_name", "config_name"),
    [
        ("Resource Task Network", "RTNEnv", "easy_zero_environment_config.json"),
        ("State Task Network", "STNEnv", "easy_zero_environment_config.json"),
    ],
)
def test_process_network_step_returns_next_period_demand(
    repo_root, directory, class_name, config_name
):
    module = load_environment_module(directory)
    cls = getattr(module, class_name)
    config = repo_root / "environments" / "envs" / directory / config_name
    env = cls("diagnostic", config_file=str(config), device="cpu")

    # Replace the benchmark demand with a hand-readable trajectory.
    for product_index, product in enumerate(env.products):
        env.demand[product] = [10.0 + product_index, 20.0 + product_index] + [0.0] * (env.T - 2)
    env.reset(seed=7)
    no_op = -np.ones(env.action_space.shape, dtype=np.float32)
    observation, _reward, _terminated, _truncated, _info = env.step(no_op)

    demand_start = len(env.resources) + env.max_tau * len(env.pending_resources)
    returned_first_demand = observation.detach().cpu().numpy()[demand_start]
    assert env.t == 1
    assert returned_first_demand == pytest.approx(20.0)


def test_supply_chain_config_seed_reproduces_demand(repo_root):
    module = load_environment_module("Multi-Echelon Supply Chain (InvMgmtEnv)")
    config = (
        repo_root / "environments" / "envs"
        / "Multi-Echelon Supply Chain (InvMgmtEnv)" / "supply_chain_config.json"
    )
    env = module.InvMgmtEnv("SupplyChain-v0", config_file=str(config), device="cpu")
    env.reset(seed=1)
    first = {route: values.copy() for route, values in env.demand.items()}
    env.reset(seed=999)
    for route in first:
        np.testing.assert_allclose(env.demand[route], first[route])


def test_supply_chain_returned_reward_matches_recorded_reward(repo_root, monkeypatch):
    module = load_environment_module("Multi-Echelon Supply Chain (InvMgmtEnv)")
    config = (
        repo_root / "environments" / "envs"
        / "Multi-Echelon Supply Chain (InvMgmtEnv)" / "supply_chain_config.json"
    )
    env = module.InvMgmtEnv("SupplyChain-v0", config_file=str(config), device="cpu")
    env.reset(seed=3)
    monkeypatch.setattr(env, "calculate_reward", lambda: (10.0, 3.0))
    no_order = -np.ones(env.action_space.shape, dtype=np.float32)

    _obs, returned_reward, _done, _truncated, _info = env.step(no_order)
    assert env.reward == pytest.approx(7.0)
    assert scalar(returned_reward) == pytest.approx(env.reward - env.cost)
