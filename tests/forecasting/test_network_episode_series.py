"""Episode-fixed realization and bounded forecast contracts for network worlds."""

from __future__ import annotations

import json

import numpy as np
import pytest

from conftest import load_environment_module
from environments.config_generators.network import (
    generate_rtn_config,
    generate_stn_config,
    generate_supply_chain_config,
)


PROCESS_CASES = [
    ("Resource Task Network", "RTNEnv", generate_rtn_config),
    ("State Task Network", "STNEnv", generate_stn_config),
]


def _write_config(tmp_path, name, config):
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return str(path)


def _array(observation):
    return observation.detach().cpu().numpy() if hasattr(observation, "detach") else np.asarray(observation)


def _global_numpy_state():
    state = np.random.get_state()
    return state[0], state[1].copy(), state[2:]


def _assert_global_numpy_state_equal(left, right):
    assert left[0] == right[0]
    np.testing.assert_array_equal(left[1], right[1])
    assert left[2] == right[2]


def _process_env(tmp_path, directory, class_name, generator, *, horizon, mode="deterministic"):
    config = generator(
        "xxs",
        seed=19,
        forecast_mode=mode,
        forecast_noise_std=0.0,
        forecast_bias=2.0,
    )
    config["forecast"]["forecast_horizon"] = horizon
    for product in config["demand"]:
        config["demand"][product] = {
            str(period): -float(10 * period) for period in range(1, 4)
        }
    for utility in config["utility_costs"]:
        config["utility_costs"][utility] = {
            str(period): float(10 * period) for period in range(1, 4)
        }
    path = _write_config(tmp_path, class_name, config)
    cls = getattr(load_environment_module(directory), class_name)
    return cls("episode-series", config_file=path, device="cpu"), config


def _process_demand_window(env, observation):
    start = len(env.resources) + env.max_tau * len(env.pending_resources)
    stop = start + env.T * len(env.products)
    return _array(observation)[start:stop].reshape(env.T, len(env.products))


def _process_price_window(env, observation):
    start = (
        len(env.resources)
        + env.max_tau * len(env.pending_resources)
        + env.T * len(env.products)
    )
    return _array(observation)[start:].reshape(
        env.forecast_horizon, len(env.exogenous_series_layout["utility_prices"])
    )


@pytest.mark.parametrize("directory,class_name,generator", PROCESS_CASES)
@pytest.mark.parametrize(
    "horizon,expected",
    [
        (1, [-10.0, 0.0, 0.0]),
        (3, [-10.0, -20.0, -30.0]),
    ],
)
def test_process_network_observations_respect_visible_horizon(
    tmp_path, directory, class_name, generator, horizon, expected
):
    env, _config = _process_env(
        tmp_path, directory, class_name, generator, horizon=horizon
    )
    observation, _info = env.reset(seed=3)

    assert env.observation_space.shape[-1] == len(env.resources) + (
        env.max_tau * len(env.pending_resources)
        + env.T * len(env.products)
        + env.forecast_horizon * len(env.utility_costs)
    )
    np.testing.assert_array_equal(
        _process_demand_window(env, observation)[:, 0], expected
    )
    expected_prices = [10.0] if horizon == 1 else [10.0, 20.0, 30.0]
    np.testing.assert_array_equal(
        _process_price_window(env, observation)[:, 0], expected_prices
    )

    next_observation, *_ = env.step(-np.ones(env.action_space.shape, dtype=np.float32))
    expected_next = [-20.0, -30.0, 0.0] if horizon == 3 else [-20.0, 0.0, 0.0]
    np.testing.assert_array_equal(
        _process_demand_window(env, next_observation)[:, 0], expected_next
    )
    expected_next_prices = [20.0, 30.0, 0.0] if horizon == 3 else [20.0]
    np.testing.assert_array_equal(
        _process_price_window(env, next_observation)[:, 0], expected_next_prices
    )


@pytest.mark.parametrize("directory,class_name,generator", PROCESS_CASES)
def test_process_demand_uses_numeric_period_order(
    tmp_path, directory, class_name, generator
):
    env, config = _process_env(
        tmp_path, directory, class_name, generator, horizon=3
    )
    for product in config["demand"]:
        config["demand"][product] = {"3": -30.0, "2": -20.0, "1": -10.0}
    with open(env.config_file, "w", encoding="utf-8") as stream:
        json.dump(config, stream)

    env.get_data()
    observation, _info = env.reset(seed=3)
    product = env.products[0]
    np.testing.assert_array_equal(env.demand[product], [-10.0, -20.0, -30.0])
    np.testing.assert_array_equal(
        _process_demand_window(env, observation)[:, 0], [-10.0, -20.0, -30.0]
    )

    next_observation, *_ = env.step(-np.ones(env.action_space.shape, dtype=np.float32))
    np.testing.assert_array_equal(
        _process_demand_window(env, next_observation)[:, 0], [-20.0, -30.0, 0.0]
    )


@pytest.mark.parametrize("directory,class_name,generator", PROCESS_CASES)
def test_process_network_missing_horizon_defaults_to_three(
    tmp_path, directory, class_name, generator
):
    config = generator("xxs", seed=23)
    config.pop("forecast")
    for product in config["demand"]:
        config["demand"][product] = {str(period): -10.0 * period for period in range(1, 4)}
    path = _write_config(tmp_path, class_name, config)
    cls = getattr(load_environment_module(directory), class_name)
    env = cls("default-horizon", config_file=path, device="cpu")

    observation, _info = env.reset(seed=2)

    assert env.forecast_horizon == 3
    np.testing.assert_array_equal(
        _process_demand_window(env, observation)[:, 0], [-10.0, -20.0, -30.0]
    )


@pytest.mark.parametrize("directory,class_name,generator", PROCESS_CASES)
def test_stochastic_process_forecasts_keep_one_exact_slot_and_cache_reads(
    tmp_path, directory, class_name, generator
):
    env, config = _process_env(
        tmp_path, directory, class_name, generator, horizon=3, mode="biased"
    )
    # Even a legacy xxs configuration that declares three known slots must not
    # turn stochastic future targets into observed truth.
    config["forecast"]["known_steps"] = 3
    config["forecast"]["noise_std"] = 0.25
    with open(env.config_file, "w", encoding="utf-8") as stream:
        json.dump(config, stream)
    env.get_data()
    global_state = _global_numpy_state()
    observation, _info = env.reset(seed=5)

    first_read = _process_demand_window(env, observation).copy()
    repeated_read = env._compute_padded_future_demand().reshape(
        env.T, len(env.products)
    )
    np.testing.assert_array_equal(first_read, repeated_read)
    assert first_read[0, 0] == pytest.approx(env.demand[env.products[0]][0])
    assert not np.allclose(first_read[1:, 0], [-20.0, -30.0])
    assert env._forecast_models[env.products[0]].config.known_steps == 1
    np.testing.assert_array_equal(env.demand[env.products[0]], [-10.0, -20.0, -30.0])
    prices = _process_price_window(env, observation)
    np.testing.assert_array_equal(
        prices[:, 0], env._compute_padded_future_utility_prices().reshape(3, -1)[:, 0]
    )
    assert prices[0, 0] == pytest.approx(10.0)
    assert not np.allclose(prices[1:, 0], [20.0, 30.0])
    assert env._utility_forecast_models[env.exogenous_series_layout["utility_prices"][0]].config.known_steps == 1
    np.testing.assert_array_equal(
        env.exogenous_data.series["utility_prices"][:, 0], [10.0, 20.0, 30.0]
    )
    env.step(-np.ones(env.action_space.shape, dtype=np.float32))
    _assert_global_numpy_state_equal(global_state, _global_numpy_state())


@pytest.mark.parametrize("generator", [generate_rtn_config, generate_stn_config])
def test_process_forecast_mode_does_not_change_realized_series(generator):
    deterministic = generator("xxs", seed=31, forecast_mode="deterministic")
    stochastic = generator("xxs", seed=31, forecast_mode="biased")

    assert deterministic["demand"] == stochastic["demand"]
    assert deterministic["utility_costs"] == stochastic["utility_costs"]
    assert deterministic["elec_cost"] == stochastic["elec_cost"]
    assert deterministic["forecast"]["known_steps"] == 3
    assert stochastic["forecast"]["known_steps"] == 1


def test_supply_chain_truth_is_sampled_at_reset_and_window_zero_pads_at_episode_end(
    tmp_path, monkeypatch
):
    config = generate_supply_chain_config(
        "xxs", seed=37, forecast_mode="biased", forecast_noise_std=0.0, forecast_bias=2.0
    )
    path = _write_config(tmp_path, "supply-chain", config)
    module = load_environment_module("Multi-Echelon Supply Chain (InvMgmtEnv)")
    env = module.InvMgmtEnv("episode-series", config_file=path, device="cpu")
    global_state = _global_numpy_state()
    _observation, reset_info = env.reset(seed=11)
    route = env.retailer_routes[0]
    realized = env.demand[route].copy()
    assert not env.exogenous_data.series["demand"].flags.writeable
    initial_observation = _array(_observation).copy()
    replay_observation, _replay_info = env.reset(seed=11)
    np.testing.assert_array_equal(_array(replay_observation), initial_observation)
    np.testing.assert_array_equal(env.demand[route], realized)
    start_window = list(reset_info["dict_state"]["demand_window"][route])
    assert start_window == pytest.approx([realized[0], realized[1] + 2.0, realized[2] + 2.0])

    def unexpected_truth_sampler():
        raise AssertionError("step must use the reset-time demand realization")

    monkeypatch.setattr(env, "_initialize_state_arrays", unexpected_truth_sampler)
    no_order = -np.ones(env.action_space.shape, dtype=np.float32)
    env.step(no_order)
    env.step(no_order)
    assert env.state["demand_window"][route] == pytest.approx([realized[2], 0.0, 0.0])
    _observation, _reward, _terminated, _truncated, final_info = env.step(no_order)

    np.testing.assert_array_equal(env.demand[route], realized)
    assert env.t == env.T
    assert env.state["demand_window"][route] == [0.0, 0.0, 0.0]
    assert final_info == {"unmet_demand": 0.0, "surplus_charge": 0.0}
    _assert_global_numpy_state_equal(global_state, _global_numpy_state())


def test_supply_chain_forecast_mode_does_not_change_reset_realization(tmp_path):
    module = load_environment_module("Multi-Echelon Supply Chain (InvMgmtEnv)")
    trajectories = []
    for mode in ("deterministic", "unbiased"):
        config = generate_supply_chain_config("xxs", seed=41, forecast_mode=mode)
        path = _write_config(tmp_path, f"supply-{mode}", config)
        env = module.InvMgmtEnv(mode, config_file=path, device="cpu")
        env.reset(seed=7)
        trajectories.append({route: values.copy() for route, values in env.demand.items()})

    assert trajectories[0].keys() == trajectories[1].keys()
    for route in trajectories[0]:
        np.testing.assert_array_equal(trajectories[0][route], trajectories[1][route])


@pytest.mark.parametrize("family", ["rtn", "stn", "supply_chain"])
def test_gymnasium_network_info_does_not_publish_realized_future_targets(family):
    from environments.gymnasium_api import make_gymnasium_env

    env = make_gymnasium_env(
        family,
        difficulty="xxs",
        seed=43,
        forecast_mode="biased",
        forecast_noise_std=0.0,
        forecast_bias=1.5,
    )
    try:
        observation, info = env.reset(seed=17)
        assert observation.shape == env.observation_space.shape
        assert "forecast_realization" not in info
        assert "utility_costs" not in info
        assert "elec_cost" not in info
        if "forecast" in info:
            if family in ("rtn", "stn"):
                channels = len(env.legacy_env.products) + len(
                    env.legacy_env.utility_costs
                )
            else:
                channels = len(env.legacy_env.retailer_routes)
            assert len(info["forecast"]) <= 3 * channels
    finally:
        env.close()
