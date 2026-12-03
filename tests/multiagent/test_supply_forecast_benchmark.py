"""Information, turn order, forecast value, and evaluation contracts."""

from __future__ import annotations

import numpy as np
import pytest
from pettingzoo.test import api_test

from algorithms.multiagent import (
    FixedModelForecaster, ForecastLPController, GreedyController, LLMToolForecaster,
    TimeOnlyController, reward_safety_frontier, run_episode,
)
from environments.multiagent import make_supply_chain_forecast_env
from environments.multiagent.scenarios import HISTORY, split_seed
from environments.multiagent.tools import TOOL_NAMES, run_tool


def test_pettingzoo_api(capsys):
    env = make_supply_chain_forecast_env(difficulty="s")
    try:
        api_test(env, num_cycles=30, verbose_progress=False)
    finally:
        env.close()


def test_exact_immediate_demand_and_private_future(capsys):
    env = make_supply_chain_forecast_env(difficulty="s")
    try:
        env.reset(seed=3)
        before = env.observe("forecaster")
        exact = before["exact_demand"].copy()
        np.testing.assert_array_equal(exact, env._scenario.series[:, HISTORY])
        env._scenario.series[:, HISTORY + 1:] += 1000.0
        after = env.observe("forecaster")
        np.testing.assert_array_equal(before["history"], after["history"])
        np.testing.assert_array_equal(exact, after["exact_demand"])
        assert env.infos["forecaster"] == {}

        env.step(0)
        env.step(4)
        controller = env.observe("controller")
        np.testing.assert_array_equal(controller["forecast"][:, 0], exact)
        assert not np.any(controller["forecast"][:, 1:] > 100.0)
        env.step(TimeOnlyController().act(controller))
        for index, route in enumerate(env.routes):
            assert env._legacy.Dd[route][1] == pytest.approx(float(exact[index]))
        np.testing.assert_array_equal(
            env.observe("forecaster")["exact_demand"], env._scenario.series[:, HISTORY + 1]
        )
        assert "forecast_realization" not in env.infos["forecaster"]
    finally:
        env.close()


def test_two_queries_and_publication_order(capsys):
    env = make_supply_chain_forecast_env(difficulty="s")
    try:
        env.reset(seed=4)
        assert env.agent_selection == "forecaster"
        env.step(0)
        env.step(0)
        assert env.observe("forecaster")["action_mask"][:4].sum() == 0
        with pytest.raises(ValueError, match="action_mask"):
            env.step(2)
        env.step(4)
        assert env.agent_selection == "controller"
        env.step(TimeOnlyController().act(env.observe("controller")))
        assert env.agent_selection == "forecaster"
        assert env.infos["controller"]["diagnostics"]["tool_calls"] == 2
    finally:
        env.close()


def test_future_peak_changes_current_lp_action_without_changing_exact_demand(capsys):
    env = make_supply_chain_forecast_env(difficulty="l")
    try:
        env.reset(seed=5)
        env.step(0)
        env.step(4)
        low = env.observe("controller")
        low["on_hand"][:] = 0.0
        low["pipeline"][:] = 0.0
        low["forecast"][:, 1:] = 0.0
        low["forecast"][:, 0] = 1.0
        high = {key: value.copy() if isinstance(value, np.ndarray) else value for key, value in low.items()}
        high["forecast"][:, 3] = 8.0
        policy = ForecastLPController()
        assert np.any(policy.act(high) > policy.act(low) + 1e-5)
        np.testing.assert_array_equal(low["forecast"][:, 0], high["forecast"][:, 0])
    finally:
        env.close()


@pytest.mark.parametrize("name", TOOL_NAMES)
def test_tools_have_causal_nine_lead_output(name):
    rng = np.random.default_rng(9)
    history = np.maximum(0, 4 + rng.normal(0, 0.2, (1, HISTORY))).astype(np.float32)
    result = run_tool(name, history)
    assert result.forecast.shape == (1, 9)
    assert np.isfinite(result.forecast).all()
    assert np.isfinite(result.backtest_mae)


def test_paired_replay_and_oracle_label(capsys):
    args = dict(
        controller=GreedyController, controller_name="greedy", split="test",
        regime="mixed", seed_index=8, difficulty="s",
    )
    first = run_episode(forecaster=lambda: FixedModelForecaster("gaussian"), forecaster_name="gaussian", **args)
    second = run_episode(forecaster=lambda: FixedModelForecaster("gaussian"), forecaster_name="gaussian", **args)
    assert first.episode_reward == pytest.approx(second.episode_reward)
    assert first.episode_cost == pytest.approx(second.episode_cost)
    assert first.forecast_mae_by_lead == pytest.approx(second.forecast_mae_by_lead)
    assert first.tool_calls == 5
    oracle = run_episode(forecaster=None, forecaster_name="oracle", **args)
    assert oracle.oracle and oracle.tool_calls == 0
    report = reward_safety_frontier([first, oracle])
    assert len(report) == 2


def test_splits_and_llm_command_validation(capsys):
    assert len({split_seed(split, 0) for split in ("train", "validation", "test")}) == 3
    env = make_supply_chain_forecast_env(difficulty="s")
    try:
        env.reset(seed=1)
        observation = env.observe("forecaster")
        with pytest.raises(ValueError, match="unavailable"):
            LLMToolForecaster(lambda _: {"command": -1}).act(observation)
        with pytest.raises(ValueError, match="unavailable"):
            LLMToolForecaster(lambda _: {"command": 7}).act(observation)
        assert LLMToolForecaster(lambda _: {"command": 0}).act(observation) == 0
    finally:
        env.close()


def test_end_of_horizon_keeps_window_shape_and_exact_imminent_demand(capsys):
    env = make_supply_chain_forecast_env(difficulty="s")
    try:
        env.reset(seed=2)
        for period in range(env.horizon):
            assert env.agent_selection == "forecaster"
            exact = env.observe("forecaster")["exact_demand"].copy()
            env.step(0)
            env.step(4)
            observation = env.observe("controller")
            assert observation["forecast"].shape == (env.route_count, 10)
            np.testing.assert_array_equal(observation["forecast"][:, 0], exact)
            env.step(TimeOnlyController().act(observation))
            assert env._legacy.t == period + 1
        assert all(env.terminations.values())
    finally:
        env.close()
