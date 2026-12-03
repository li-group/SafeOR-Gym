"""Causal and horizon checks for bounded ASU/GASU optimization adapters."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyomo.environ as pyo
import pytest

from algorithms.optimization_agents.asu_agent import ASUOptimizationAgent
from algorithms.optimization_agents.gasu_agent import GASUOptimizationAgent
from algorithms.optimization_agents.process_forecast_bridge import (
    make_process_forecast_optimization_agent,
)
from environments.gymnasium_api import _load, make_gymnasium_env


_FAMILIES = ("asu", "gasu")
_SENTINEL = 987654.0


def _require_gurobi():
    solver = pyo.SolverFactory("gurobi")
    if not solver.available(exception_flag=False):
        pytest.skip("Gurobi is not installed or licensed in this environment")


def _make_env(family: str, forecast_horizon: int):
    kwargs = (
        {"forecast_horizon": forecast_horizon}
        if family == "asu"
        else {"state_horizon": forecast_horizon}
    )
    env = make_gymnasium_env(
        family,
        difficulty="xxs",
        seed=17,
        forecast_mode="deterministic",
        forecast_noise_std=0.0,
        **kwargs,
    )
    observation, _info = env.reset(seed=17)
    return env, observation


def _result(agent):
    assert agent.last_result is not None
    assert agent.last_result.raw_result is agent.last_forecast_result
    return agent.last_result.raw_result


@pytest.mark.parametrize("family", _FAMILIES)
@pytest.mark.parametrize("forecast_horizon", (1, 3))
def test_generated_xxs_process_bridge_solves_only_visible_forecast(
    family, forecast_horizon
):
    _require_gurobi()
    env, observation = _make_env(family, forecast_horizon)
    try:
        agent = make_process_forecast_optimization_agent(family, env)
        action = agent.act(observation)
        result = _result(agent)
        native = env.legacy_env
        expected_horizon = min(int(native.T), forecast_horizon)

        assert isinstance(agent, ASUOptimizationAgent if family == "asu" else GASUOptimizationAgent)
        assert np.asarray(action).shape == tuple(env.action_space.shape)
        assert result.snapshot.horizon == expected_horizon
        assert result.plan.shape[0] == expected_horizon
        assert result.solver_status == "ok"
        assert result.termination_condition == "optimal"
        assert result.objective_value == pytest.approx(
            result.metrics["predicted_reward"], abs=2e-5
        )
        assert result.snapshot.data["uses_forecasts"] is True
        assert result.snapshot.data["uses_actual_future_timeseries"] is False
        assert result.metrics["bounded_forecast_model_optimal"] is True
        assert result.upper_bound_certified is False
        assert result.metrics["universal_return_bound_certified"] is False
        assert result.snapshot.data["forecast_information_source"] == (
            "public_observation_forecast_and_current_state"
        )
        assert len(result.snapshot.data["prices"]) == expected_horizon
        assert len(result.snapshot.data["demand"]) == expected_horizon

        if family == "gasu":
            assert result.metrics["native_demand_deadband_tolerance"] == pytest.approx(
                native.penalty_threshold
            )
            if np.all(np.abs(result.snapshot.data["demand"]) <= native.penalty_threshold):
                assert result.metrics["all_idle_plan"] is True
                assert result.objective_value == pytest.approx(0.0, abs=1e-7)
                assert result.metrics[
                    "all_idle_plan_is_native_optimum_under_nonnegative_prices"
                ] is True
        else:
            demand = np.asarray(result.snapshot.data["demand"], dtype=float)
            assert demand.shape == (expected_horizon, len(native.products))

        serialized = json.dumps(result.snapshot.to_dict())
        assert str(_SENTINEL) not in serialized
    finally:
        env.close()


class _ForbiddenTruth:
    def oracle_snapshot(self):
        raise AssertionError("forecast bridge consulted private episode truth")


@pytest.mark.parametrize("family", _FAMILIES)
@pytest.mark.parametrize("forecast_horizon", (1, 3))
def test_changing_hidden_future_truth_cannot_change_callback_solution(
    family, forecast_horizon
):
    _require_gurobi()
    env, observation = _make_env(family, forecast_horizon)
    try:
        physical = env.legacy_env
        agent = make_process_forecast_optimization_agent(family, env)
        first_action = np.asarray(agent.act(observation)).copy()
        first_result = _result(agent)
        first_objective = first_result.objective_value
        first_snapshot = json.dumps(first_result.snapshot.to_dict(), sort_keys=True)

        forbidden = _ForbiddenTruth()
        for name in (
            "_episode_exogenous",
            "exogenous_data",
            "_exogenous_data",
            "episode_exogenous_data",
        ):
            setattr(physical, name, forbidden)
        physical.actual_truth = np.full(8, _SENTINEL)

        if family == "asu":
            physical._benchmark_prices = np.full_like(physical._benchmark_prices, _SENTINEL)
            physical._benchmark_demand = {
                product: np.full_like(values, _SENTINEL)
                for product, values in physical._benchmark_demand.items()
            }
            poisoned_profile = dict(physical.benchmark_config)
            poisoned_profile["price_profile"] = np.full_like(
                physical._benchmark_prices, _SENTINEL
            ).tolist()
            poisoned_profile["demand_profile"] = {
                product: np.full_like(values, _SENTINEL).tolist()
                for product, values in physical._benchmark_demand.items()
            }
            physical.benchmark_config = poisoned_profile
        else:
            physical.demand_array = np.full_like(physical.demand_array, _SENTINEL)
            physical.price_array = np.full_like(physical.price_array, _SENTINEL)
            physical._episode_demand_profile = np.full_like(
                physical._episode_demand_profile, _SENTINEL
            )
            physical._episode_price_profile = np.full_like(
                physical._episode_price_profile, _SENTINEL
            )
            physical.state["demand"] = np.full_like(physical.state["demand"], _SENTINEL)
            physical.state["electricity_price"] = np.full_like(
                physical.state["electricity_price"], _SENTINEL
            )

        second_action = np.asarray(agent.act(observation))
        second_result = _result(agent)
        np.testing.assert_allclose(second_action, first_action, rtol=0.0, atol=1e-7)
        assert second_result.objective_value == pytest.approx(first_objective, abs=1e-7)
        assert json.dumps(second_result.snapshot.to_dict(), sort_keys=True) == first_snapshot
        assert str(_SENTINEL) not in json.dumps(second_result.to_report(), sort_keys=True)
    finally:
        env.close()


@pytest.mark.parametrize("family", _FAMILIES)
def test_full_window_is_clipped_to_exact_remaining_process_horizon(family):
    _require_gurobi()
    env, observation = _make_env(family, forecast_horizon=3)
    try:
        physical = env.legacy_env
        idle = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
        for _ in range(int(physical.T) - 1):
            observation, _reward, terminated, _truncated, _info = env.step(idle)
            assert not terminated

        agent = make_process_forecast_optimization_agent(family, env)
        agent.act(observation)
        result = _result(agent)
        assert result.snapshot.time_index == int(physical.T) - 1
        assert result.snapshot.horizon == 1
        assert result.plan.shape[0] == 1
        assert len(result.snapshot.data["demand"]) == 1
        assert len(result.snapshot.data["prices"]) == 1
    finally:
        env.close()


def test_asu_bridge_rejects_legacy_wrapped_day_hour_world():
    fixture = Path(__file__).resolve().parents[1] / "fixtures" / "process" / "asu_tiny.json"
    env_type = _load("Production Scheduling in Air Separation Unit (ASUEnv)").ASUEnv
    env = env_type("ASU1", config_file=str(fixture), device="cpu")
    try:
        assert env._benchmark_mode is False
        with pytest.raises(ValueError, match="generated, period-indexed benchmark world"):
            make_process_forecast_optimization_agent("asu", env)
        # The legacy constructor can also be switched into a forecast flag
        # without acquiring the generated benchmark's non-wrapping clock.
        env._benchmark_mode = True
        with pytest.raises(ValueError, match="generated, period-indexed benchmark world"):
            make_process_forecast_optimization_agent("asu", env)
    finally:
        env.close()
