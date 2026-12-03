"""Causal forecast-boundary checks for the native network MILP adapters."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import pyomo.environ as pyo

from algorithms.optimization_agents.network_forecast_bridge import (
    _resource_namespace,
    make_network_forecast_optimization_agent,
)
from environments.config_generators.network import (
    generate_rtn_config,
    generate_stn_config,
    generate_supply_chain_config,
)
from environments.gymnasium_api import _load


_FAMILIES = ("rtn", "stn", "supply_chain")
_SENTINEL = 987654.0


def _require_gurobi():
    solver = pyo.SolverFactory("gurobi")
    if not solver.available(exception_flag=False):
        pytest.skip("Gurobi is not installed or licensed in this environment")


def _write_config(tmp_path, family: str, config: dict) -> str:
    path = tmp_path / f"{family}.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return str(path)


def _make_env(tmp_path, family: str, forecast_horizon: int):
    if family == "rtn":
        config = generate_rtn_config(
            "xxs", seed=71, forecast_mode="deterministic"
        )
        config["forecast"]["forecast_horizon"] = forecast_horizon
        config["forecast"]["known_steps"] = min(
            config["forecast"]["known_steps"], forecast_horizon
        )
        env = _load("Resource Task Network").RTNEnv(
            "rtn-forecast-bridge-test",
            config_file=_write_config(tmp_path, family, config),
            device="cpu",
        )
    elif family == "stn":
        config = generate_stn_config(
            "xxs", seed=71, forecast_mode="deterministic"
        )
        config["forecast"]["forecast_horizon"] = forecast_horizon
        config["forecast"]["known_steps"] = min(
            config["forecast"]["known_steps"], forecast_horizon
        )
        env = _load("State Task Network").STNEnv(
            "stn-forecast-bridge-test",
            config_file=_write_config(tmp_path, family, config),
            device="cpu",
        )
    elif family == "supply_chain":
        config = generate_supply_chain_config(
            "xxs", seed=71, forecast_mode="deterministic"
        )
        config["env_init_cfgs"]["lookahead_horizon"] = forecast_horizon
        config["env_init_cfgs"]["demand_parameters"]["forecast_known_steps"] = min(
            config["env_init_cfgs"]["demand_parameters"]["forecast_known_steps"],
            forecast_horizon,
        )
        env = _load("Multi-Echelon Supply Chain (InvMgmtEnv)").InvMgmtEnv(
            "supply-chain-forecast-bridge-test",
            config_file=_write_config(tmp_path, family, config),
            device="cpu",
        )
    else:
        raise AssertionError(family)
    observation, _info = env.reset(seed=9)
    return env, observation


def _result(agent):
    assert agent.last_result is not None
    assert agent.last_result.raw_result is agent.last_forecast_result
    return agent.last_result.raw_result


@pytest.mark.parametrize("family", _FAMILIES)
def test_xxs_one_period_forecast_rollout_matches_native_steps(tmp_path, family):
    """Three families x three native actions exercise all nine xxs decisions."""

    _require_gurobi()
    env, observation = _make_env(tmp_path, family, forecast_horizon=1)
    try:
        agent = make_network_forecast_optimization_agent(family, env)
        for step_index in range(3):
            action = np.asarray(agent.act(observation))
            result = _result(agent)

            assert result.solver_status.lower() == "ok"
            assert result.termination_condition.lower() == "optimal"
            assert result.snapshot.time_index == env.t
            assert result.snapshot.horizon == 1
            assert result.metrics["periods_solved"] == 1
            assert result.metrics["uses_forecasts"] is True
            assert result.metrics["uses_actual_future_timeseries"] is False
            assert result.upper_bound_certified is False
            assert result.metrics["universal_return_bound_certified"] is False

            transition = env.step(action)
            observation = transition[0]
            assert len(transition) == 5
            realized_return = float(env.reward) - float(env.cost)
            assert result.metrics["predicted_return"] == pytest.approx(
                realized_return, abs=1e-5
            )
            assert bool(transition[2]) is (step_index == 2)
            assert not bool(transition[3])
    finally:
        env.close()


@pytest.mark.parametrize("family", _FAMILIES)
@pytest.mark.parametrize("forecast_horizon", [1, 3])
def test_solver_model_is_clipped_to_exact_public_window(
    tmp_path, family, forecast_horizon
):
    _require_gurobi()
    env, observation = _make_env(tmp_path, family, forecast_horizon)
    try:
        agent = make_network_forecast_optimization_agent(family, env)
        agent.act(observation)
        result = _result(agent)
        expected_horizon = min(forecast_horizon, env.T - env.t)

        assert result.snapshot.horizon == expected_horizon
        assert result.metrics["forecast_horizon"] == expected_horizon
        if family == "supply_chain":
            assert all(
                len(series) == expected_horizon
                for series in result.snapshot.data["demand"].values()
            )
        else:
            assert all(
                len(series) == expected_horizon
                for series in result.snapshot.data["demand"].values()
            )
            assert all(
                len(series) == expected_horizon
                for series in result.snapshot.data["utility_prices"].values()
            )
        assert not hasattr(result.snapshot, "exogenous_data")
    finally:
        env.close()


@pytest.mark.parametrize("family", _FAMILIES)
def test_hidden_future_truth_cannot_change_callback_action(tmp_path, family):
    _require_gurobi()
    env, observation = _make_env(tmp_path, family, forecast_horizon=3)
    try:
        agent = make_network_forecast_optimization_agent(family, env)
        baseline_action = np.asarray(agent.act(observation)).copy()
        baseline_result = _result(agent)

        env.actual_truth = np.full(5, _SENTINEL)
        env.exogenous_data = SimpleNamespace(
            oracle_snapshot=lambda: pytest.fail("forecast bridge read oracle truth")
        )
        if family == "supply_chain":
            env.demand = {
                route: np.full(env.T, _SENTINEL)
                for route in env.retailer_routes
            }
        else:
            env.demand = {
                product: np.full(env.T, _SENTINEL)
                for product in env.products
            }
            env.utility_costs = {
                utility: {
                    str(period + 1): _SENTINEL for period in range(env.T)
                }
                for utility in env.utility_costs
            }

        changed_action = np.asarray(agent.act(observation))
        changed_result = _result(agent)
        np.testing.assert_array_equal(changed_action, baseline_action)
        assert changed_result.objective_value == pytest.approx(
            baseline_result.objective_value, abs=1e-8
        )
        assert str(_SENTINEL) not in json.dumps(changed_result.snapshot.to_dict())
        assert changed_result.metrics["uses_actual_future_timeseries"] is False
    finally:
        env.close()


def test_supply_chain_snapshot_uses_current_inventory_pipeline_and_history(tmp_path):
    _require_gurobi()
    env, _observation = _make_env(tmp_path, "supply_chain", forecast_horizon=3)
    try:
        route = next(
            route for route in env.reordering_routes if env.lead_times[route] == 1
        )
        route_index = env.reordering_routes.index(route)
        order = np.full(len(env.reordering_routes), -1.0, dtype=np.float32)
        order[route_index] = 1.0
        observation, _reward, _terminated, _truncated, _info = env.step(order)

        # This shipment arrived into the retailer's live stock at observation
        # clock one. The snapshot must not count it again as pending pipeline.
        assert env.I[env.t, route[1] - env.num_markets] > 0.0
        agent = make_network_forecast_optimization_agent("supply_chain", env)
        agent.act(observation)
        result = _result(agent)
        route_data = result.snapshot.data

        assert result.snapshot.time_index == 1
        assert route_data["initial_inventory"][route[1]] == pytest.approx(
            env.state["on_hand_inventory"][route[1]]
        )
        assert route_data["initial_pipeline"][route] == pytest.approx(
            sum(env.state["pipeline_inventory"][route])
        )
        assert route_data["historical_orders"][route] == pytest.approx(
            env.R[route][: env.t + 1]
        )
        assert route_data["initial_backlog"][env.retailer_routes[0]] == pytest.approx(
            env.state["backlog"][env.retailer_routes[0]]
        )
    finally:
        env.close()


@pytest.mark.parametrize("family", ["rtn", "stn"])
def test_resource_pending_and_forecast_offsets_follow_native_observation_layout(
    tmp_path, family
):
    env, _initial_observation = _make_env(tmp_path, family, forecast_horizon=3)
    try:
        product = env.products[0]
        equipment = env.equipments[0]
        env.delayed_production_queue[env.t + 1] = [
            (product, 0.25),
            (equipment, 0.5),
        ]
        observation = env._update_state()
        detached = _resource_namespace(env, observation)

        assert detached.intermediates == env.intermediates
        assert detached.T == min(env.T, env.t + env.forecast_horizon)
        assert detached.delayed_production_queue[env.t + 1] == [
            (product, pytest.approx(0.25)),
            (equipment, pytest.approx(0.5)),
        ]
        assert not hasattr(detached, "exogenous_data")
        pending_size = env.max_tau * len(env.pending_resources)
        demand_start = len(env.resources) + pending_size
        expected_demand = np.asarray(observation)[
            demand_start : demand_start + env.T * len(env.products)
        ].reshape(env.T, len(env.products))
        for index, name in enumerate(env.products):
            np.testing.assert_allclose(
                detached.demand[name][: env.forecast_horizon],
                expected_demand[: env.forecast_horizon, index],
            )
    finally:
        env.close()
