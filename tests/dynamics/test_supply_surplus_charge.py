"""Supply-chain terminal write-off, numerical boundaries, and planning cases."""

from __future__ import annotations

import json
from copy import deepcopy

import numpy as np
import pytest
import torch
import pyomo.environ as pyo

from algorithms.milp_agents.supply_chain_agent import (
    _build_supply_model,
    _score_supply_plan,
    _supply_data,
    _supply_objective_tolerance,
)
from algorithms.optimization_agents.network_forecast_bridge import _supply_namespace
from environments.config_generators.network import generate_supply_chain_config
from environments.config_generators.supply_planning import make_supply_planning_config
from environments.gymnasium_api import _load
from environments.batched_native import make_batched_from_native


SUPPLY_DIRECTORY = "Multi-Echelon Supply Chain (InvMgmtEnv)"


def _make_env(
    tmp_path,
    *,
    horizon=4,
    lead_time=1,
    initial_retailer=0.0,
    initial_distributor=10.0,
    surplus_charge=None,
    demand_profile=None,
):
    module = _load(SUPPLY_DIRECTORY)
    route = (2, 1)
    route_key = f"({route[0]},{route[1]})"
    parameters = {"mean": 0.0, "std": 0.0, "seed": 3}
    if demand_profile is not None:
        parameters["profile"] = list(demand_profile)
    config = {
        "env_init_cfgs": {
            "T": horizon,
            "lookahead_horizon": min(3, horizon),
            "num_markets": 1,
            "num_retailers": 1,
            "num_distributors": 1,
            "num_producers": 0,
            "num_raw_distributors": 0,
            "initial_inv": {"1": initial_retailer, "2": initial_distributor},
            "inventory_holding_cost": {"1": 0.2, "2": 0.1},
            "unit_price": {"(1,0)": 10.0, route_key: 2.0},
            "material_holding_cost": {route_key: 0.5},
            "lead_times": {route_key: lead_time},
            "operating_cost": {},
            "production_yield": {},
            "unfulfilled_utility_penalty": {"(1,0)": 7.0},
            "demand_parameters": parameters,
            "inv_capacity": {"1": 100.0, "2": 100.0},
            "reordering_route_capacity": {route_key: 10.0},
            "j_in": {"1": [2], "2": []},
            "j_out": {"1": [0], "2": [1]},
        }
    }
    if surplus_charge is not None:
        config["surplus_charge"] = surplus_charge
    path = tmp_path / "supply_chain_config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    env = module.InvMgmtEnv(
        "SupplyChain-v0", config_file=str(path), device="cpu"
    )
    env.reset(seed=0)
    return env, route


def _set_single_route_model_values(model, data, quantity_plan):
    """Populate a feasible no-demand trajectory for the one-route fixtures."""

    route = data["routes"][0]
    route_index = data["route_index"][route]
    lead_time = data["lead_times"][route]
    inventory = dict(data["initial_inventory"])
    pipeline = float(data["initial_pipeline"][route])
    start = data["start_period"]
    final = data["episode_horizon"]

    for period in range(start, final + 1):
        offset = period - start
        order = float(quantity_plan[offset, route_index])
        order_period = period - lead_time
        arrival = (
            float(quantity_plan[order_period - start, route_index])
            if start <= order_period <= final
            else 0.0
        )
        model.Order[route_index, period].set_value(order)
        model.OrderActive[route_index, period].set_value(int(order > 1e-3))
        pipeline = pipeline - arrival + order
        model.Pipeline[route_index, period].set_value(pipeline)

        for node_index, node in enumerate(data["main_nodes"]):
            inflow = arrival if route[1] == node else 0.0
            outflow = order if route[0] == node else 0.0
            inventory[node] += inflow - outflow
            model.Inventory[node_index, period].set_value(inventory[node])
        for retail_index in range(len(data["retail_routes"])):
            model.Sales[retail_index, period].set_value(0.0)
            model.Backlog[retail_index, period].set_value(0.0)
            model.SalesBranch[retail_index, period].set_value(0)


@pytest.mark.parametrize(
    ("charge", "expected"),
    [(None, 0.0), (0.0, 0.0)],
)
def test_surplus_charge_is_optional_and_defaults_to_zero(tmp_path, charge, expected):
    env, route = _make_env(
        tmp_path, horizon=1, initial_distributor=0.0, surplus_charge=charge,
        demand_profile=[0.0],
    )
    try:
        assert env.surplus_charge == pytest.approx(expected)
        _obs, _reward, _terminated, _truncated, info = env.step({route: 0.0})
        assert info["unmet_demand"] == pytest.approx(0.0)
        assert info["surplus_charge"] == pytest.approx(0.0)
    finally:
        env.close()


@pytest.mark.parametrize("charge", [-0.1, float("inf"), float("nan"), True, "bad"])
def test_surplus_charge_rejects_invalid_top_level_values(tmp_path, charge):
    with pytest.raises(ValueError, match="surplus_charge"):
        _make_env(
            tmp_path, horizon=1, surplus_charge=charge, demand_profile=[0.0]
        )


def test_terminal_writeoff_charges_on_hand_and_pipeline_after_holding(tmp_path):
    env, route = _make_env(
        tmp_path,
        horizon=2,
        lead_time=2,
        initial_distributor=10.0,
        surplus_charge=0.25,
        demand_profile=[0.0, 0.0],
    )
    try:
        _obs, first_reward, _done, _truncated, first_info = env.step({route: 4.0})
        assert float(first_reward) == pytest.approx(-2.6)
        assert first_info["surplus_charge"] == pytest.approx(0.0)

        _obs, terminal_reward, done, _truncated, info = env.step({route: 2.0})

        assert bool(done.item())
        terminal_stock = sum(env.state["on_hand_inventory"].values()) + sum(
            sum(slots) for slots in env.state["pipeline_inventory"].values()
        )
        assert terminal_stock == pytest.approx(10.0)
        assert env.state["pipeline_inventory"][route] == pytest.approx([2.0, 0.0])
        assert info["surplus_charge"] == pytest.approx(2.5)
        assert float(terminal_reward) == pytest.approx(-5.9)
    finally:
        env.close()


def test_unmet_demand_does_not_count_entering_backlog_twice(tmp_path):
    env, route = _make_env(
        tmp_path,
        horizon=3,
        lead_time=1,
        initial_retailer=0.0,
        initial_distributor=10.0,
        demand_profile=[5.0, 3.0, 0.0],
    )
    try:
        _obs, _reward, _done, _truncated, first_info = env.step({route: 4.0})
        assert first_info["unmet_demand"] == pytest.approx(5.0)
        assert env.state["backlog"][(1, 0)] == pytest.approx(5.0)

        _obs, _reward, _done, _truncated, second_info = env.step({route: 0.0})
        assert env.state["sales"][(1, 0)] == pytest.approx(4.0)
        assert env.state["backlog"][(1, 0)] == pytest.approx(4.0)
        assert second_info["unmet_demand"] == pytest.approx(3.0)
    finally:
        env.close()


def test_native_and_batched_clip_only_tiny_negative_stock_before_cost(tmp_path):
    env, _route = _make_env(
        tmp_path,
        horizon=2,
        lead_time=1,
        initial_distributor=0.5,
        demand_profile=[0.0, 0.0],
    )
    batched = None
    try:
        batched = make_batched_from_native(
            env,
            family="supply_chain",
            num_envs=1,
            device="cpu",
            preserve_native_forecasts=False,
        )
        action = np.asarray([-0.9], dtype=np.float32)
        _obs, native_reward, _done, _truncated, _info = env.step(action)
        _obs, batch_reward, _done, _truncated, batch_info = batched.step(
            torch.as_tensor(action[None, :])
        )

        distributor_index = env.main_nodes.index(2)
        assert env._operating_end_inventory[1, distributor_index] == 0.0
        assert env.I[1, distributor_index] == 0.0
        assert env.cost == pytest.approx(0.0)
        assert float(native_reward) == pytest.approx(-0.25, abs=1e-7)
        assert float(batch_reward[0]) == pytest.approx(float(native_reward), abs=1e-7)
        assert float(batch_info["cost"][0]) == pytest.approx(0.0)
    finally:
        if batched is not None:
            batched.close()
        env.close()


def test_oracle_score_and_model_charge_only_at_true_episode_end(tmp_path):
    env, _route = _make_env(
        tmp_path,
        horizon=2,
        lead_time=2,
        initial_distributor=10.0,
        surplus_charge=0.25,
        demand_profile=[0.0, 0.0],
    )
    try:
        _snapshot, full_data = _supply_data(env)
        full_plan = np.asarray([[0.0], [2.0]])
        full_model = _build_supply_model(full_data)
        _set_single_route_model_values(full_model, full_data, full_plan)
        full_score, full_metrics = _score_supply_plan(full_data, full_plan)
        assert full_metrics["terminal_surplus_charge"] == pytest.approx(2.5)
        assert pyo.value(full_model.obj) == pytest.approx(full_score, abs=1e-8)

        env.lookahead_horizon = 1
        rolling_view = _supply_namespace(env)
        assert rolling_view.T == 1
        assert rolling_view.episode_horizon == env.T
        _snapshot, rolling_data = _supply_data(rolling_view)
        rolling_plan = np.asarray([[2.0]])
        rolling_model = _build_supply_model(rolling_data)
        _set_single_route_model_values(rolling_model, rolling_data, rolling_plan)
        rolling_score, rolling_metrics = _score_supply_plan(
            rolling_data, rolling_plan
        )
        assert rolling_metrics["terminal_surplus_charge"] == pytest.approx(0.0)
        assert pyo.value(rolling_model.obj) == pytest.approx(rolling_score, abs=1e-8)
    finally:
        env.close()


def test_recorded_solver_replay_difference_is_within_scale_aware_tolerance():
    model_value = 104.09834650970092
    replay_value = 104.09832559993376
    tolerance = _supply_objective_tolerance(model_value, replay_value, 104.1)
    assert abs(model_value - replay_value) <= tolerance
    assert tolerance < 1e-3


@pytest.mark.parametrize(
    ("forecast_mode", "expected_known_steps"),
    [("unbiased", 1), ("deterministic", 1)],
)
def test_medium_planning_transform_preserves_forecast_mode_and_varies_seed(
    forecast_mode, expected_known_steps
):
    base = generate_supply_chain_config(
        "m", seed=51, forecast_mode=forecast_mode
    )
    untouched = deepcopy(base)
    case = make_supply_planning_config(base, "staged_peaks")
    another_seed = make_supply_planning_config(
        generate_supply_chain_config("m", seed=52, forecast_mode=forecast_mode),
        "staged_peaks",
    )
    parameters = case["env_init_cfgs"]["demand_parameters"]

    assert base == untouched
    assert parameters["forecast_mode"] == forecast_mode
    assert parameters["forecast_known_steps"] == expected_known_steps
    assert len(parameters["profile"]) == case["env_init_cfgs"]["T"] == 12
    assert sum(value > 0 for value in parameters["profile"]) == 2
    assert parameters["profile"][4] != parameters["profile"][8]
    assert parameters["profile"] != another_seed["env_init_cfgs"]["demand_parameters"]["profile"]
    assert case["env_init_cfgs"]["initial_inv"] != another_seed["env_init_cfgs"]["initial_inv"]


def test_late_shift_planning_profile_uses_later_intermittent_peaks():
    base = generate_supply_chain_config("m", seed=71)
    config = make_supply_planning_config(base, "late_shift")
    profile = config["env_init_cfgs"]["demand_parameters"]["profile"]
    assert [index for index, value in enumerate(profile) if value > 0] == [6, 10]
