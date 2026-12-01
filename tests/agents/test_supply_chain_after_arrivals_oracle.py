"""Hand-checked supply-chain oracle cases for after-arrivals state snapshots."""

from __future__ import annotations

import json

import numpy as np
import pyomo.environ as pyo
import pytest
from pyomo.opt import TerminationCondition

from algorithms.milp_agents import SupplyChainMILPAgent
from algorithms.milp_agents.supply_chain_agent import _build_supply_model, _supply_data
from environments.gymnasium_api import _load


def _require_gurobi():
    solver = pyo.SolverFactory("gurobi")
    if not solver.available(exception_flag=False):
        pytest.skip("Gurobi is not installed in this test environment")


def _supply_env(
    tmp_path,
    *,
    horizon=2,
    retailer_inventory=1.0,
    distributor_inventory=1.0,
    retailer_holding=0.0,
    retailer_capacity=None,
    distributor_capacity=1.0,
    route_capacity=1.0,
    lead_time=1,
    demand_mean=1.0,
):
    config = {
        "env_init_cfgs": {
            "T": horizon,
            "lookahead_horizon": horizon,
            "num_markets": 1,
            "num_retailers": 1,
            "num_distributors": 1,
            "num_producers": 0,
            "num_raw_distributors": 0,
            "initial_inv": {"1": retailer_inventory, "2": distributor_inventory},
            "inventory_holding_cost": {"1": retailer_holding, "2": 0.0},
            "unit_price": {"(1,0)": 10.0, "(2,1)": 1.0},
            "material_holding_cost": {"(2,1)": 0.0},
            "lead_times": {"(2,1)": lead_time},
            "operating_cost": {},
            "production_yield": {},
            "unfulfilled_utility_penalty": {"(1,0)": 2.0},
            "demand_parameters": {"mean": demand_mean, "std": 0.0, "p": 0.7, "seed": 17},
            "inv_capacity": {
                "1": (
                    max(2.0, retailer_inventory)
                    if retailer_capacity is None
                    else retailer_capacity
                ),
                "2": distributor_capacity,
            },
            "reordering_route_capacity": {"(2,1)": route_capacity},
            "j_in": {"1": [2], "2": []},
            "j_out": {"0": [1], "1": [0], "2": [1]},
        }
    }
    config_path = tmp_path / "supply-after-arrivals.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    env_type = _load("Multi-Echelon Supply Chain (InvMgmtEnv)").InvMgmtEnv
    env = env_type("supply-after-arrivals-oracle", config_file=str(config_path), device="cpu")
    env.reset(seed=12)
    return env


def _replay(env, plan):
    reward = cost = 0.0
    for action in plan:
        env.step(np.asarray(action, dtype=np.float32))
        reward += float(env.reward)
        cost += float(env.cost)
    return reward, cost


def test_supply_chain_zero_safety_cost_hand_solution_replays(tmp_path):
    _require_gurobi()
    env = _supply_env(tmp_path, horizon=2)
    try:
        result = SupplyChainMILPAgent(env).solve()

        # One retailer unit serves period one. The one available distributor
        # unit is ordered in period one and arrives for period two: two sales
        # at 10 each, with zero operating/safety cost.
        assert result.objective_value == pytest.approx(20.0, abs=1e-6)
        assert result.plan[0, 0] == pytest.approx(1.0, abs=1e-6)
        replay_reward, replay_cost = _replay(env, result.plan)
        assert replay_reward == pytest.approx(20.0, abs=1e-6)
        assert replay_reward == pytest.approx(result.objective_value, abs=1e-6)
        assert replay_cost == pytest.approx(0.0, abs=1e-8)
    finally:
        env.close()


def test_supply_chain_mid_episode_due_shipment_is_in_inventory_once(tmp_path):
    _require_gurobi()
    env = _supply_env(tmp_path, horizon=3)
    try:
        # This lead-one shipment is due at the next action boundary. The live
        # state has already absorbed it into retailer inventory.
        env.step(np.asarray([1.0], dtype=np.float32))
        result = SupplyChainMILPAgent(env).solve()

        assert result.snapshot.time_index == 1
        assert result.snapshot.data["initial_inventory"][1] == pytest.approx(1.0)
        assert result.snapshot.data["initial_pipeline"][(2, 1)] == pytest.approx(0.0)
        assert result.objective_value == pytest.approx(10.0, abs=1e-6)
        replay_reward, replay_cost = _replay(env, result.plan)
        assert replay_reward == pytest.approx(10.0, abs=1e-6)
        assert replay_reward == pytest.approx(result.objective_value, abs=1e-6)
        assert replay_cost == pytest.approx(0.0, abs=1e-8)
    finally:
        env.close()


def test_supply_chain_zero_lead_order_can_serve_same_period_demand(tmp_path):
    _require_gurobi()
    env = _supply_env(
        tmp_path,
        horizon=1,
        retailer_inventory=0.0,
        distributor_inventory=1.0,
        lead_time=0,
    )
    try:
        result = SupplyChainMILPAgent(env).solve()

        assert result.objective_value == pytest.approx(10.0, abs=1e-6)
        assert result.plan[0, 0] == pytest.approx(1.0, abs=1e-6)
        replay_reward, replay_cost = _replay(env, result.plan)
        assert replay_reward == pytest.approx(10.0, abs=1e-6)
        assert replay_reward == pytest.approx(result.objective_value, abs=1e-6)
        assert replay_cost == pytest.approx(0.0, abs=1e-8)
    finally:
        env.close()


def test_supply_chain_zero_lead_sales_can_clear_stock_above_capacity(tmp_path):
    _require_gurobi()
    env = _supply_env(
        tmp_path,
        horizon=1,
        retailer_inventory=0.0,
        distributor_inventory=2.0,
        retailer_capacity=1.0,
        distributor_capacity=2.0,
        route_capacity=2.0,
        lead_time=0,
        demand_mean=2.0,
    )
    try:
        result = SupplyChainMILPAgent(env).solve()

        # Two zero-lead units arrive and sell in the same period. The
        # intermediate available quantity is two, but operating end stock is
        # zero against retailer capacity one, so the native zero-safety action
        # remains feasible.
        assert result.objective_value == pytest.approx(20.0, abs=1e-6)
        assert result.plan[0, 0] == pytest.approx(1.0, abs=1e-6)
        replay_reward, replay_cost = _replay(env, result.plan)
        assert replay_reward == pytest.approx(20.0, abs=1e-6)
        assert replay_reward == pytest.approx(result.objective_value, abs=1e-6)
        assert replay_cost == pytest.approx(0.0, abs=1e-8)
    finally:
        env.close()


def test_supply_chain_holding_uses_end_of_period_stock(tmp_path):
    _require_gurobi()
    env = _supply_env(
        tmp_path,
        horizon=2,
        retailer_inventory=2.0,
        distributor_inventory=0.0,
        retailer_holding=1.0,
    )
    try:
        result = SupplyChainMILPAgent(env).solve()

        # Post-sale retailer balances are one unit after period one and zero
        # after period two, so the total holding charge is exactly one.
        assert result.metrics["inventory_holding_cost"] == pytest.approx(1.0, abs=1e-6)
        assert result.objective_value == pytest.approx(19.0, abs=1e-6)
        replay_reward, replay_cost = _replay(env, result.plan)
        assert replay_reward == pytest.approx(19.0, abs=1e-6)
        assert replay_reward == pytest.approx(result.objective_value, abs=1e-6)
        assert replay_cost == pytest.approx(0.0, abs=1e-8)
    finally:
        env.close()


def test_supply_chain_terminal_after_arrival_obeys_inventory_capacity(tmp_path):
    _require_gurobi()
    env = _supply_env(
        tmp_path,
        horizon=2,
        retailer_inventory=1.0,
        distributor_inventory=1.0,
        retailer_capacity=1.0,
        lead_time=2,
        demand_mean=0.0,
    )
    try:
        # Leave a historical shipment due exactly at T+1. It does not overflow
        # during the last operating period, but terminal after-arrivals would
        # raise retailer stock from one to two against capacity one.
        env.step(np.asarray([1.0], dtype=np.float32))
        _snapshot, data = _supply_data(env)
        model = _build_supply_model(data)
        solver = pyo.SolverFactory("gurobi")
        solver.options["DualReductions"] = 0
        result = solver.solve(model)

        assert result.solver.termination_condition == TerminationCondition.infeasible
    finally:
        env.close()
