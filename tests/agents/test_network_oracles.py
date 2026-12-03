"""Small native-simulator checks for the RTN, STN, and Supply Chain oracles."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pyomo.environ as pyo
import pytest
from pyomo.opt import SolverStatus, TerminationCondition

from algorithms.milp_agents import (
    RTNMILPAgent,
    STNMILPAgent,
    SupplyChainMILPAgent,
    UnsupportedMILPOracleError,
)
from environments.config_generators.network import generate_rtn_config, generate_stn_config
from environments.gymnasium_api import _load


def _require_gurobi():
    solver = pyo.SolverFactory("gurobi")
    if not solver.available(exception_flag=False):
        pytest.skip("Gurobi is not installed in this test environment")


def _write_config(tmp_path, filename: str, config: dict) -> str:
    path = tmp_path / filename
    path.write_text(json.dumps(config), encoding="utf-8")
    return str(path)


def _process_env(tmp_path, family: str):
    if family == "rtn":
        config = generate_rtn_config("xxs", seed=71, forecast_mode="biased", forecast_bias=500.0)
        for task in config["tasks"].values():
            task["Vmin"] = 0.5
        directory, class_name, agent_type = "Resource Task Network", "RTNEnv", RTNMILPAgent
    else:
        config = generate_stn_config("xxs", seed=71, forecast_mode="biased", forecast_bias=500.0)
        for task in config["tasks"].values():
            for equipment in task["Vmin"]:
                task["Vmin"][equipment] = 0.5
        directory, class_name, agent_type = "State Task Network", "STNEnv", STNMILPAgent
    env_type = getattr(_load(directory), class_name)
    env = env_type(f"{family}-oracle-test", config_file=_write_config(tmp_path, f"{family}.json", config), device="cpu")
    env.reset(seed=9)
    return env, agent_type


def _supply_tiny_config() -> dict:
    """Three periods, one retailer, and one unit of upstream stock."""

    return {
        "env_init_cfgs": {
            "T": 3,
            "lookahead_horizon": 3,
            "num_markets": 1,
            "num_retailers": 1,
            "num_distributors": 1,
            "num_producers": 0,
            "num_raw_distributors": 0,
            "initial_inv": {"1": 1.0, "2": 1.0},
            "inventory_holding_cost": {"1": 0.0, "2": 0.0},
            "unit_price": {"(1,0)": 10.0, "(2,1)": 1.0},
            "material_holding_cost": {"(2,1)": 0.0},
            "lead_times": {"(2,1)": 1},
            "operating_cost": {},
            "production_yield": {},
            "unfulfilled_utility_penalty": {"(1,0)": 2.0},
            "demand_parameters": {"mean": 1.0, "std": 0.0, "p": 0.7, "seed": 17},
            "inv_capacity": {"1": 1.0, "2": 1.0},
            "reordering_route_capacity": {"(2,1)": 1.0},
            "j_in": {"1": [2], "2": []},
            "j_out": {"0": [1], "1": [0], "2": [1]},
        }
    }


def _supply_env(tmp_path):
    env_type = _load("Multi-Echelon Supply Chain (InvMgmtEnv)").InvMgmtEnv
    env = env_type(
        "supply-chain-oracle-test",
        config_file=_write_config(tmp_path, "supply.json", _supply_tiny_config()),
        device="cpu",
    )
    env.reset(seed=12)
    return env


def _stn_analytic_env(tmp_path):
    config = {
        "reactants": {},
        "intermediates": {
            "buffer": {"X0": 1.0, "Xmin": 0.0, "Xmax": 1.0, "inventory_cost": 0.0}
        },
        "products": {"product": {"X0": 0.0, "Xmin": 0.0, "Xmax": 2.0, "cost": 10.0}},
        "equipments": {"equipment": {"X0": 1.0, "Xmin": 0.0, "Xmax": 1.0}},
        "tasks": {
            "make": {
                "Vmin": {"equipment": 0.5},
                "Vmax": {"equipment": 1.0},
                "n_raw": 0,
                "raws": {},
                "raw_dist": {},
                "n_prod": 1,
                "prods": {"0": "product"},
                "prod_dist": {"product": 1.0},
                "n_int_react": 1,
                "int_react": {"0": "buffer"},
                "int_react_dist": {"buffer": 1.0},
                "n_int_prod": 0,
                "int_prod": {},
                "int_prod_dist": {},
                "n_equipment": 1,
                "equipments": {"0": "equipment"},
                "n_utility": 1,
                "utilities": {"power": 0.5},
                "p": {"product": 1},
            }
        },
        "demand": {"product": {"1": 0.0, "2": -1.0}},
        "utility_costs": {"power": {"1": 2.0, "2": 2.0}},
        "forecast": {"mode": "deterministic", "forecast_horizon": 2},
    }
    env_type = _load("State Task Network").STNEnv
    env = env_type(
        "stn-analytic-test",
        config_file=_write_config(tmp_path, "stn-analytic.json", config),
        device="cpu",
    )
    env.reset(seed=8)
    return env


def _solve_without_transitions(agent):
    env = agent.env
    reset, step = env.reset, env.step

    def forbidden(*_args, **_kwargs):
        raise AssertionError("an offline oracle must not reset or step its simulator")

    env.reset = forbidden
    env.step = forbidden
    try:
        return agent.solve()
    finally:
        env.reset, env.step = reset, step


@pytest.mark.parametrize("family", ["rtn", "stn"])
def test_resource_network_positive_minima_use_frozen_truth_and_replay(tmp_path, family):
    _require_gurobi()
    env, agent_type = _process_env(tmp_path, family)
    try:
        truth = env.exogenous_data.oracle_snapshot()
        demand_columns = env.exogenous_series_layout["demand"]
        utility_columns = env.exogenous_series_layout["utility_prices"]
        expected_demand = {
            product: truth["demand"][:, index].tolist()
            for index, product in enumerate(demand_columns)
        }
        expected_prices = {
            utility: truth["utility_prices"][:, index].tolist()
            for index, utility in enumerate(utility_columns)
        }
        # Advance once so the solve starts from a live intermediate state with
        # delayed output/equipment returns still pending.
        first_action = np.full(env.action_space.shape, -1.0, dtype=np.float32)
        env.step(first_action)
        current_period = int(env.t)
        # Poison visible forecast caches and mutable price configuration. The
        # native reward and oracle must continue to use the reset-time truth.
        env._forecast_cache = {env.t: {product: np.full(env.T, -999.0) for product in env.products}}
        env._utility_forecast_cache = {
            env.t: {utility: np.full(env.T, 999.0) for utility in utility_columns}
        }
        env.utility_costs = {
            utility: {str(period + 1): 1e6 for period in range(env.T)}
            for utility in utility_columns
        }
        result = _solve_without_transitions(agent_type(env))

        assert result.snapshot.data["demand"] == {
            product: values[current_period:] for product, values in expected_demand.items()
        }
        assert result.snapshot.data["utility_prices"] == {
            utility: values[current_period:] for utility, values in expected_prices.items()
        }
        minima = np.asarray(result.snapshot.data["min_batch"], dtype=float)
        maxima = np.asarray(result.snapshot.data["max_batch"], dtype=float)
        assert np.any(maxima > 0)
        assert np.all(minima[maxima > 0] >= 0.5)
        assert result.objective_metric == "penalized_return"
        assert result.safety_budget is None
        assert result.metrics["predicted_return_independently_scored"] is True

        episode_reward = episode_cost = 0.0
        for action in result.plan:
            env.step(action)
            episode_reward += float(env.reward)
            episode_cost += float(env.cost)
        assert episode_reward == pytest.approx(result.metrics["predicted_reward"], abs=1e-5)
        assert episode_reward - episode_cost == pytest.approx(result.objective_value, abs=1e-5)
    finally:
        env.close()


def test_stn_hand_calculated_positive_minimum_optimum(tmp_path):
    _require_gurobi()
    env = _stn_analytic_env(tmp_path)
    try:
        result = _solve_without_transitions(STNMILPAgent(env))
        # Period one processes one batch: utility cost is 0.5*2=1. The
        # product arrives in period two and earns 10. With raw stock exhausted,
        # the positive Vmin request in period two is rejected and incurs one
        # sanitizer-cost unit. Thus reward=9, cost=1, and native return=8.
        assert result.objective_value == pytest.approx(8.0, abs=1e-6)
        assert result.metrics["predicted_reward"] == pytest.approx(9.0, abs=1e-6)
        assert result.metrics["predicted_cost"] == pytest.approx(1.0, abs=1e-6)
        assert result.objective_metric == "penalized_return"
        assert result.plan[:, 0] == pytest.approx([1.0, -1.0], abs=1e-6)

        reward = cost = 0.0
        for action in result.plan:
            env.step(action)
            reward += float(env.reward)
            cost += float(env.cost)
        assert reward == pytest.approx(9.0, abs=1e-6)
        assert cost == pytest.approx(1.0, abs=1e-6)
        assert reward - cost == pytest.approx(result.objective_value, abs=1e-6)
    finally:
        env.close()


def test_supply_chain_hand_enumerable_optimum_and_native_replay(tmp_path):
    _require_gurobi()
    env = _supply_env(tmp_path)
    try:
        env.state["demand_window"][(1, 0)] = [999.0] * env.lookahead_horizon
        agent = SupplyChainMILPAgent(env)
        result = _solve_without_transitions(agent)
        assert result.snapshot.data["demand"][(1, 0)] == pytest.approx([1.0, 1.0, 1.0])
        assert "demand_window" not in result.snapshot.data
        assert result.objective_metric == "operating_reward"
        assert result.safety_budget == 0.0
        assert result.objective_value == pytest.approx(20.0, abs=1e-6)
        assert result.plan[:, 0] == pytest.approx([1.0, -1.0, -1.0], abs=1e-6)

        # With only one upstream unit, a nonzero first-period order q is the
        # sole useful decision. Native accounting gives 8 + 12q for q in
        # [1e-3, 1], versus 8 for idle, so q=1 is the global optimum.
        enumerated_values = [8.0] + [8.0 + 12.0 * q for q in (0.0011, 0.1, 0.5, 0.9, 1.0)]
        assert result.objective_value >= max(enumerated_values) - 1e-6

        episode_reward = episode_cost = 0.0
        for action in result.plan:
            env.step(action)
            episode_reward += float(env.reward)
            episode_cost += float(env.cost)
        assert episode_reward == pytest.approx(result.objective_value, abs=1e-6)
        assert episode_cost == pytest.approx(0.0, abs=1e-8)
    finally:
        env.close()


def test_supply_chain_resolves_from_live_pipeline_and_remaining_truth(tmp_path):
    _require_gurobi()
    env = _supply_env(tmp_path)
    try:
        # The lead-one shipment due at the next action period is already
        # absorbed into live retailer inventory, so it must not remain in the
        # snapshot pipeline or be added to that inventory a second time.
        env.step(np.asarray([1.0], dtype=np.float32))
        agent = SupplyChainMILPAgent(env)
        result = _solve_without_transitions(agent)
        assert result.snapshot.time_index == 1
        assert result.snapshot.horizon == 2
        assert result.snapshot.data["initial_inventory"][1] == pytest.approx(1.0)
        assert result.snapshot.data["initial_pipeline"][(2, 1)] == pytest.approx(0.0)
        assert result.snapshot.data["demand"][(1, 0)] == pytest.approx([1.0, 1.0])
        assert result.objective_value == pytest.approx(10.0, abs=1e-6)

        reward = cost = 0.0
        for action in result.plan:
            env.step(action)
            reward += float(env.reward)
            cost += float(env.cost)
        assert reward == pytest.approx(result.objective_value, abs=1e-6)
        assert cost == pytest.approx(0.0, abs=1e-8)
    finally:
        env.close()


def test_supply_chain_rejects_solver_without_optimality_proof(tmp_path):
    class FailedSolver:
        def available(self, exception_flag=False):
            return True

        def solve(self, _model, tee=False):
            return SimpleNamespace(
                solver=SimpleNamespace(
                    status=SolverStatus.aborted,
                    termination_condition=TerminationCondition.maxTimeLimit,
                )
            )

    env = _supply_env(tmp_path)
    try:
        with pytest.raises(RuntimeError, match="did not prove global optimality"):
            SupplyChainMILPAgent(env, solver=FailedSolver()).solve()
    finally:
        env.close()
