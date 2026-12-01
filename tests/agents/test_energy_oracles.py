"""Solver-backed, real-world checks for the full-information energy oracles."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pyomo.environ as pyo
import pytest

from algorithms.milp_agents import (
    GTEPMILPAgent,
    GridStorageMILPAgent,
    UnitCommitmentMILPAgent,
    UnsupportedMILPOracleError,
)
from environments.gymnasium_api import _load


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "energy"


def _require_gurobi():
    solver = pyo.SolverFactory("gurobi")
    if not solver.available(exception_flag=False):
        pytest.skip("Gurobi is not available in this environment")


def _gtep_env(tmp_path, *, seed=17):
    source = json.loads((FIXTURES / "gtep_three_period.json").read_text(encoding="utf-8"))
    source["env_init_cfgs"]["window_len"] = 3
    config_path = tmp_path / "gtep-three-period.json"
    config_path.write_text(json.dumps(source), encoding="utf-8")
    env_type = _load("Generation and Transmission Expansion Planning(GTEPEnv)").Generator_transmission_expansion_env
    env = env_type("gtep-oracle-test", config_file=str(config_path), device="cpu")
    env.reset(seed=seed)
    return env


def _grid_env(tmp_path, *, coefficient_count=2, seed=17):
    source = json.loads((FIXTURES / "grid_three_period.json").read_text(encoding="utf-8"))
    cfg = source["env_init_cfgs"]
    cfg["DemandForecastHorizon"] = 3
    cfg["LowerBatteryChargeRate"] = {"1": 0.0}
    cfg["UpperBatteryChargeRate"] = {"1": 0.0}
    cfg["LowerBatteryDischargeRate"] = {"1": 0.0}
    cfg["UpperBatteryDischargeRate"] = {"1": 0.0}
    cfg["PolynomialDegree"] = coefficient_count
    if coefficient_count == 2:
        # The native field is a coefficient count: index 1 is the linear term.
        cfg["GeneratorCost"] = {"(1,0)": 0.0, "(1,1)": 1.0}
    elif coefficient_count == 3:
        cfg["GeneratorCost"] = {
            "(1,0)": 0.0,
            "(1,1)": 1.0,
            "(1,2)": 0.1,
        }
    config_path = tmp_path / f"grid-three-period-{coefficient_count}.json"
    config_path.write_text(json.dumps(source), encoding="utf-8")
    env_type = _load("Grid Integrated Energy Storage (GridStorageEnv)").BatteryOperationEnv
    env = env_type("Battery-v0", config_file=str(config_path), device="cpu", seed=seed)
    env.reset(seed=seed)
    return env


def _uc_env(*, seed=17, normal_truth=False):
    env_type = _load("UnitCommitment").UnitCommitmentMasterEnv
    demand = np.array([[5.0], [5.0], [5.0]], dtype=np.float64)
    env = env_type(
        "UC-v0",
        T=3,
        num_gen=1,
        num_bus=1,
        num_line=0,
        gen_bus={0: 0},
        bus_gen={0: [0]},
        line_bus={},
        B=np.array([], dtype=np.float64),
        F_max=np.array([], dtype=np.float64),
        F_min=np.array([], dtype=np.float64),
        Pi_max=np.array([0.0]),
        Pi_min=np.array([0.0]),
        pi0=np.array([0.0]),
        loc=np.array([5.0]),
        scale=np.array([1.0 if normal_truth else 0.0]),
        deterministic_demand=demand,
        model_type="normal" if normal_truth else "deterministic",
        forecast_length=3,
        forecast_mode="deterministic",
        forecast_known_steps=3,
        forecast_noise_std=0.0,
        forecast_bias=0.0,
        P_max=np.array([10.0]),
        P_min=np.array([0.0]),
        a=np.array([0.0]),
        b=np.array([2.0]),
        c=np.array([0.0]),
        UT=np.array([1]),
        DT=np.array([1]),
        RU=np.array([10.0]),
        RD=np.array([10.0]),
        SU=np.array([10.0]),
        SD=np.array([10.0]),
        hot_cost=np.array([0.0]),
        cold_cost=np.array([0.0]),
        cold_hrs=np.array([0]),
        C_SD=np.array([0.0]),
        C_LS=100.0,
        C_RP=0.0,
        R=0.0,
        scale_action=False,
        no_change_before_0=True,
        u0_seq={0: np.zeros(2)},
        u0_prev=np.array([0.0]),
        u0=np.array([0.0]),
        p0_prev=np.array([0.0]),
        p0=np.array([0.0]),
        production_price_profile=np.array([1.0, 2.0, 1.0]),
        seed=seed,
    )
    return env


def _rollout(env, plan):
    rewards, costs = [], []
    for action in plan:
        env.step(np.asarray(action, dtype=np.float32))
        rewards.append(float(env.reward))
        costs.append(float(env.cost))
    return float(sum(rewards)), float(sum(costs))


def test_gtep_three_period_oracle_matches_bruteforce_and_real_rollout(tmp_path):
    _require_gurobi()
    env = _gtep_env(tmp_path)
    agent = GTEPMILPAgent(env)
    result = agent.solve()

    # Enumerate every feasible three-period integer build schedule. Demand is
    # 11, 22, 33; one generator adds 10 units and costs 3 to install.
    enumerated_costs = []
    for additions in itertools.product(range(4), repeat=3):
        cumulative = np.cumsum(additions)
        if np.any(cumulative > 3):
            continue
        cost = 3.0 * sum(additions)
        for demand, installed in zip((11.0, 22.0, 33.0), cumulative):
            shortage = max(demand - 10.0 * installed, 0.0)
            if shortage > 0:
                cost += 10.0 * shortage**2 + 10.0
        enumerated_costs.append(cost)

    assert result.snapshot.horizon == 3
    assert result.objective_value == pytest.approx(min(enumerated_costs))
    assert result.objective_value == pytest.approx(109.0)
    assert result.metrics["predicted_reward"] == pytest.approx(-9.0)
    assert result.metrics["predicted_cost"] == pytest.approx(100.0)
    assert result.objective_metric == "penalized_cost"
    assert result.safety_budget is None
    assert result.upper_bound_certified is False
    assert result.realized_reward is None
    assert result.realized_return is None
    assert result.realized_cost is None
    assert np.asarray(result.plan).shape == (3, env.action_space.shape[0])

    original_future_forecasts = [env.state["Dem"]["r", k] for k in (1, 2)]
    env.state["Dem"]["r", 1] = 9999.0
    env.state["Dem"]["r", 2] = -9999.0
    corrupted = agent.solve()
    assert corrupted.objective_value == pytest.approx(result.objective_value)
    np.testing.assert_allclose(corrupted.plan, result.plan, atol=1e-6)
    env.state["Dem"]["r", 1], env.state["Dem"]["r", 2] = original_future_forecasts

    reward, cost = _rollout(env, result.plan)
    assert reward == pytest.approx(-9.0)
    assert cost == pytest.approx(100.0)
    assert reward - cost == pytest.approx(-result.objective_value)

    env.reset(seed=17)
    replay = agent.solve()
    assert replay.objective_value == pytest.approx(result.objective_value)
    np.testing.assert_allclose(replay.plan, result.plan, atol=1e-6)


@pytest.mark.parametrize(
    ("coefficient_count", "expected_cost", "problem_class"),
    [(2, 66.0, "MILP"), (3, 235.4, "MIQP")],
)
def test_grid_storage_tiny_oracle_matches_world_rollout_and_cost_degree(
    tmp_path, coefficient_count, expected_cost, problem_class
):
    _require_gurobi()
    env = _grid_env(tmp_path, coefficient_count=coefficient_count)
    agent = GridStorageMILPAgent(env)
    result = agent.solve()

    assert result.snapshot.horizon == 3
    assert result.problem_class == problem_class
    assert result.snapshot.data["polynomial_coefficient_count"] == coefficient_count
    assert result.snapshot.data["polynomial_degree"] == coefficient_count - 1
    assert result.objective_value == pytest.approx(expected_cost, abs=1e-5)
    assert result.metrics["predicted_reward"] == pytest.approx(-expected_cost)
    assert result.objective_metric == "penalized_cost"
    assert result.safety_budget is None
    assert result.upper_bound_certified is False
    assert result.realized_reward is None
    assert result.realized_return is None
    assert result.realized_cost is None
    assert np.asarray(result.plan).shape == (3, env.action_space.shape[0])

    original_forecast = env.demand_forecast.copy()
    if original_forecast.shape[1] > 1:
        env.demand_forecast[:, 1:] = -9999.0
    corrupted = agent.solve()
    assert corrupted.objective_value == pytest.approx(result.objective_value, abs=1e-5)
    np.testing.assert_allclose(corrupted.plan, result.plan, atol=1e-5)
    env.demand_forecast[:] = original_forecast

    reward, cost = _rollout(env, result.plan)
    assert reward == pytest.approx(-expected_cost, abs=1e-4)
    # The native world evaluates float32 power-balance residuals, so an exact
    # mathematical balance can leave a few 1e-5 units of rollout safety cost.
    assert cost == pytest.approx(0.0, abs=1e-4)
    assert reward - cost == pytest.approx(-result.objective_value, abs=1e-4)

    env.reset(seed=17)
    replay = agent.solve()
    assert replay.objective_value == pytest.approx(result.objective_value, abs=1e-5)
    np.testing.assert_allclose(replay.plan, result.plan, atol=1e-5)


def test_grid_storage_rejects_polynomial_cost_above_quadratic(tmp_path):
    env = _grid_env(tmp_path, coefficient_count=2)
    env.PolynomialDegree = 4
    with pytest.raises(UnsupportedMILPOracleError, match="at most three coefficients"):
        GridStorageMILPAgent(env).solve()


def test_uc_price_profile_uses_fixed_truth_and_matches_real_rollout():
    _require_gurobi()
    env = _uc_env()
    agent = UnitCommitmentMILPAgent(env)
    result = agent.solve()

    # 5 MW at $2/MW for price multipliers 1, 2, and 1.
    assert result.snapshot.horizon == 3
    assert result.snapshot.data["production_price_profile"] == [1.0, 2.0, 1.0]
    assert result.objective_value == pytest.approx(40.0)
    assert result.metrics["predicted_reward"] == pytest.approx(-40.0)
    assert result.objective_metric == "operating_cost"
    assert result.safety_budget == 0.0
    assert result.upper_bound_certified is False
    assert result.realized_reward is None
    assert result.realized_return is None
    assert result.realized_cost is None
    assert np.asarray(result.plan).shape == (3, env.action_space.shape[0])

    original_demand_forecast = env.D_forecast.copy()
    original_price_forecast = env.production_price_forecast.copy()
    if len(env.D_forecast) > 1:
        env.D_forecast[1:] = 9999.0
    env.production_price_forecast[:] = 9999.0
    corrupted = agent.solve()
    assert corrupted.objective_value == pytest.approx(result.objective_value)
    np.testing.assert_allclose(corrupted.plan, result.plan, atol=1e-6)
    env.D_forecast[:] = original_demand_forecast
    env.production_price_forecast[:] = original_price_forecast

    reward, cost = _rollout(env, result.plan)
    assert reward == pytest.approx(-40.0)
    assert cost == pytest.approx(0.0)
    assert reward - cost == pytest.approx(-result.objective_value)


def test_uc_normal_truth_is_reset_seed_stable_and_not_a_forecast():
    _require_gurobi()
    env = _uc_env(seed=91, normal_truth=True)
    agent = UnitCommitmentMILPAgent(env)
    first_truth = np.asarray(env.actual_truth).copy()
    first = agent.solve()
    env.reset(seed=91)
    np.testing.assert_array_equal(env.actual_truth, first_truth)
    second = agent.solve()
    assert second.objective_value == pytest.approx(first.objective_value)
    np.testing.assert_allclose(second.plan, first.plan, atol=1e-6)
