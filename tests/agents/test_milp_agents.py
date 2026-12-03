"""Contracts and solver-backed regressions for the offline oracle family."""

from __future__ import annotations

import json
from types import SimpleNamespace

import gymnasium.spaces as spaces
import numpy as np
import pyomo.environ as pyo
import pytest
from pyomo.opt import SolverStatus, TerminationCondition

from algorithms.milp_agents import (
    ASUMILPAgent,
    BlendingMILPAgent,
    GASUMILPAgent,
    GTEPMILPAgent,
    GridStorageMILPAgent,
    RTNMILPAgent,
    STNMILPAgent,
    SupplyChainMILPAgent,
    UnitCommitmentMILPAgent,
    UnsupportedMILPOracleError,
)


class _NoEnvironmentCalls:
    def reset(self, *_args, **_kwargs):
        raise AssertionError("the offline oracle must not reset the environment")

    def step(self, *_args, **_kwargs):
        raise AssertionError("the offline oracle must not replay its plan")


def _no_environment_calls():
    guard = _NoEnvironmentCalls()
    return {"reset": guard.reset, "step": guard.step}


def _tiny_rtn_env():
    return SimpleNamespace(
        **_no_environment_calls(),
        action_space=spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32),
        T=2,
        t=0,
        resources=["raw", "product", "equipment"],
        materials=["raw", "product"],
        reactants=["raw"],
        intermediates=[],
        products=["product"],
        equipments=["equipment"],
        task_names=["make"],
        task_stoichs=[{"raw": -1.0, "product": 1.0}],
        task_taus=[1],
        task_equipments=[["equipment"]],
        task_utilities=[{"power": 1.0}],
        min_batch=np.array([0.0], dtype=np.float32),
        max_batch=np.array([1.0], dtype=np.float32),
        inventory=np.array([2.0, 0.0, 1.0], dtype=np.float32),
        delayed_production_queue={},
        demand={"product": [-1.0, -1.0]},
        utility_costs={"power": {"1": 0.1, "2": 0.2}},
        prods_dict={"product": {"cost": 10.0}},
        raws_dict={"raw": {"cost": 5.0}},
        lower_bounds=np.array([0.0, 0.0, 0.0]),
        upper_bounds=np.array([2.0, 2.0, 1.0]),
        forecast_demand=np.array([999.0, 999.0]),
    )


def _tiny_uc_env(*, quadratic=0.1):
    return SimpleNamespace(
        **_no_environment_calls(),
        action_space=spaces.Box(
            low=np.array([0.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 10.0], dtype=np.float32),
            dtype=np.float32,
        ),
        env_id="tiny-uc",
        T=2,
        t=0,
        model_type="deterministic",
        forecast_mode="deterministic",
        num_gen=1,
        num_bus=1,
        num_line=0,
        gen_bus={0: 0},
        bus_gen={0: [0]},
        line_bus={},
        B=np.array([], dtype=float),
        F_max=np.array([], dtype=float),
        F_min=np.array([], dtype=float),
        Pi_max=np.array([0.0]),
        Pi_min=np.array([0.0]),
        pi0=np.array([0.0]),
        deterministic_demand=np.array([[5.0], [7.0]]),
        D_forecast=np.full((2, 1), 999.0),
        P_max=np.array([10.0]),
        P_min=np.array([0.0]),
        a=np.array([quadratic]),
        b=np.array([1.0]),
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
        C_RP=100.0,
        R=0.0,
        u0_seq={0: np.ones(2)},
        u0=np.array([1.0]),
        p0=np.array([5.0]),
        pi=np.array([0.0]),
        scale_action=False,
    )


def _native_rtn_reuse_env(tmp_path):
    """Build a tiny real RTN simulator instance with one reusable unit."""

    from environments.gymnasium_api import _load

    config = {
        "reactants": {
            "raw": {"X0": 2.0, "Xmin": 0.0, "Xmax": 2.0, "cost": 0.0}
        },
        "intermediates": {},
        "products": {
            "product": {"X0": 0.0, "Xmin": 0.0, "Xmax": 2.0, "cost": 10.0}
        },
        "equipments": {
            "equipment": {"X0": 1.0, "Xmin": 0.0, "Xmax": 1.0, "cost": 0.0}
        },
        "tasks": {
            "make": {
                "tau": 1,
                "Vmin": 0.0,
                "Vmax": 1.0,
                "raws": {"raw": "raw"},
                "raw_dist": {"raw": 1.0},
                "int_react": {},
                "int_react_dist": {},
                "int_prod": {},
                "int_prod_dist": {},
                "prods": {"product": "product"},
                "prod_dist": {"product": 1.0},
                "equipments": {"equipment": "equipment"},
                "utilities": {"power": 1.0},
            }
        },
        "demand": {"product": {"1": 0.0, "2": -1.0, "3": -1.0}},
        "utility_costs": {"power": {"1": 0.1, "2": 0.2, "3": 0.3}},
        "forecast": {"mode": "deterministic"},
    }
    config_path = tmp_path / "rtn-equipment-reuse.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    env_type = _load("Resource Task Network").RTNEnv
    env = env_type("rtn-v0", config_file=str(config_path), device="cpu")
    env.reset(seed=7)
    return env


def _solve_without_environment_transitions(agent, solve):
    """Fail if an offline solve reaches reset/step on the real environment."""

    env = agent.env
    original_reset = env.reset
    original_step = env.step

    def forbidden(*_args, **_kwargs):
        raise AssertionError("the oracle must not reset or step its environment")

    env.reset = forbidden
    env.step = forbidden
    try:
        return solve()
    finally:
        env.reset = original_reset
        env.step = original_step


def _require_gurobi():
    solver = pyo.SolverFactory("gurobi")
    if not solver.available(exception_flag=False):
        pytest.skip("Gurobi is not installed in this test environment")
    return solver


def test_all_nine_family_agents_have_explicit_capabilities():
    agent_types = (
        ASUMILPAgent,
        BlendingMILPAgent,
        GASUMILPAgent,
        GTEPMILPAgent,
        GridStorageMILPAgent,
        RTNMILPAgent,
        STNMILPAgent,
        SupplyChainMILPAgent,
        UnitCommitmentMILPAgent,
    )
    assert len({agent.family for agent in agent_types}) == 9
    for agent_type in agent_types:
        capability = agent_type.capabilities
        assert capability.family == agent_type.family
        assert capability.reason
        assert capability.supported
        assert capability.uses_actual_future_timeseries
        assert capability.requires_global_optimality
        assert capability.upper_bound_certified is False


def test_rtn_rejects_invalid_minimum_above_maximum_batch():
    env = _tiny_rtn_env()
    env.min_batch = np.array([12.0], dtype=np.float32)
    with pytest.raises(UnsupportedMILPOracleError, match="invalid batch limits"):
        RTNMILPAgent(env).solve()


def test_rtn_gurobi_full_horizon_uses_truth_without_forecasts_or_replay():
    _require_gurobi()
    env = _tiny_rtn_env()
    result = RTNMILPAgent(env).solve()

    assert result.problem_class == "MILP"
    assert result.termination_condition == str(TerminationCondition.optimal)
    assert result.snapshot.horizon == 2
    assert result.snapshot.data["demand"]["product"] == [-1.0, -1.0]
    assert result.objective_value == pytest.approx(-5.1, abs=1e-5)
    assert result.realized_reward is None
    assert result.realized_return is None
    assert result.realized_cost is None
    assert result.metrics["predicted_reward"] == pytest.approx(result.objective_value)
    assert result.upper_bound_certified is False
    assert result.plan.shape == (2, 1)
    assert env.t == 0
    report = json.loads(json.dumps(result.to_report()))
    assert report["snapshot"]["data"]["demand"]["product"] == [-1.0, -1.0]
    assert report["metrics"]["periods_solved"] == 2

    env.forecast_demand = np.array([-500.0, 500.0])
    forecast_changed = RTNMILPAgent(env).solve()
    assert forecast_changed.objective_value == pytest.approx(result.objective_value)
    np.testing.assert_array_equal(forecast_changed.plan, result.plan)


def test_rtn_solver_failure_is_rejected_before_solution_extraction():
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

    with pytest.raises(RuntimeError, match="did not prove global optimality"):
        RTNMILPAgent(_tiny_rtn_env(), solver=FailedSolver()).solve()


def test_uc_gurobi_quadratic_native_formulation_is_explicit_miqp():
    _require_gurobi()
    env = _tiny_uc_env(quadratic=0.1)
    result = UnitCommitmentMILPAgent(env).solve()

    assert result.problem_class == "MIQP"
    assert result.termination_condition == str(TerminationCondition.optimal)
    assert result.snapshot.horizon == 2
    assert result.snapshot.data["uses_forecasts"] is False
    assert result.snapshot.data["actual_deterministic_demand"] == [[5.0], [7.0]]
    assert result.objective_value == pytest.approx(19.4, abs=1e-5)
    assert result.realized_reward is None
    assert result.realized_return is None
    assert result.realized_cost is None
    assert result.metrics["predicted_reward"] == pytest.approx(-result.objective_value)
    assert result.upper_bound_certified is False
    assert result.plan.shape == (2, 2)
    assert env.t == 0
    assert json.loads(json.dumps(result.to_report()))["snapshot"]["horizon"] == 2


def test_uc_linear_cost_case_is_classified_as_milp():
    _require_gurobi()
    result = UnitCommitmentMILPAgent(_tiny_uc_env(quadratic=0.0)).solve()
    assert result.problem_class == "MILP"
    assert result.objective_value == pytest.approx(12.0, abs=1e-5)


def test_uc_later_episode_state_is_not_misrepresented_as_initial_state():
    env = _tiny_uc_env()
    env.t = 1
    agent = UnitCommitmentMILPAgent(env)
    assert agent.capability_report().supported is False
    with pytest.raises(UnsupportedMILPOracleError, match="only at t=0"):
        agent.solve()


def test_uc_rejects_legacy_normal_mode_without_a_fixed_actual_trajectory():
    env = _tiny_uc_env()
    env.model_type = "normal"
    env.forecast_mode = None
    agent = UnitCommitmentMILPAgent(env, solver=object())
    with pytest.raises(UnsupportedMILPOracleError, match="normal mode"):
        agent.solve()


def test_rtn_native_plan_reuses_equipment_and_matches_simulator_return(tmp_path):
    _require_gurobi()
    env = _native_rtn_reuse_env(tmp_path)
    agent = RTNMILPAgent(env)
    result = _solve_without_environment_transitions(agent, agent.solve)

    assert result.snapshot.horizon == 3
    assert result.objective_value == pytest.approx(19.7, abs=1e-5)
    assert result.realized_reward is None
    assert result.realized_return is None
    assert result.realized_cost is None
    assert result.metrics["predicted_reward"] == pytest.approx(result.objective_value)
    assert result.upper_bound_certified is False
    assert np.asarray(result.plan).shape == (3, 1)
    # One unit starts a task in each of the first two periods. Its one-period
    # return is already on hand in every returned after-arrivals state.
    assert np.asarray(result.plan)[:, 0] == pytest.approx([1.0, 1.0, -1.0])

    episode_reward = 0.0
    episode_cost = 0.0
    equipment_index = env.resources.index("equipment")
    for period, action in enumerate(result.plan):
        _, _, terminated, truncated, _ = env.step(action)
        episode_reward += float(env.reward)
        episode_cost += float(env.cost)
        assert float(env.inventory[equipment_index]) == pytest.approx(1.0)
        assert not env.delayed_production_queue.get(env.t)
        assert not bool(truncated)
        assert bool(terminated) is (period == 2)

    assert episode_reward == pytest.approx(result.objective_value, abs=1e-5)
    assert episode_cost == pytest.approx(0.0, abs=1e-8)


def test_uc_native_act_replays_three_steps_then_resolves_after_reset():
    _require_gurobi()
    from environments.gymnasium_api import make_gymnasium_env

    env = make_gymnasium_env(
        "unit_commitment",
        difficulty="xxs",
        seed=7,
        forecast_mode="deterministic",
    )
    try:
        observation, _ = env.reset(seed=7)
        agent = UnitCommitmentMILPAgent(env)
        original_solve = agent.solve
        solve_calls = 0

        def counted_solve():
            nonlocal solve_calls
            solve_calls += 1
            return original_solve()

        agent.solve = counted_solve
        action = _solve_without_environment_transitions(
            agent, lambda: agent.act(observation)
        )
        result = agent.last_result
        assert result is not None
        assert result.snapshot.horizon == 3
        assert result.snapshot.data["uses_forecasts"] is False
        assert result.realized_reward is None
        assert result.realized_return is None
        assert result.realized_cost is None
        assert result.metrics["predicted_reward"] == pytest.approx(-result.objective_value)

        episode_reward = 0.0
        episode_cost = 0.0
        for period in range(3):
            np.testing.assert_allclose(action, result.plan[period], atol=1e-6)
            observation, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            episode_cost += info["cost"]
            assert not truncated
            assert terminated is (period == 2)
            if period < 2:
                action = agent.act(observation)

        assert solve_calls == 1
        assert episode_reward == pytest.approx(-result.objective_value, abs=1e-4)
        assert episode_cost == pytest.approx(0.0, abs=1e-8)

        observation, _ = env.reset(seed=7)
        _solve_without_environment_transitions(
            agent, lambda: agent.act(observation)
        )
        assert solve_calls == 2
        assert agent.last_result is not result
    finally:
        env.close()
