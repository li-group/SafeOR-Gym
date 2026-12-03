"""Native replay and hand-checkable regressions for process oracles."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pyomo.environ as pyo
import pytest

from algorithms.milp_agents import ASUMILPAgent, BlendingMILPAgent, GASUMILPAgent
from algorithms.milp_agents.process_common import time_major_vector
from environments.exogenous import EpisodeExogenousData
from environments.gymnasium_api import _load, make_gymnasium_env


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "process"


def test_process_scalar_truth_requires_time_major_layout():
    np.testing.assert_array_equal(time_major_vector([2.0, 3.0], "truth"), [2.0, 3.0])
    np.testing.assert_array_equal(
        time_major_vector([[2.0], [3.0]], "truth"), [2.0, 3.0]
    )
    with pytest.raises(ValueError, match="time-major"):
        time_major_vector([[2.0, 3.0]], "truth")


def _require_gurobi():
    solver = pyo.SolverFactory("gurobi")
    if not solver.available(exception_flag=False):
        pytest.skip("Gurobi is not available in this environment")


@contextmanager
def _forbid_native_calls(env, monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("a full-information oracle must not reset or step while solving")

    with monkeypatch.context() as patch:
        patch.setattr(env, "reset", forbidden)
        patch.setattr(env, "step", forbidden)
        yield


def _replay(env, plan):
    rewards, costs = [], []
    for action in plan:
        _observation, _penalized, _terminated, _truncated, info = env.step(action)
        native = getattr(env, "legacy_env", env)
        rewards.append(float(native.reward))
        costs.append(float(native.cost))
    return float(sum(rewards)), float(sum(costs))


@pytest.mark.parametrize(
    "family,agent_type",
    [
        ("asu", ASUMILPAgent),
        ("gasu", GASUMILPAgent),
        ("blending", BlendingMILPAgent),
    ],
)
def test_generated_xxs_oracles_use_episode_truth_and_replay_without_safety_cost(
    family, agent_type, monkeypatch
):
    _require_gurobi()
    env = make_gymnasium_env(
        family,
        difficulty="xxs",
        seed=7,
        forecast_mode="biased",
        forecast_bias=37.0,
        forecast_noise_std=0.0,
    )
    env.reset(seed=7)
    legacy = env.legacy_env
    truth = legacy._episode_exogenous.oracle_snapshot()
    agent = agent_type(env)

    with _forbid_native_calls(legacy, monkeypatch):
        result = agent.solve()

    assert result.snapshot.horizon == int(legacy.T)
    assert result.snapshot.data["uses_forecasts"] is False
    assert result.objective_metric == "operating_reward"
    assert result.safety_budget == 0.0
    assert result.metrics["predicted_safety_cost"] == pytest.approx(0.0, abs=1e-7)
    assert result.objective_sense == "maximize"
    assert result.termination_condition == "optimal"
    assert result.plan.shape[0] == legacy.T

    if family == "asu":
        np.testing.assert_allclose(result.snapshot.data["prices"], truth["price"][: legacy.T])
        np.testing.assert_allclose(result.snapshot.data["demand"], truth["demand"][: legacy.T])
        assert result.problem_class == "MILP"
    elif family == "gasu":
        np.testing.assert_allclose(result.snapshot.data["prices"], truth["price"][: legacy.T])
        np.testing.assert_allclose(result.snapshot.data["demand"], truth["demand"][: legacy.T])
        assert result.problem_class == "MILP"
    else:
        for source in legacy.sources:
            np.testing.assert_allclose(
                result.snapshot.data["availability"]["supply"][source],
                truth[f"source:{source}"][: legacy.T],
            )
        for demand in legacy.demands:
            np.testing.assert_allclose(
                result.snapshot.data["availability"]["demand"][demand],
                truth[f"demand:{demand}"][: legacy.T],
            )
        assert result.problem_class == "nonconvex MIQCP"
        assert result.upper_bound_certified is False
        assert (
            result.snapshot.data["planning_domain"]["name"]
            == "float32-safe conservative inner approximation"
        )
        assert result.metrics["planning_domain"] == result.snapshot.data["planning_domain"]
        assert "not a global optimum" in result.snapshot.data["planning_domain"][
            "optimality_scope"
        ]

    replay_reward, replay_cost = _replay(env, result.plan)
    assert replay_cost == pytest.approx(0.0, abs=1e-5)
    assert replay_reward == pytest.approx(result.objective_value, abs=2e-4)
    assert result.metrics["predicted_reward"] == pytest.approx(replay_reward, abs=2e-4)


def _legacy_asu():
    env_type = _load("Production Scheduling in Air Separation Unit (ASUEnv)").ASUEnv
    env = env_type(
        "ASU1",
        config_file=str(FIXTURES / "asu_tiny.json"),
        device="cpu",
    )
    env.reset(seed=7)
    # Begin the three-period re-solve at hour 22. Make the remaining true
    # hourly prices distinct so a double-offset bug cannot pass accidentally.
    env.T = 24
    env.dict_prices[1][23] = 23.0
    env.dict_prices[1][24] = 24.0
    env.full_prices[22:24] = np.array([23.0, 24.0], dtype=np.float32)
    env.current_hour = 22
    env.shift_observation()
    return env


def test_legacy_asu_nonzero_hour_uses_only_remaining_prices_and_hour_23_shipping(
    tmp_path, monkeypatch
):
    _require_gurobi()
    env = _legacy_asu()
    with _forbid_native_calls(env, monkeypatch):
        result = ASUMILPAgent(env).solve()

    assert result.snapshot.time_index == 22
    assert result.snapshot.horizon == 2
    assert result.snapshot.data["prices"] == [23.0, 24.0]
    assert result.snapshot.data["demand"][0] == [0.0, 0.0, 0.0]
    assert result.snapshot.data["demand"][1] == [3.0, 0.0, 0.0]
    assert result.snapshot.data["shipping_periods"] == [False, True]
    # Each active native action produces one unit and costs (5 + 3) * price.
    assert result.objective_value == pytest.approx(-(8.0 * 23.0 + 8.0 * 24.0), abs=1e-5)

    replay_reward, replay_cost = _replay(env, result.plan)
    assert replay_reward == pytest.approx(result.objective_value, abs=1e-5)
    assert replay_cost == pytest.approx(0.0, abs=1e-6)
    assert env.current_day == 1
    assert env.current_hour == 0


def _three_period_blending_env(tmp_path, *, final_demand=2.0, quality_bounds=(0.0, 1.0)):
    config = json.loads((FIXTURES / "blending_tiny.json").read_text(encoding="utf-8"))
    fields = config["env_init_cfgs"]
    fields["T"] = 3
    fields["window_len"] = 3
    fields["tau0"]["s1"] = {"0": 2.0, "1": 0.0, "2": 0.0, "3": 0.0}
    fields["delta0"]["p1"] = {
        "0": 0.0,
        "1": 0.0,
        "2": float(final_demand),
        "3": 0.0,
    }
    fields["sigma_lb"]["p1"]["q1"] = float(quality_bounds[0])
    fields["sigma_ub"]["p1"]["q1"] = float(quality_bounds[1])
    path = tmp_path / "blending-three-period.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    env_type = _load("Multiperiod Blending Problem(BlendingEnv)").BlendEnv
    env = env_type("Blending-simple", config_file=str(path), device="cpu")
    env.reset(seed=7)
    # The native configuration schedule and immutable oracle truth agree here.
    env._episode_exogenous = EpisodeExogenousData(
        {
            "source:s1": np.array([2.0, 0.0, 0.0]),
            "demand:p1": np.array([0.0, 0.0, final_demand]),
        },
        seed=7,
    )
    return env


def test_blending_three_period_single_source_mass_quality_and_native_empty_reset(
    tmp_path, monkeypatch
):
    _require_gurobi()
    env = _three_period_blending_env(tmp_path)
    agent = BlendingMILPAgent(env)
    with _forbid_native_calls(env, monkeypatch):
        result = agent.solve()

    assert result.snapshot.horizon == 3
    assert result.problem_class == "nonconvex MIQCP"
    assert result.objective_value == pytest.approx(6.0, abs=2e-5)
    physical = result.metrics["physical_action_plan"]
    assert sum(step["buy"]["s1"] for step in physical) == pytest.approx(2.0, abs=1e-5)
    assert sum(step["source"][("s1", "j1")] for step in physical) == pytest.approx(
        2.0, abs=1e-5
    )
    assert sum(step["demand"][("j1", "p1")] for step in physical) == pytest.approx(
        2.0, abs=1e-5
    )
    assert sum(step["sell"]["p1"] for step in physical) == pytest.approx(2.0, abs=1e-5)

    # Replay the schedule without imposing arbitrary choices among equally
    # optimal transfer periods. A one-source blend has quality 0.5 whenever
    # it is nonempty, and native resets the property when the tank empties.
    for action in result.plan:
        env.step(action)
        inventory = env.state["blenders"]["j1"]
        quality = env.state["properties"]["j1"]["q1"]
        assert quality == pytest.approx(0.5 if inventory >= env.eps else 0.0, abs=2e-5)
    assert env.state["blenders"]["j1"] == pytest.approx(0.0, abs=1e-5)
    assert env.state["properties"]["j1"]["q1"] == pytest.approx(0.0, abs=1e-8)
    assert env.cost_ep == pytest.approx(0.0, abs=1e-5)
    assert env.reward_ep == pytest.approx(6.0, abs=2e-4)
    assert env.reward_ep == pytest.approx(result.objective_value, abs=2e-4)


@pytest.mark.parametrize(
    "truth",
    [
        {"source:s1": [1.25, 0.0, 0.0], "demand:p1": [0.0, 0.0, 0.75]},
        {"source:s1": [1.25, 0.0, 0.0], "demand": [0.0, 0.0, 0.75]},
    ],
)
def test_blending_private_truth_series_override_config_and_accept_single_demand_vector(
    tmp_path, truth
):
    env = _three_period_blending_env(tmp_path)
    env._episode_exogenous = EpisodeExogenousData(truth, seed=19)
    _snapshot, data = BlendingMILPAgent(env)._capture_snapshot()
    assert data["availability"]["supply"]["s1"] == [1.25, 0.0, 0.0]
    assert data["availability"]["demand"]["p1"] == [0.0, 0.0, 0.75]
    assert data["availability"]["supply"]["s1"] != [2.0, 0.0, 0.0]


def _three_period_gasu_env(tmp_path):
    config = json.loads((FIXTURES / "gasu_tiny.json").read_text(encoding="utf-8"))
    config["T"] = 3
    config["demand"] = [20.0, 20.0, 20.0]
    config["electricity_prices"] = [1.0, 2.0, 3.0]
    # Compressor C1 begins exactly at MTTF, so the zero-safety schedule must
    # start and finish its two-period maintenance before using it again.
    config["compressors"][0]["mttf"] = 1
    config["compressors"][0]["mntr"] = 1
    path = tmp_path / "gasu-three-period.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    env_type = _load("Integrated scheduling and maintenance (SchedMaintEnv)").GASU
    env = env_type("GASU-v0", config_file=str(path), device="cpu")
    env.reset(seed=7)
    # The native GASU class retains its 31-day default despite a shorter test
    # profile, so explicitly match the hand-fixture horizon to its arrays.
    env.T = 3
    return env


def test_gasu_three_period_maintenance_timing_and_analytical_operating_cost(
    tmp_path, monkeypatch
):
    _require_gurobi()
    env = _three_period_gasu_env(tmp_path)
    agent = GASUMILPAgent(env)
    with _forbid_native_calls(env, monkeypatch):
        result = agent.solve()

    plan = np.asarray(result.plan)
    compressor_count = len(env.compressors)
    assert plan.shape == (3, 2 * compressor_count + 1)
    assert plan[0, 0] == pytest.approx(1.0)
    assert plan[1, 0] == pytest.approx(1.0)
    assert plan[2, 0] == pytest.approx(0.0)
    assert result.metrics["predicted_safety_cost"] == pytest.approx(0.0, abs=1e-7)

    # Demand 20 and the default zero threshold require exact demand fulfillment.
    # A continuous-knapsack calculation independently obtains the minimum
    # true energy/purchase bill under the solved maintenance availability.
    required = 20.0
    expected_cost = 0.0
    for k, price in enumerate([1.0, 2.0, 3.0]):
        options = [
            (price * float(comp.specific_energy), float(comp.capacity))
            for i, comp in enumerate(env.compressors.values())
            if plan[k, i] < 0.5
        ]
        options.append((float(env.external_purchase_price), float(env.max_purchase_quantity)))
        remaining = required
        for unit_cost, capacity in sorted(options):
            amount = min(remaining, capacity)
            expected_cost += unit_cost * amount
            remaining -= amount
            if remaining <= 1e-8:
                break
        assert remaining <= 1e-8
    assert result.objective_value == pytest.approx(-expected_cost, abs=2e-5)

    replay_reward, replay_cost = _replay(env, result.plan)
    assert replay_reward == pytest.approx(-expected_cost, abs=2e-5)
    assert replay_cost == pytest.approx(0.0, abs=1e-5)
    assert env.state["TLCM"][0] == pytest.approx(0.0)
    assert env.state["TSLM"][0] == pytest.approx(1.0)
