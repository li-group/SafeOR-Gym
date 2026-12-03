"""Three-period random-agent traces with one-period demand views.

Demand markers 11, 22 and 33 deliberately make off-by-one errors visible.
The tests use seeded random actions, but every forecast assertion is independent
of the action.  Existing environment-specific tests check the corresponding
material/energy balances and hand-computed rewards.
"""

from __future__ import annotations

import numpy as np
import pytest

from conftest import load_environment_module
from algorithms.random_agents.base import RandomAgent
from algorithms.random_agents.diagnostics import run_random_agent


ASU = "Production Scheduling in Air Separation Unit (ASUEnv)"
GTEP = "Generation and Transmission Expansion Planning(GTEPEnv)"
GRID = "Grid Integrated Energy Storage (GridStorageEnv)"
GASU = "Integrated scheduling and maintenance (SchedMaintEnv)"
SUPPLY = "Multi-Echelon Supply Chain (InvMgmtEnv)"
BLEND = "Multiperiod Blending Problem(BlendingEnv)"
RTN = "Resource Task Network"
STN = "State Task Network"
UC = "UnitCommitment"


def _observed(trace):
    return [float(item.forecast_t.flat[0]) for item in trace]


def _assert_return_accounting(trace):
    for item in trace:
        assert item.returned_value_t == pytest.approx(item.reward_t - item.cost_t)


def _assert_trace_well_formed(trace):
    assert len(trace) == 3
    observation_shape = trace[0].observation_t.shape
    for item in trace:
        assert item.observation_t.shape == observation_shape
        assert item.observation_tp1.shape == observation_shape
        assert np.all(np.isfinite(item.observation_t))
        assert np.all(np.isfinite(item.observation_tp1))
        assert np.all(np.isfinite(item.action_t))
        assert np.isfinite(item.reward_t)
        assert np.isfinite(item.cost_t)
        assert item.cost_t >= 0.0


def test_random_agent_is_seeded_and_reproducible():
    class Space:
        low = np.array([-1.0, 0.0], dtype=np.float32)
        high = np.array([1.0, 2.0], dtype=np.float32)
        dtype = np.float32

    first = RandomAgent(Space(), seed=8)
    second = RandomAgent(Space(), seed=8)
    for _ in range(3):
        np.testing.assert_array_equal(first.act(None), second.act(None))


def test_asu_three_hour_price_index_and_random_transitions(fixture_root):
    cls = load_environment_module(ASU).ASUEnv
    env = cls("ASU1", config_file=str(fixture_root / "process" / "asu_tiny.json"), device="cpu")
    for hour, marker in enumerate((11.0, 22.0, 33.0, 44.0), start=1):
        env.dict_prices[1][hour] = marker

    trace = run_random_agent(
        env,
        lambda current, _obs: np.array([current.state["electricity_prices"][0]]),
    )

    assert _observed(trace) == [11.0, 22.0, 33.0]
    assert [float(item.forecast_tp1[0]) for item in trace] == [22.0, 33.0, 44.0]
    _assert_return_accounting(trace)
    _assert_trace_well_formed(trace)


def test_gtep_three_period_one_step_forecast(fixture_root):
    cls = load_environment_module(GTEP).Generator_transmission_expansion_env
    env = cls(
        "Capacity-Expansion",
        config_file=str(fixture_root / "energy" / "gtep_three_period.json"),
        device="cpu",
    )
    trace = run_random_agent(
        env,
        lambda current, _obs: np.array([current.state["Dem"]["r", 0]]),
    )

    assert _observed(trace) == [11.0, 22.0, 33.0]
    assert trace[-1].terminated
    _assert_return_accounting(trace)
    _assert_trace_well_formed(trace)


def test_grid_three_period_one_step_forecast_advances(fixture_root):
    cls = load_environment_module(GRID).BatteryOperationEnv
    env = cls(
        "Battery-v0",
        config_file=str(fixture_root / "energy" / "grid_three_period.json"),
        device="cpu",
    )
    trace = run_random_agent(
        env,
        lambda current, _obs: np.array([current.state["demand_window"][1][0]]),
    )

    _assert_return_accounting(trace)
    _assert_trace_well_formed(trace)
    assert _observed(trace) == [11.0, 22.0, 33.0]


def test_gasu_three_period_one_step_diagnostic_view(fixture_root):
    cls = load_environment_module(GASU).GASU
    env = cls("GASU-v0", config_file=str(fixture_root / "process" / "gasu_tiny.json"), device="cpu")
    env.demand_array[:4] = [11.0, 22.0, 33.0, 44.0]
    env.price_array[:4] = [1.0, 2.0, 3.0, 4.0]

    trace = run_random_agent(
        env,
        lambda current, _obs: np.array([current.state["demand"][0]]),
    )

    assert _observed(trace) == [11.0, 22.0, 33.0]
    assert [float(item.forecast_tp1[0]) for item in trace] == [22.0, 33.0, 44.0]
    _assert_return_accounting(trace)
    _assert_trace_well_formed(trace)


def test_supply_chain_three_period_one_step_forecast(repo_root):
    cls = load_environment_module(SUPPLY).InvMgmtEnv
    config = repo_root / "environments" / "envs" / SUPPLY / "supply_chain_config.json"
    env = cls("SupplyChain-v0", config_file=str(config), device="cpu")
    env.T = 3
    env.lookahead_horizon = 1

    def install_markers(current):
        for route in current.retailer_routes:
            current.demand[route] = np.array([11.0, 22.0, 33.0])

    route = env.retailer_routes[0]
    trace = run_random_agent(
        env,
        lambda current, _obs: np.array([current.state["demand_window"][route][0]]),
        after_reset=install_markers,
    )

    _assert_return_accounting(trace)
    _assert_trace_well_formed(trace)
    assert _observed(trace) == [11.0, 22.0, 33.0]


def test_blending_three_period_one_step_availability(fixture_root):
    cls = load_environment_module(BLEND).BlendEnv
    env = cls(
        "Blending-simple",
        config_file=str(fixture_root / "process" / "blending_tiny.json"),
        device="cpu",
    )
    env.T = 3
    env.window_len = 1
    env.tau0["s1"] = {"0": 0.5, "1": 1.0, "2": 1.5, "3": 0.0}
    env.delta0["p1"] = {"0": 0.5, "1": 1.0, "2": 1.5, "3": 0.0}

    trace = run_random_agent(
        env,
        lambda current, _obs: np.array([current.state["demands_avail"]["p1"]["0"]]),
    )

    assert _observed(trace) == [0.5, 1.0, 1.5]
    assert trace[-1].terminated
    _assert_return_accounting(trace)
    _assert_trace_well_formed(trace)


def _network_forecast_reader(current, observation):
    start = len(current.resources) + current.max_tau * len(current.pending_resources)
    return np.array([observation[start]], dtype=np.float32)


@pytest.mark.parametrize(
    ("directory", "class_name"),
    [(RTN, "RTNEnv"), (STN, "STNEnv")],
)
def test_process_network_three_period_one_step_forecast_advances(
    repo_root, directory, class_name
):
    cls = getattr(load_environment_module(directory), class_name)
    config = repo_root / "environments" / "envs" / directory / "easy_zero_environment_config.json"
    env = cls("diagnostic", config_file=str(config), device="cpu")
    env.T = 3
    for product_index, product in enumerate(env.products):
        offset = float(product_index)
        env.demand[product] = [-11.0 - offset, -22.0 - offset, -33.0 - offset]

    trace = run_random_agent(env, _network_forecast_reader)

    _assert_return_accounting(trace)
    _assert_trace_well_formed(trace)
    assert _observed(trace) == [-11.0, -22.0, -33.0]


def test_unit_commitment_three_period_one_step_forecast(repo_root):
    module = load_environment_module(UC)
    config = repo_root / "environments" / "envs" / UC / "unit_commitment_config.json"
    env = module.UnitCommitmentMasterEnv("UC-v0", config_file=str(config), device="cpu")
    env.T = 3
    env.forecast_length = 1
    env.deterministic_demand = np.array([[11.0], [22.0], [33.0]])
    env.forecast_model = module.ForecastModel(
        "deterministic", env.loc, env.scale, env.num_bus, 1, env.deterministic_demand
    )

    trace = run_random_agent(
        env,
        lambda current, _obs: np.array([current.D_forecast[0, 0]]),
    )

    assert _observed(trace) == [11.0, 22.0, 33.0]
    assert trace[-1].terminated
    _assert_return_accounting(trace)
    _assert_trace_well_formed(trace)
