"""Causal information-boundary checks for ordinary optimization adapters."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from algorithms.optimization_agents.causal_snapshot import (
    make_blending_snapshot,
    make_causal_energy_snapshot,
)
from algorithms.optimization_agents.gtep_agent import GTEPOptimizationAgent
from algorithms.optimization_agents.grid_storage_agent import GridStorageOptimizationAgent
from algorithms.optimization_agents.unit_commitment_agent import UnitCommitmentOptimizationAgent
from environments.gymnasium_api import _load as load_native_environment_module


ROOT = Path(__file__).resolve().parents[2]
SENTINEL = 987654.0


def _write_json(tmp_path: Path, name: str, data: dict) -> str:
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


def _make_energy_env(
    family: str, tmp_path: Path, horizon: int, *, unit_commitment_env_id: str = "UC-v0"
):
    if family == "gtep":
        source = ROOT / "environments" / "envs" / "Generation and Transmission Expansion Planning(GTEPEnv)" / "gen_config.json"
        config = json.loads(source.read_text(encoding="utf-8"))
        values = config["env_init_cfgs"]
        values["T"] = 3
        values["window_len"] = horizon
        values["demand"] = {
            region: {period: amount for period, amount in schedule.items() if int(period) <= 3}
            for region, schedule in values["demand"].items()
        }
        module = load_native_environment_module(
            "Generation and Transmission Expansion Planning(GTEPEnv)"
        )
        env = module.Generator_transmission_expansion_env(
            "causal-test",
            config_file=_write_json(tmp_path, f"gtep-{horizon}.json", config),
            device="cpu",
            seed=17,
        )
        observation, _info = env.reset(seed=17)
        return env, observation

    if family == "grid_storage":
        source = ROOT / "environments" / "envs" / "Grid Integrated Energy Storage (GridStorageEnv)" / "battery_config.json"
        config = json.loads(source.read_text(encoding="utf-8"))
        values = config["env_init_cfgs"]
        values["time_periods"] = 3
        values["DemandForecastHorizon"] = horizon
        values["PowerDemandAtBus"] = {
            bus: {period: amount for period, amount in schedule.items() if int(period) <= 3}
            for bus, schedule in values["PowerDemandAtBus"].items()
        }
        module = load_native_environment_module("Grid Integrated Energy Storage (GridStorageEnv)")
        env = module.BatteryOperationEnv(
            "Battery-v0",
            config_file=_write_json(tmp_path, f"grid-{horizon}.json", config),
            device="cpu",
            seed=17,
        )
        observation, _info = env.reset(seed=17)
        return env, observation

    if family == "unit_commitment":
        source = ROOT / "environments" / "envs" / "UnitCommitment" / "unit_commitment_config.json"
        config = json.loads(source.read_text(encoding="utf-8"))
        config["common"]["T"] = 3
        config["common"]["forecast_length"] = horizon
        config[unit_commitment_env_id]["deterministic_demand"] = config[
            unit_commitment_env_id
        ]["deterministic_demand"][:3]
        module = load_native_environment_module("UnitCommitment")
        env = module.UnitCommitmentMasterEnv(
            unit_commitment_env_id,
            config_file=_write_json(tmp_path, f"uc-{horizon}.json", config),
            device="cpu",
            seed=17,
        )
        observation, _info = env.reset(seed=17)
        return env, observation

    raise AssertionError(family)


def _contains(value, target: float) -> bool:
    if isinstance(value, SimpleNamespace):
        return _contains(vars(value), target)
    if isinstance(value, dict):
        return any(_contains(key, target) or _contains(item, target) for key, item in value.items())
    if isinstance(value, (tuple, list)):
        return any(_contains(item, target) for item in value)
    if isinstance(value, np.ndarray):
        return bool(np.any(value == target))
    return isinstance(value, (int, float, np.number)) and float(value) == target


def _as_numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _assert_nested_equal(left, right):
    if isinstance(left, SimpleNamespace):
        left = vars(left)
    if isinstance(right, SimpleNamespace):
        right = vars(right)
    if isinstance(left, dict):
        assert isinstance(right, dict)
        assert left.keys() == right.keys()
        for key in left:
            _assert_nested_equal(left[key], right[key])
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for first, second in zip(left, right):
            _assert_nested_equal(first, second)
    else:
        assert left == right


@pytest.mark.parametrize("family", ["gtep", "grid_storage", "unit_commitment"])
@pytest.mark.parametrize("horizon", [1, 3])
def test_energy_snapshot_horizon_is_bounded_and_excludes_realized_series(
    tmp_path, family, horizon
):
    env, _observation = _make_energy_env(family, tmp_path, horizon)
    try:
        if family == "gtep":
            env.actual_truth = np.full_like(env.actual_truth, SENTINEL)
            env.demand[env.regions[0]]["3"] = SENTINEL
        elif family == "grid_storage":
            env.actual_truth = np.full_like(env.actual_truth, SENTINEL)
            env.PowerDemandAtBus[(env.Buses[0], 3)] = SENTINEL
        else:
            env.actual_truth = np.full_like(env.actual_truth, SENTINEL)
            env.deterministic_demand = np.full_like(env.deterministic_demand, SENTINEL)
            env.production_price_profile = np.full(3, SENTINEL)

        snapshot = make_causal_energy_snapshot(family, env)
        assert snapshot.horizon == horizon
        assert snapshot.remaining == 3
        assert not hasattr(snapshot.model_env, "actual_truth")
        assert not hasattr(snapshot.model_env, "exogenous")
        assert not _contains(snapshot.model_env, SENTINEL)

        if family == "gtep":
            assert all(len(schedule) == horizon for schedule in snapshot.model_env.demand.values())
        elif family == "grid_storage":
            assert len(snapshot.model_env.PowerDemandAtBus) == len(env.Buses) * horizon
        else:
            assert snapshot.model_env.deterministic_demand.shape[0] == horizon
    finally:
        env.close()


def _blending_env(hidden_value: float) -> SimpleNamespace:
    source = "s"
    blender = "b"
    demand = "d"
    state = {
        "sources": {source: 2.0},
        "blenders": {blender: 3.0},
        "demands": {demand: 4.0},
        "properties": {blender: {"q": 0.4}},
        "sources_avail": {source: {"0": 5.0, "1": 6.0, "2": 7.0}},
        "demands_avail": {demand: {"0": 8.0, "1": 9.0, "2": 10.0}},
    }
    return SimpleNamespace(
        T=3,
        t=0,
        window_len=1,
        MAXFLOW=2.0,
        sources=[source],
        blenders=[blender],
        demands=[demand],
        state=state,
        tau0={source: {"0": 5.0, "1": hidden_value, "2": hidden_value}},
        delta0={demand: {"0": 8.0, "1": hidden_value, "2": hidden_value}},
        alpha=0.0,
        beta=0.0,
        sigma={source: {"q": 0.2}},
        sigma_ub={demand: {"q": 1.0}},
        sigma_lb={demand: {"q": 0.0}},
        s_inv_ub={source: 10.0},
        d_inv_ub={demand: 10.0},
        betaT_d={demand: 1.0},
        betaT_s={source: 0.0},
        b_inv_ub={blender: 10.0},
        s_inv_lb={source: 0.0},
        d_inv_lb={demand: 0.0},
        b_inv_lb={blender: 0.0},
        properties=["q"],
        action_sample={},
        connections={"source_blend": {source: [blender]}, "blend_blend": {blender: []}, "blend_demand": {blender: [demand]}},
        actual_truth=np.array([hidden_value]),
    )


def test_blending_snapshot_uses_only_public_schedule_and_current_inventory():
    first = make_blending_snapshot(_blending_env(SENTINEL))
    second = make_blending_snapshot(_blending_env(-SENTINEL))
    assert first.horizon == 1
    assert first.model_env.tau0 == {"s": {"0": 5.0}}
    assert first.model_env.delta0 == {"d": {"0": 8.0}}
    assert first.model_env.initial_source_inventory == {"s": 2.0}
    assert first.model_env.MAXFLOW == 2.0
    _assert_nested_equal(first.model_env, second.model_env)
    assert not _contains(first.model_env, SENTINEL)


class _OptimalFakeSolver:
    def __init__(self, prepare=None):
        self.prepare = prepare
        self.model = None

    def solve(self, model, **_kwargs):
        import pyomo.environ as pyo
        from pyomo.opt import TerminationCondition

        self.model = model
        for variable in model.component_data_objects(pyo.Var):
            variable.set_value(0.0)
        if hasattr(model, "P_min") and hasattr(model, "p"):
            for period, generator in model.p:
                model.p[period, generator].set_value(
                    float(pyo.value(model.P_min[generator]))
                )
        if self.prepare is not None:
            self.prepare(model, pyo)
        return SimpleNamespace(
            solver=SimpleNamespace(termination_condition=TerminationCondition.optimal)
        )


@pytest.mark.parametrize(
    "family,agent_type",
    [
        ("gtep", GTEPOptimizationAgent),
        ("grid_storage", GridStorageOptimizationAgent),
        ("unit_commitment", UnitCommitmentOptimizationAgent),
    ],
)
@pytest.mark.parametrize("horizon", [1, 3])
def test_native_builders_accept_causal_horizon_without_a_solver_license(
    tmp_path, family, agent_type, horizon
):
    pytest.importorskip("pyomo.environ")
    env, observation = _make_energy_env(family, tmp_path, horizon)
    try:
        solver = _OptimalFakeSolver()
        agent = agent_type(env, solver=solver)
        action = agent.act(observation)

        assert action.shape == env.action_space.shape
        assert solver.model is not None
        if family == "gtep":
            assert max(index[-1] for index in solver.model.add_gen) == horizon
        elif family == "grid_storage":
            assert len(solver.model.T) == horizon
            assert len(solver.model.demand) == len(env.Buses) * horizon
        else:
            assert len(solver.model.T_set) == horizon
            assert len(solver.model.demand) == len(env.buses) * horizon
    finally:
        env.close()


def test_unit_commitment_prices_period_generation_only_and_is_invariant_to_hidden_truth(
    tmp_path,
):
    pytest.importorskip("pyomo.environ")
    environments = []
    observed_actions = []
    snapshots = []
    factors = (3.0,)
    try:
        for index in range(2):
            env, observation = _make_energy_env(
                "unit_commitment", tmp_path / f"uc-{index}", 1
            )
            environments.append(env)
            env._has_production_price_profile = True
            env.production_price_forecast = np.array([factors[0]], dtype=np.float64)
            env.actual_truth = np.full_like(env.actual_truth, SENTINEL * (index + 1))
            env.deterministic_demand = np.full_like(
                env.deterministic_demand, SENTINEL * (index + 1)
            )
            env.production_price_profile = np.full(3, SENTINEL * (index + 1))
            snapshots.append(make_causal_energy_snapshot("unit_commitment", env))

            def prepare(model, pyo):
                for generator in model.generators:
                    model.u[1, generator].set_value(1.0 if generator == 0 else 0.0)
                    model.p[1, generator].set_value(float(pyo.value(model.P_min[generator])))
                    model.v[1, generator].set_value(1.0 if generator == 0 else 0.0)
                    model.w[1, generator].set_value(1.0 if generator == 0 else 0.0)
                rhs = model.pc[1].expr.args[1]
                expected_generation_cost = factors[0] * sum(
                    float(pyo.value(model.a[g])) * float(pyo.value(model.p[1, g])) ** 2
                    + float(pyo.value(model.b[g])) * float(pyo.value(model.p[1, g]))
                    + float(pyo.value(model.c[g]))
                    for g in model.generators
                )
                assert pyo.value(rhs) == pytest.approx(expected_generation_cost)
                startup = model.suc[1].expr.args[1]
                shutdown = model.sdc[1].expr.args[1]
                assert pyo.value(startup) == pytest.approx(float(pyo.value(model.hot_cost[0])))
                assert pyo.value(shutdown) == pytest.approx(float(pyo.value(model.C_SD[0])))

            solver = _OptimalFakeSolver(prepare)
            agent = UnitCommitmentOptimizationAgent(env, solver=solver)
            observed_actions.append(agent.act(observation))

        _assert_nested_equal(snapshots[0].model_env, snapshots[1].model_env)
        np.testing.assert_array_equal(observed_actions[0], observed_actions[1])
        assert snapshots[0].model_env.production_price_forecast.tolist() == [3.0]
    finally:
        for env in environments:
            env.close()


@pytest.mark.parametrize("env_id", ["UC-v0", "UC-v1"])
def test_unscaled_unit_commitment_accepts_zero_power_when_generators_are_off(
    tmp_path, env_id
):
    env, _observation = _make_energy_env(
        "unit_commitment", tmp_path, 1, unit_commitment_env_id=env_id
    )
    try:
        num_gen = env.num_gen
        action = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
        power_low = np.asarray(env.action_space.low)[num_gen : 2 * num_gen]

        assert not env.scale_action
        assert np.all(power_low <= 0.0)
        assert env.action_space.contains(action)
        _observation, reward, terminated, truncated, _info = env.step(action)
        assert np.isfinite(_as_numpy(reward)).all()
        assert not terminated
        assert not truncated
    finally:
        env.close()


@pytest.mark.parametrize("family", ["gtep", "grid_storage", "unit_commitment"])
@pytest.mark.parametrize("horizon", [1, 3])
def test_native_three_period_gurobi_rollout_when_available(tmp_path, family, horizon):
    pyomo = pytest.importorskip("pyomo.environ")
    solver = pyomo.SolverFactory("gurobi")
    if not solver.available(exception_flag=False):
        pytest.skip("Gurobi is not installed or licensed in this environment")

    agent_types = {
        "gtep": GTEPOptimizationAgent,
        "grid_storage": GridStorageOptimizationAgent,
        "unit_commitment": UnitCommitmentOptimizationAgent,
    }
    env, observation = _make_energy_env(family, tmp_path, horizon)
    try:
        agent = agent_types[family](env, solver="gurobi")
        for period in range(3):
            action = np.asarray(agent.act(observation))
            assert action.shape == env.action_space.shape
            assert np.all(np.isfinite(action))
            assert env.action_space.contains(action)

            observation, reward, terminated, truncated, _info = env.step(action)
            assert np.isfinite(_as_numpy(observation)).all()
            assert np.isfinite(_as_numpy(reward)).all()
            assert bool(_as_numpy(terminated).item()) == (period == 2)
            assert not bool(_as_numpy(truncated).item())
    finally:
        env.close()
