"""Surplus-charge, physical-demand, and process-oracle parity checks."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyomo.environ as pyo
import pytest
import torch
from pyomo.core.expr.calculus.derivatives import Modes, differentiate

from algorithms.milp_agents import ASUMILPAgent, BlendingMILPAgent, GASUMILPAgent
from algorithms.optimization_agents.process_forecast_bridge import (
    _asu_namespace,
    _gasu_namespace,
)
from environments.batched_native import make_batched_from_native
from environments.gymnasium_api import FAMILIES, _load, _process_generator


ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures" / "process"
CONFIGS = {
    "asu": "asu_tiny.json",
    "gasu": "gasu_tiny.json",
    "blending": "blending_tiny.json",
}
_MISSING = object()


def _config_path(tmp_path: Path, family: str, charge=_MISSING) -> Path:
    config = json.loads((FIXTURES / CONFIGS[family]).read_text(encoding="utf-8"))
    if charge is not _MISSING:
        config["surplus_charge"] = charge
    path = tmp_path / f"{family}-{len(list(tmp_path.iterdir()))}.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def _make_env(family: str, path: Path):
    directory, class_name, env_id, _ = FAMILIES[family]
    env = getattr(_load(directory), class_name)(env_id, config_file=str(path), device="cpu")
    env.reset(seed=11)
    return env


def _scalar(value) -> float:
    if hasattr(value, "detach"):
        return float(value.detach().cpu().item())
    return float(np.asarray(value).item())


@pytest.mark.parametrize("family", ("asu", "gasu", "blending"))
def test_surplus_charge_defaults_to_zero_and_rejects_invalid_values(family, tmp_path):
    env = _make_env(family, _config_path(tmp_path, family))
    assert env.surplus_charge == 0.0

    for invalid in (True, -0.1, float("nan"), "not-a-number"):
        path = _config_path(tmp_path, family, invalid)
        with pytest.raises(ValueError, match="surplus_charge must be a finite nonnegative number"):
            _make_env(family, path)


def test_asu_terminal_charge_matches_batched_and_only_applies_at_episode_end(tmp_path):
    charge = 2.0
    directory, _, _, generator = FAMILIES["asu"]
    config = _process_generator(directory, generator)("xxs", seed=2, forecast_mode="deterministic")
    for series in config["benchmark"]["demand_profile"].values():
        series[:] = [0.0] * len(series)
    off_path, on_path = tmp_path / "asu-off.json", tmp_path / "asu-on.json"
    off_path.write_text(json.dumps(config), encoding="utf8")
    on_path.write_text(json.dumps(dict(config, surplus_charge=charge)), encoding="utf8")
    native, control = _make_env("asu", on_path), _make_env("asu", off_path)
    batched = make_batched_from_native(
        native, family="asu", num_envs=1, device="cpu", preserve_native_forecasts=False
    )
    action = np.zeros(native.row_liqprod, dtype=np.float32)

    for period in range(native.T):
        _obs, native_return, terminated, _truncated, info = native.step(action)
        _control_obs, _control_return, _control_terminated, _control_truncated, _ = control.step(action)
        _batch_obs, batch_reward, _batch_terminated, _batch_truncated, batch_info = batched.step(
            torch.as_tensor(action[None, :])
        )
        terminal = period + 1 == native.T
        expected_charge = charge * float(np.maximum(native.IV, 0.0).sum()) if terminal else 0.0
        assert info["surplus_charge"] == pytest.approx(expected_charge)
        assert _scalar(batch_info["surplus_charge"][0]) == pytest.approx(expected_charge)
        assert info["unmet_demand"] == pytest.approx(_scalar(batch_info["unmet_demand"][0]))
        assert _scalar(native_return) == pytest.approx(
            _scalar(batch_reward[0] - batch_info["cost"][0]), abs=2e-5
        )
        assert native.reward == pytest.approx(control.reward - expected_charge, abs=2e-5)
        assert _scalar(terminated) == terminal
    assert expected_charge > 0.0


def test_gasu_charge_and_unmet_use_pre_sanitization_transition_supply(tmp_path):
    charge = 2.5
    path = _config_path(tmp_path, "gasu", charge)
    native = _make_env("gasu", path)
    native.T = 1
    batched = make_batched_from_native(
        native, family="gasu", num_envs=1, device="cpu", preserve_native_forecasts=False
    )

    # C2 is not eligible for maintenance. The native transition still scores
    # its submitted production quantity before sanitizing next compressor state.
    action = np.array([0, 1, 0, 1, 1, 0, 0], dtype=np.float32)
    _obs, native_return, _terminated, _truncated, info = native.step(action)
    _batch_obs, batch_reward, _term, _trunc, batch_info = batched.step(
        torch.as_tensor(action[None, :])
    )
    assert info["unmet_demand"] == pytest.approx(10.0)
    assert info["surplus_charge"] == pytest.approx(0.0)
    assert native.reward == pytest.approx(-32.0 / 750)
    assert _scalar(native_return) == pytest.approx(
        _scalar(batch_reward[0] - batch_info["cost"][0]), abs=2e-5
    )
    assert _scalar(batch_info["unmet_demand"][0]) == pytest.approx(10.0)

    # A separate transition checks positive over-delivery charge.
    second = _make_env("gasu", path)
    second.T = 1
    second_batch = make_batched_from_native(
        second, family="gasu", num_envs=1, device="cpu", preserve_native_forecasts=False
    )
    excess_action = np.array([0, 0, 0, 1, 1, 1, 1], dtype=np.float32)
    _obs, _reward, _term, _trunc, excess_info = second.step(excess_action)
    _obs, _reward, _term, _trunc, excess_batch_info = second_batch.step(
        torch.as_tensor(excess_action[None, :])
    )
    expected = charge * second.max_purchase_quantity
    assert excess_info["surplus_charge"] == pytest.approx(expected)
    assert _scalar(excess_batch_info["surplus_charge"][0]) == pytest.approx(expected)
    assert excess_info["unmet_demand"] == pytest.approx(0.0)


def _blend_action(env, quantities):
    raw = np.full(len(env.mapping_act), -1.0, dtype=np.float32)
    for index, path in env.mapping_act:
        key = tuple(path)
        amount = float(quantities.get(key, 0.0))
        if path[0] == "tau":
            limit = float(env.tau0[path[1]].get(str(env.t), 0.0))
        elif path[0] == "delta":
            limit = float(env.delta0[path[1]].get(str(env.t), 0.0))
        else:
            limit = float(env.MAXFLOW)
        if amount:
            assert limit > 0.0
            raw[index] = 2.0 * amount / limit - 1.0
    return raw


def test_blending_charges_all_terminal_owned_material_in_native_and_batch(tmp_path):
    charge = 3.0
    path = _config_path(tmp_path, "blending", charge)
    config = json.loads(path.read_text(encoding="utf8"))
    config["env_init_cfgs"]["benchmark"] = {"forecast_mode": "deterministic"}
    path.write_text(json.dumps(config), encoding="utf8")
    native = _make_env("blending", path)
    batched = make_batched_from_native(
        native, family="blending", num_envs=1, device="cpu", preserve_native_forecasts=False
    )
    actions = (
        _blend_action(
            native,
            {("tau", "s1"): 2.0, ("source_blend", "s1", "j1"): 1.0},
        ),
        _blend_action(native, {("blend_demand", "j1", "p1"): 1.0}),
    )

    for period, action in enumerate(actions):
        _obs, native_return, terminated, _truncated, info = native.step(action)
        _obs, batch_reward, _term, _trunc, batch_info = batched.step(
            torch.as_tensor(action[None, :])
        )
        expected = 0.0 if period == 0 else charge * 2.0
        assert info["surplus_charge"] == pytest.approx(expected)
        assert _scalar(batch_info["surplus_charge"][0]) == pytest.approx(expected)
        assert info["unmet_demand"] == pytest.approx(0.0 if period == 0 else 2.0)
        assert _scalar(batch_info["unmet_demand"][0]) == pytest.approx(info["unmet_demand"])
        assert _scalar(native_return) == pytest.approx(
            _scalar(batch_reward[0] - batch_info["cost"][0]), abs=2e-5
        )
        assert _scalar(terminated) == (period == 1)

    assert native.state["sources"]["s1"] == pytest.approx(1.0)
    assert native.state["blenders"]["j1"] == pytest.approx(0.0)
    assert native.state["demands"]["p1"] == pytest.approx(1.0)


def test_process_oracle_models_and_scorers_include_surplus_charge(tmp_path):
    charge = 2.0
    asu = _make_env("asu", _config_path(tmp_path, "asu", charge))
    asu.T = 24
    asu.IV[0] = 4.0
    asu_snapshot, asu_data = ASUMILPAgent(asu)._capture_snapshot()
    asu_model = ASUMILPAgent._build_model(asu_data)
    asu_derivative = differentiate(
        asu_model.obj.expr,
        wrt=asu_model.inventory[0, asu_snapshot.horizon],
        mode=Modes.reverse_symbolic,
    )
    assert asu_data["surplus_charge"] == charge
    assert pyo.value(asu_derivative) == pytest.approx(-charge)

    gasu = _make_env("gasu", _config_path(tmp_path, "gasu", charge))
    gasu.T = 1
    gasu_snapshot, gasu_data = GASUMILPAgent(gasu)._capture_snapshot()
    gasu_data["penalty_threshold"] = 100.0
    gasu_model, _arcs = GASUMILPAgent._build_model(gasu_data)
    gasu_derivative = differentiate(
        gasu_model.obj.expr,
        wrt=gasu_model.surplus[0],
        mode=Modes.reverse_symbolic,
    )
    manual_plan = np.array([0, 0, 0, 1, 1, 1, 1], dtype=np.float32)
    gasu_reward, gasu_safety = GASUMILPAgent._independently_score(
        gasu_data, manual_plan[None, :]
    )
    expected_gasu_charge = charge * gasu.max_purchase_quantity
    assert gasu_snapshot.data["surplus_charge"] == charge
    assert pyo.value(gasu_derivative) == pytest.approx(-charge)
    assert gasu_safety == pytest.approx(0.0)
    gasu_free, _ = GASUMILPAgent._independently_score(dict(gasu_data, surplus_charge=0.0), manual_plan[None, :])
    assert gasu_free - gasu_reward == pytest.approx(expected_gasu_charge)

    blending = _make_env("blending", _config_path(tmp_path, "blending", charge))
    blending.state["sources"]["s1"] = 2.0
    blending_snapshot, blending_data = BlendingMILPAgent(blending)._capture_snapshot()
    blending_model = BlendingMILPAgent._build_model(blending_data)
    terminal = blending_snapshot.horizon
    for variable in (
        blending_model.si["s1", terminal],
        blending_model.bi["j1", terminal],
        blending_model.di["p1", terminal],
    ):
        derivative = differentiate(
            blending_model.obj.expr,
            wrt=variable,
            mode=Modes.reverse_symbolic,
        )
        assert pyo.value(derivative) == pytest.approx(-charge)
    plan = [
        {
            "source": {("s1", "j1"): 1.0},
            "blend": {},
            "demand": {("j1", "p1"): 0.0},
            "buy": {"s1": 0.0},
            "sell": {"p1": 0.0},
        },
        {
            "source": {("s1", "j1"): 0.0},
            "blend": {},
            "demand": {("j1", "p1"): 1.0},
            "buy": {"s1": 0.0},
            "sell": {"p1": 0.0},
        },
    ]
    blending_score, blending_safety = BlendingMILPAgent._independently_score(
        blending_data, plan
    )
    blending_free, _ = BlendingMILPAgent._independently_score(dict(blending_data, surplus_charge=0.0), plan)
    assert blending_safety == pytest.approx(0.0)
    assert blending_free - blending_score == pytest.approx(2.0 * charge)


def test_asu_forecast_bridge_only_charges_when_public_window_reaches_real_end():
    from gymnasium.spaces import Box

    env = SimpleNamespace(
        _benchmark_mode=True,
        benchmark_config={"period_hours": 1, "episode_horizon": 5, "forecast_horizon": 2},
        current_hour=0,
        T=5,
        forecast_horizon=2,
        products=["LIN", "LOX", "LAR"],
        extreme_points_liqp=np.ones((1, 3)),
        row_liqprod=1,
        IV_u={"LIN": 10, "LOX": 10, "LAR": 10},
        fixed_cost=1.0,
        unit_prod_cost=1.0,
        surplus_charge=4.0,
        action_space=Box(0.0, 1.0, shape=(1,), dtype=np.float32),
    )
    observation = {
        "electricity_prices": np.array([1.0, 1.0]),
        "demand": np.zeros((3, 2)),
        "IV": np.zeros(3),
    }
    forecast_namespace = _asu_namespace(env, observation)
    assert forecast_namespace.surplus_charge == 4.0
    assert forecast_namespace._terminal_surplus_charge_enabled is False
    assert not hasattr(forecast_namespace, "_episode_exogenous")

    env.current_hour = 3
    terminal_namespace = _asu_namespace(env, observation)
    assert terminal_namespace._terminal_surplus_charge_enabled is True

    gasu_env = SimpleNamespace(
        current_day=0,
        T=3,
        state_horizon=2,
        compressors={
            "c1": SimpleNamespace(
                capacity=4.0, specific_energy=1.0, mttf=5, mttr=2, mntr=1
            )
        },
        max_purchase_quantity=10.0,
        external_purchase_price=1.0,
        Penalty_maint_duration=1.0,
        Penalty_maint_failure_time=1.0,
        Penalty_early_maint=1.0,
        Penalty_ramp=1.0,
        Penalty_demand=1.0,
        penalty_threshold=0.0,
        surplus_charge=4.0,
        action_space=Box(0.0, 1.0, shape=(3,), dtype=np.float32),
    )
    gasu_observation = {
        "demand": np.array([3.0, 4.0]),
        "electricity_price": np.array([1.0, 1.0]),
        "TLCM": np.array([0.0]),
        "TSLM": np.array([1.0]),
        "CDM": np.array([1.0]),
    }
    gasu_namespace = _gasu_namespace(gasu_env, gasu_observation)
    assert gasu_namespace.surplus_charge == 4.0
    assert gasu_namespace.demand_array.tolist() == [3.0, 4.0]


def test_blending_rolling_objective_adds_writeoff_only_at_actual_horizon(
    tmp_path, monkeypatch
):
    import algorithms.optimization_agents.blending_agent as rolling_module
    from algorithms.optimization_agents.blending_agent import BlendingRollingOptimizationAgent

    observed = []

    class InspectingSolver:
        def __init__(self, _solver):
            pass

        def solve(self, model, *, tee=False):
            del tee
            source_inventory = differentiate(
                model.obj.expr,
                wrt=model.source_inv["s1", model.timestamps_inv.last()],
                mode=Modes.reverse_symbolic,
            )
            blender_inventory = differentiate(
                model.obj.expr,
                wrt=model.blend_inv["j1", model.timestamps_inv.last()],
                mode=Modes.reverse_symbolic,
            )
            demand_inventory = differentiate(
                model.obj.expr,
                wrt=model.demand_inv["p1", model.timestamps_inv.last()],
                mode=Modes.reverse_symbolic,
            )
            observed.append(
                tuple(pyo.value(item) for item in (source_inventory, blender_inventory, demand_inventory))
            )
            for variable in model.component_data_objects(pyo.Var):
                if variable.value is None:
                    variable.set_value(0.0)

    monkeypatch.setattr(rolling_module, "ValidatingSolver", InspectingSolver)
    for episode_horizon, expected_derivative in ((2, -3.0), (3, 0.0)):
        path = _config_path(tmp_path, "blending", 3.0)
        config = json.loads(path.read_text(encoding="utf-8"))
        fields = config["env_init_cfgs"]
        fields["T"] = episode_horizon
        fields["window_len"] = 2
        path.write_text(json.dumps(config), encoding="utf-8")
        env = _make_env("blending", path)
        agent = BlendingRollingOptimizationAgent(env, solver_name="unused")
        agent._solve(env.flatt_state)
        assert observed[-1] == pytest.approx((expected_derivative,) * 3)
