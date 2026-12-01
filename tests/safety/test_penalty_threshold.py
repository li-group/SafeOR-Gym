"""Focused contracts for configurable native penalty deadbands."""

from __future__ import annotations

import importlib.util
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
import torch

from environments.diagnostics import EpisodeDiagnostics
from environments.gymnasium_api import SafeORGymnasiumEnv
from environments.penalties import (
    penalty_threshold_from_config,
    threshold_violation,
    validate_penalty_threshold,
)
from environments.tensor_env import BatchedTensorEnv, TensorEnvSpec


ROOT = Path(__file__).resolve().parents[2]
ENV_ROOT = ROOT / "environments" / "envs"
FIXTURES = ROOT / "tests" / "fixtures" / "process"
ASU_DIR = "Production Scheduling in Air Separation Unit (ASUEnv)"
GASU_DIR = "Integrated scheduling and maintenance (SchedMaintEnv)"
BLEND_DIR = "Multiperiod Blending Problem(BlendingEnv)"


@contextmanager
def _native_import_path(directory: str):
    env_dir = ENV_ROOT / directory
    sentinel = object()
    prior_utils = sys.modules.pop("utils", sentinel)
    sys.path.insert(0, str(env_dir))
    try:
        yield env_dir
    finally:
        sys.path.remove(str(env_dir))
        sys.modules.pop("utils", None)
        if prior_utils is not sentinel:
            sys.modules["utils"] = prior_utils


def _load_native(directory: str, class_name: str):
    import environments  # noqa: F401

    module_name = "safeor_threshold_" + str(abs(hash((directory, class_name))))
    with _native_import_path(directory) as env_dir:
        spec = importlib.util.spec_from_file_location(module_name, env_dir / "gym_env.py")
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load native environment from {env_dir}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    return getattr(module, class_name)


def test_threshold_helper_gates_full_component_magnitudes_strictly():
    assert threshold_violation(0.49, 0.5) == 0.0
    assert threshold_violation(0.5, 0.5) == 0.0
    assert threshold_violation(0.51, 0.5) == pytest.approx(0.51)
    np.testing.assert_allclose(
        threshold_violation(np.array([0.49, 0.5, 0.51]), 0.5),
        [0.0, 0.0, 0.51],
    )


@pytest.mark.parametrize("value", [-1.0, np.nan, np.inf, -np.inf])
def test_threshold_validation_rejects_negative_or_nonfinite_values(value):
    with pytest.raises(ValueError, match="penalty_threshold"):
        validate_penalty_threshold(value)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_threshold_helper_rejects_nonfinite_violation_magnitudes(value):
    with pytest.raises(ValueError, match="violation magnitude"):
        threshold_violation(value, 0.0)


def test_config_threshold_precedence_and_nested_benchmark_support():
    config = {
        "penalty_threshold": 1.0,
        "env_init_cfgs": {
            "penalty_threshold": 2.0,
            "benchmark": {"penalty_threshold": 3.0},
        },
        "benchmark": {"penalty_threshold": 4.0},
    }
    assert penalty_threshold_from_config(config) == 1.0
    assert penalty_threshold_from_config(config, explicit=0.5) == 0.5
    assert penalty_threshold_from_config({"env_init_cfgs": {"benchmark": {"penalty_threshold": 3.0}}}) == 3.0
    assert penalty_threshold_from_config({}) == 0.0


def test_asu_deadband_is_per_product_and_does_not_disable_inventory_repair():
    env_type = _load_native(ASU_DIR, "ASUEnv")
    env = env_type(
        "ASU1", config_file=str(FIXTURES / "asu_tiny.json"), device="cpu", penalty_threshold=0.5
    )
    env.demand_today = np.array([10.0, 0.0, 0.0])
    assert env.compute_demand_cost(np.array([9.6, 0.0, 0.0])) == 0.0
    assert env.compute_demand_cost(np.array([9.5, 0.0, 0.0])) == 0.0
    assert env.compute_demand_cost(np.array([9.4, 0.0, 0.0])) == pytest.approx(12.0)

    env.IV = env.iv_high + np.array([0.4, 0.0, 0.0])
    assert env.compute_inventory_penalty() == 0.0
    env.sanitize_action(0.0)
    np.testing.assert_allclose(env.IV, env.iv_high)


def test_blending_deadband_gates_residual_not_fixed_penalty_coefficient():
    env_type = _load_native(BLEND_DIR, "BlendEnv")
    env = env_type(
        "Blending-simple",
        config_file=str(FIXTURES / "blending_tiny.json"),
        device="cpu",
        penalty_threshold=0.5,
    )
    env.eps = 0.0
    env.state["sources"]["s1"] = 0.0
    env.pens_step = {key: 0 for key in env.env_spec_log}

    def source_cost(quantity):
        action = {
            "tau": {"s1": quantity},
            "source_blend": {"s1": {"j1": 0.0}},
        }
        return env.compute_cost_source_inv_bounds_sanitize_action(action)[1]

    assert source_cost(2.4) == 0.0
    assert source_cost(2.5) == 0.0
    assert source_cost(2.6) == pytest.approx(env.B * (env.L0_pen + 0.6))


def test_gasu_configurable_demand_deadband_under_equal_and_over_cases(tmp_path):
    config = json.loads((FIXTURES / "gasu_tiny.json").read_text(encoding="utf-8"))
    config["penalty_threshold"] = 0.5
    path = tmp_path / "gasu-threshold.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    env_type = _load_native(GASU_DIR, "GASU")
    env = env_type("GASU-v0", config_file=str(path), device="cpu")
    assert env.penalty_threshold == 0.5

    def demand_cost(gap):
        action = {
            "production_rate": np.array([1.0, 1.0, 1.0 - gap / 10.0]),
            "external_purchase": np.array([0.0]),
        }
        return env.demand_penalty(action)

    assert demand_cost(0.4) == 0.0
    assert demand_cost(0.5) == 0.0
    assert demand_cost(0.6) == pytest.approx(env.Penalty_demand * 0.6)


def test_gasu_early_maintenance_deadband_preserves_legacy_charge_and_oracle_rule():
    env_type = _load_native(GASU_DIR, "GASU")
    env = env_type("GASU-v0", config_file=str(FIXTURES / "gasu_tiny.json"), device="cpu")
    env.state["TLCM"] = np.array([0.0, 0.0, 0.0])
    env.state["TSLM"] = np.array([1.0, 0.0, 0.0])
    env.state["CDM"] = np.array([0, 1, 1])
    action = {"maintenance_action": np.array([1, 0, 0])}
    assert env.early_maintenance_penalty(action) == pytest.approx(
        env.Penalty_early_maint
    )

    env.penalty_threshold = 1.0
    assert env.early_maintenance_penalty(action) == 0.0

    from algorithms.milp_agents.gasu_agent import _zero_safety_transition

    compressor = {"mttf": 50, "mttr": 2, "mntr": 10}
    assert _zero_safety_transition((0.0, 1.0, 0), 1, compressor, 0.0) is None
    # The native sanitizer rejects maintenance while CDM is zero and TLCM is
    # zero, regardless of whether the penalty is inside the configured band.
    assert _zero_safety_transition((0.0, 1.0, 0), 1, compressor, 1.0) == (0.0, 2.0, 0)


@pytest.mark.parametrize(
    "directory,class_name,fixture_name",
    [
        (ASU_DIR, "ASUEnv", "asu_tiny.json"),
        (GASU_DIR, "GASU", "gasu_tiny.json"),
        (BLEND_DIR, "BlendEnv", "blending_tiny.json"),
    ],
)
@pytest.mark.parametrize("threshold", [-0.1, np.nan, np.inf])
def test_native_process_environments_reject_invalid_thresholds(
    directory, class_name, fixture_name, threshold
):
    env_type = _load_native(directory, class_name)
    with pytest.raises(ValueError, match="penalty_threshold"):
        env_type(
            "threshold-validation",
            config_file=str(FIXTURES / fixture_name),
            device="cpu",
            penalty_threshold=threshold,
        )


def test_formal_api_keeps_raw_cost_and_reports_effective_cost_separately(monkeypatch):
    env_type = _load_native(GASU_DIR, "GASU")
    native = env_type(
        "GASU-v0", config_file=str(FIXTURES / "gasu_tiny.json"), device="cpu"
    )
    env = SafeORGymnasiumEnv(native, family="gasu", numerical_cost_tolerance=1e-5)
    native_step = native.step

    def step_with_tiny_cost(action):
        result = native_step(action)
        native.cost = 5e-6
        return result

    monkeypatch.setattr(native, "step", step_with_tiny_cost)
    env.reset(seed=11)
    action = np.zeros(native.action_space.shape, dtype=np.float32)
    _, _, _, _, info = env.step(action)

    assert 0.0 < info["cost"] < 1e-5
    assert info["diagnostics"]["episode_cost"] == 0.0
    assert info["diagnostics"]["raw_episode_cost"] == info["cost"]
    assert info["diagnostics"]["effective_episode_cost"] == 0.0
    assert info["diagnostics"]["violation_count"] == 0


def test_episode_diagnostics_exclude_only_subtolerance_steps_from_effective_metrics():
    diagnostics = EpisodeDiagnostics(numerical_cost_tolerance=1e-5)
    diagnostics.reset(np.array([0.0]))
    small = diagnostics.update(
        reward=0.0,
        cost=5e-6,
        observation=np.array([0.0]),
        action=np.array([0.0]),
        action_low=np.array([-1.0]),
        action_high=np.array([1.0]),
    )
    assert small["raw_episode_cost"] == pytest.approx(5e-6)
    assert small["effective_episode_cost"] == 0.0
    assert small["violation_count"] == 0

    large = diagnostics.update(
        reward=0.0,
        cost=2e-5,
        observation=np.array([0.0]),
        action=np.array([0.0]),
        action_low=np.array([-1.0]),
        action_high=np.array([1.0]),
    )
    assert large["raw_episode_cost"] == pytest.approx(2.5e-5)
    assert large["effective_episode_cost"] == pytest.approx(2e-5)
    assert large["episode_cost"] == pytest.approx(2e-5)
    assert large["violation_count"] == 1
    assert large["violation_magnitude_mean"] == pytest.approx(1e-5)


def test_diagnostics_cost_limit_and_pareto_use_effective_cost():
    diagnostics = EpisodeDiagnostics(cost_limit=1e-5, numerical_cost_tolerance=1e-5)
    diagnostics.reset(np.array([0.0]))
    for _ in range(2):
        snapshot = diagnostics.update(
            reward=0.0,
            cost=6e-6,
            observation=np.array([0.0]),
            action=np.array([0.0]),
            action_low=np.array([-1.0]),
            action_high=np.array([1.0]),
        )
    assert snapshot["raw_episode_cost"] == pytest.approx(1.2e-5)
    assert snapshot["episode_cost"] == 0.0
    assert snapshot["cost_limit_exceeded"] is False
    assert snapshot["raw_cost_limit_exceeded"] is True

    from environments.diagnostics import build_pareto_report

    report = {
        row.policy: row
        for row in build_pareto_report(
            [
                {
                    "policy": "higher-reward",
                    "episode_reward": 10.0,
                    "episode_cost": 0.2,
                    "effective_episode_cost": 0.2,
                    "raw_episode_cost": 0.2,
                    "violation_rate": 0.0,
                    "violation_magnitude_mean": 0.0,
                    "feasible": True,
                },
                {
                    "policy": "noise-lowered-raw",
                    "episode_reward": 9.0,
                    "episode_cost": 0.1,
                    "effective_episode_cost": 0.2,
                    "raw_episode_cost": 0.1,
                    "violation_rate": 0.0,
                    "violation_magnitude_mean": 0.0,
                    "feasible": True,
                },
            ]
        )
    }
    assert report["higher-reward"].pareto_optimal
    assert not report["noise-lowered-raw"].pareto_optimal


@pytest.mark.parametrize("cost", [-1.0, np.nan, np.inf, -np.inf])
def test_episode_diagnostics_reject_invalid_costs(cost):
    metrics = EpisodeDiagnostics()
    with pytest.raises(ValueError, match="cost must be finite and nonnegative"):
        metrics.update(
            reward=0.0,
            cost=cost,
            observation=np.array([0.0]),
            action=np.array([0.0]),
            action_low=np.array([-1.0]),
            action_high=np.array([1.0]),
        )


def test_tensor_deadband_gates_components_without_changing_action_clipping():
    t = lambda values: torch.tensor(values, dtype=torch.float64)
    spec = TensorEnvSpec(
        family="threshold-test",
        horizon=3,
        forecast_horizon=1,
        initial_state=t([0.0]),
        state_low=t([-10.0]),
        state_high=t([10.0]),
        action_low=t([0.0]),
        action_high=t([1.0]),
        transition=t([[0.0]]),
        control=t([[0.0]]),
        exogenous_effect=t([[0.0]]),
        service=t([[0.0]]),
        state_value=t([0.0]),
        action_cost=t([0.0]),
        action_quadratic_cost=t([0.0]),
        exogenous=t([[0.0]] * 3),
    )
    env = BatchedTensorEnv(spec, num_envs=1, penalty_threshold=0.5)
    env.reset(seed=1)
    costs = []
    for excess in (0.4, 0.5, 0.6):
        result = env.step(t([[1.0 + excess]]))
        costs.append(float(result.cost.item()))
        assert result.state.physical.item() == 0.0
    assert costs == pytest.approx([0.0, 0.0, 0.6])
    stats = env.diagnostics()
    assert stats["raw_episode_cost"].item() == pytest.approx(0.6)
    assert stats["effective_episode_cost"].item() == pytest.approx(0.6)
    assert stats["episode_cost"].item() == pytest.approx(0.6)

    raw_env = BatchedTensorEnv(
        spec,
        num_envs=1,
        penalty_threshold=0.0,
        numerical_cost_tolerance=1e-5,
    )
    raw_env.reset(seed=1)
    first = raw_env.step(t([[1.0 + 5e-6]]))
    assert first.cost.item() == pytest.approx(5e-6, abs=1e-10)
    assert raw_env.diagnostics()["effective_episode_cost"].item() == 0.0
    raw_env.step(t([[1.0 + 2e-5]]))
    stats = raw_env.diagnostics()
    assert stats["raw_episode_cost"].item() == pytest.approx(2.5e-5, abs=1e-10)
    assert stats["effective_episode_cost"].item() == pytest.approx(2e-5, abs=1e-10)
    assert stats["violation_count"].item() == 1
