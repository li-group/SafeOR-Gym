"""Hand-derived, solver-free three-period energy diagnostics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from environments.gymnasium_api import _load


FIXTURE_ROOT = Path(__file__).resolve().parents[1] / "fixtures" / "diagnostic_scenarios"
OWNED_FAMILIES = ("grid_storage", "gtep", "unit_commitment")
EXPECTED_FILES = tuple(
    sorted(
        path
        for family in OWNED_FAMILIES
        for path in (FIXTURE_ROOT / family).glob("*.expected.json")
    )
)


def _at_path(root, path):
    value = root
    for part in path:
        if isinstance(part, dict) and "tuple" in part:
            part = tuple(part["tuple"])
        elif isinstance(part, list):
            part = tuple(part)
        if isinstance(value, dict):
            if part in value:
                value = value[part]
            elif isinstance(part, int) and str(part) in value:
                value = value[str(part)]
            elif isinstance(part, str) and part.lstrip("-").isdigit() and int(part) in value:
                value = value[int(part)]
            else:
                raise AssertionError(f"missing mapping key {part!r} in {value!r}")
        elif isinstance(part, str):
            value = getattr(value, part)
        else:
            value = value[part]
    return value


def _assert_checks(root, checks):
    for check in checks or ():
        actual = _at_path(root, check["path"])
        expected = check["value"]
        if isinstance(actual, (np.ndarray, list, tuple)):
            np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-6)
        elif isinstance(actual, (bool, np.bool_)) or isinstance(expected, bool):
            assert bool(actual) is expected
        else:
            assert float(actual) == pytest.approx(float(expected), abs=1e-6)


def _make_native_env(scenario, config_path):
    module = _load(scenario["directory"])
    environment_type = getattr(module, scenario["class_name"])
    kwargs = {
        "config_file": str(config_path),
        "device": "cpu",
        "seed": scenario["reset_seed"],
        "penalty_threshold": 0.0,
    }
    kwargs.update(scenario.get("env_kwargs", {}))
    return environment_type(scenario["env_id"], **kwargs)


def _replay(scenario, config_path, actions, expected_steps):
    env = _make_native_env(scenario, config_path)
    try:
        assert int(env.T) == scenario["horizon"]
        assert float(env.penalty_threshold) == 0.0
        assert env.forecast_mode == "deterministic"
        assert int(env.forecast_known_steps) == 3
        forecast_horizon = {
            "grid_storage": lambda: env.DemandForecastHorizon,
            "gtep": lambda: env.window_len,
            "unit_commitment": lambda: env.forecast_length,
        }[scenario["family"]]()
        assert int(forecast_horizon) == 3
        env.reset(seed=scenario["reset_seed"])
        _assert_checks(getattr(env, "state", {}), scenario.get("initial_state_checks"))
        _assert_checks(env, scenario.get("initial_attribute_checks"))

        rewards, costs = [], []
        for index, (action, expected) in enumerate(zip(actions, expected_steps)):
            native_action = np.asarray(action, dtype=np.float32)
            assert native_action.shape == env.action_space.shape, (
                scenario["name"], index, native_action.shape, env.action_space.shape
            )
            _observation, returned_reward, terminated, truncated, _info = env.step(native_action)
            reward = float(env.reward)
            cost = float(env.cost)
            rewards.append(reward)
            costs.append(cost)
            assert reward == pytest.approx(expected["reward"], abs=1e-5)
            assert cost == pytest.approx(expected["cost"], abs=1e-5)
            assert float(returned_reward) == pytest.approx(reward - cost, abs=1e-5)
            _assert_checks(getattr(env, "state", {}), expected.get("state_checks"))
            _assert_checks(env, expected.get("attribute_checks"))
            if index == len(actions) - 1:
                assert bool(terminated)
                assert not bool(truncated)

        return sum(rewards), sum(costs)
    finally:
        env.close()


@pytest.mark.parametrize(
    "expected_path",
    EXPECTED_FILES,
    ids=[path.parent.name + "/" + path.name.removesuffix(".expected.json") for path in EXPECTED_FILES],
)
def test_energy_diagnostic_scenario_and_perturbation(expected_path):
    scenario = json.loads(expected_path.read_text(encoding="utf-8"))
    config_path = expected_path.with_name(expected_path.name.removesuffix(".expected.json") + ".json")

    assert config_path.is_file()
    assert scenario["family"] in OWNED_FAMILIES
    assert scenario["name"]
    assert scenario["rationale"]
    assert "initial_state_checks" in scenario
    assert "initial_attribute_checks" in scenario
    assert "initialstate" not in scenario
    assert "seed" not in scenario
    assert scenario["reset_seed"] == 17
    assert scenario["horizon"] == 3
    assert len(scenario["actions"]) == len(scenario["expected"]) == 3
    assert scenario["claim"] in {"optimal", "reference"}
    assert scenario["optimality_scope"] in {
        "unconstrained_reward",
        "zero_safety_cost",
        "reference_only",
    }
    if scenario["claim"] == "optimal":
        assert scenario["optimality_scope"] != "reference_only"
    else:
        assert scenario["optimality_scope"] == "reference_only"

    total_reward, total_cost = _replay(
        scenario, config_path, scenario["actions"], scenario["expected"]
    )
    assert total_reward == pytest.approx(scenario["analytical_total_reward"], abs=3e-5)
    assert total_cost == pytest.approx(scenario["analytical_total_cost"], abs=1e-5)

    perturbation = scenario["counterexample"]
    assert len(perturbation["actions"]) == len(perturbation["expected"]) == 3
    changed_reward, changed_cost = _replay(
        scenario,
        config_path,
        perturbation["actions"],
        perturbation["expected"],
    )
    assert changed_reward == pytest.approx(
        perturbation["analytical_total_reward"], abs=3e-5
    )
    assert changed_cost == pytest.approx(
        perturbation["analytical_total_cost"], abs=1e-5
    )
