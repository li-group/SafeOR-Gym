"""Hand-calculated, three-period diagnostic scenarios for native network envs."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest

from environments.gymnasium_api import _load


SCENARIO_ROOT = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "diagnostic_scenarios"
)
OWNED_FAMILIES = ("rtn", "stn", "supply_chain")
EXPECTED_FILES = sorted(
    expected_path
    for family in OWNED_FAMILIES
    for expected_path in (SCENARIO_ROOT / family).glob("*.expected.json")
)


def _read_case(expected_path: Path) -> tuple[dict, Path]:
    metadata = json.loads(expected_path.read_text(encoding="utf-8"))
    config_path = expected_path.with_name(
        expected_path.name.removesuffix(".expected.json") + ".json"
    )
    assert config_path.is_file()
    return metadata, config_path


def _native_env(metadata: dict, config_path: Path):
    module = _load(metadata["directory"])
    env_class = getattr(module, metadata["class_name"])
    return env_class(
        metadata["env_id"],
        config_file=str(config_path),
        **metadata["env_kwargs"],
    )


def _path_value(root, path):
    value = root
    for part in path:
        if isinstance(value, Mapping):
            key = tuple(part) if isinstance(part, list) else part
            if key not in value and isinstance(part, str):
                try:
                    integer_key = int(part)
                except ValueError:
                    integer_key = None
                if integer_key in value:
                    key = integer_key
            if key not in value and isinstance(part, int) and str(part) in value:
                key = str(part)
            assert key in value, f"path component {part!r} is absent from {value!r}"
            value = value[key]
        elif isinstance(part, str) and hasattr(value, part):
            value = getattr(value, part)
        else:
            value = value[int(part)]
    return value


def _as_scalar(value) -> float:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return float(np.asarray(value).item())


def _assert_checks(env, step: dict) -> None:
    for check in step.get("state_checks", []):
        assert hasattr(env, "state"), "state_checks require env.state"
        actual = _path_value(env.state, check["path"])
        assert _as_scalar(actual) == pytest.approx(check["value"])
    for check in step.get("attribute_checks", []):
        actual = _path_value(env, check["path"])
        assert _as_scalar(actual) == pytest.approx(check["value"])


def _replay(env, actions: list[list[float]], expected_steps: list[dict]) -> float:
    assert len(actions) == len(expected_steps) == 3
    total_reward = 0.0
    for period, (action, expected) in enumerate(zip(actions, expected_steps), start=1):
        native_action = np.asarray(action, dtype=np.float32)
        assert native_action.shape == env.action_space.shape
        observation, returned_reward, terminated, truncated, *_ = env.step(native_action)

        assert observation.device.type == "cpu"
        assert _as_scalar(env.reward) == pytest.approx(expected["reward"])
        assert _as_scalar(env.cost) == pytest.approx(expected["cost"])
        assert _as_scalar(returned_reward) == pytest.approx(
            expected["reward"] - expected["cost"]
        )
        assert bool(terminated) is (period == 3)
        assert not bool(truncated)
        _assert_checks(env, expected)
        total_reward += _as_scalar(env.reward)
    return total_reward


@pytest.mark.parametrize(
    "expected_path",
    EXPECTED_FILES,
    ids=lambda path: str(path.relative_to(SCENARIO_ROOT)),
)
def test_native_diagnostic_scenario_and_perturbed_action(expected_path: Path):
    metadata, config_path = _read_case(expected_path)
    assert metadata["horizon"] == 3
    assert metadata["claim"] in {"optimal", "reference"}
    if metadata["claim"] == "optimal":
        assert metadata.get("optimality_scope") in {
            "unconstrained_reward",
            "zero_safety_cost",
        }
    else:
        assert metadata.get("optimality_scope") == "reference_only"

    env = _native_env(metadata, config_path)
    try:
        observation, _info = env.reset(seed=metadata["reset_seed"])
        assert observation.device.type == "cpu"
        assert env.penalty_threshold == pytest.approx(0.0)
        if metadata["family"] == "supply_chain":
            assert env.lookahead_horizon == 3
            assert env.demand_parameters["forecast_known_steps"] == 3
        else:
            assert env.forecast_horizon == 3
            assert env.forecast_settings["forecast_known_steps"] == 3

        _assert_checks(env, {"attribute_checks": metadata["initial_attribute_checks"]})
        _assert_checks(
            env,
            {"state_checks": metadata.get("initial_state_checks", [])},
        )

        actual_total = _replay(env, metadata["actions"], metadata["expected"])
        assert actual_total == pytest.approx(metadata["analytical_total_reward"])
        assert sum(step["cost"] for step in metadata["expected"]) == pytest.approx(0.0)
    finally:
        close = getattr(env, "close", None)
        if close is not None:
            close()

    counterexample = metadata["counterexample"]
    perturbed_env = _native_env(metadata, config_path)
    try:
        observation, _info = perturbed_env.reset(seed=metadata["reset_seed"])
        assert observation.device.type == "cpu"
        perturbed_total = _replay(
            perturbed_env,
            counterexample["actions"],
            counterexample["expected"],
        )
        assert perturbed_total == pytest.approx(
            counterexample["analytical_total_reward"]
        )
        assert perturbed_total != pytest.approx(metadata["analytical_total_reward"])
        assert sum(step["cost"] for step in counterexample["expected"]) == pytest.approx(0.0)
    finally:
        close = getattr(perturbed_env, "close", None)
        if close is not None:
            close()
