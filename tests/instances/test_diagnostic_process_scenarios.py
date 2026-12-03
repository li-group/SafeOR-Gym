"""Native, solver-free replay checks for hand-derived process diagnostics."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest

from environments.gymnasium_api import _load


FIXTURE_ROOT = Path(__file__).resolve().parents[1] / "fixtures" / "diagnostic_scenarios"
SCENARIOS = sorted(
    path
    for family in ("asu", "blending", "gasu")
    for path in (FIXTURE_ROOT / family).glob("*.expected.json")
)
VALID_OPTIMALITY_SCOPES = {
    "unconstrained_reward",
    "zero_safety_cost",
    "reference_only",
}
ATOL = 1e-5


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _config_path(expected_path: Path) -> Path:
    suffix = ".expected.json"
    assert expected_path.name.endswith(suffix)
    return expected_path.with_name(expected_path.name[: -len(suffix)] + ".json")


def _resolve_path(root, path):
    value = root
    for key in path:
        if isinstance(value, Mapping):
            if key in value:
                value = value[key]
            elif str(key) in value:
                value = value[str(key)]
            elif isinstance(key, str) and key.lstrip("-").isdigit() and int(key) in value:
                value = value[int(key)]
            else:
                raise AssertionError(f"Path component {key!r} is absent from mapping")
        elif isinstance(key, str) and not isinstance(value, (list, tuple, np.ndarray)):
            value = getattr(value, key)
        else:
            value = value[int(key)]
    return value


def _assert_value(actual, expected, *, path: str) -> None:
    if hasattr(actual, "detach"):
        actual = actual.detach().cpu().numpy()
    np.testing.assert_allclose(
        np.asarray(actual, dtype=float),
        np.asarray(expected, dtype=float),
        atol=ATOL,
        rtol=0,
        err_msg=path,
    )


def _assert_checks(root, checks, *, label: str) -> None:
    for check in checks:
        actual = _resolve_path(root, check["path"])
        _assert_value(actual, check["value"], path=f"{label}: {check['path']}")


def _new_native_env(expected_path: Path, expected: dict):
    config_path = _config_path(expected_path)
    config = _read_json(config_path)
    assert config_path.is_file()
    assert config.get("penalty_threshold", 0) == 0
    if expected["family"] == "blending":
        benchmark = config["env_init_cfgs"]["benchmark"]
    else:
        benchmark = config["benchmark"]
    assert benchmark["forecast_mode"] == "deterministic"
    assert benchmark["forecast_horizon"] == 3
    assert benchmark["known_steps"] == 3
    assert benchmark["forecast"]["known_steps"] == 3

    module = _load(expected["directory"])
    env_type = getattr(module, expected["class_name"])
    env = env_type(
        expected["env_id"],
        config_file=str(config_path),
        **expected["env_kwargs"],
    )
    env.reset(seed=expected["reset_seed"])
    _assert_checks(env.state, expected["initial_state_checks"], label="initial state")
    _assert_checks(
        env,
        expected["initial_attribute_checks"],
        label="initial environment",
    )
    return env


def _replay(expected_path: Path, expected: dict, rollout: dict, *, label: str) -> None:
    actions = rollout["actions"]
    steps = rollout["expected"]
    assert len(actions) == len(steps) == expected["horizon"] == 3
    env = _new_native_env(expected_path, expected)
    rewards = []
    costs = []
    try:
        for index, (values, target) in enumerate(zip(actions, steps, strict=True)):
            action = np.asarray(values, dtype=np.float32)
            assert action.shape == env.action_space.shape, (
                f"{label} step {index}: fixture action has shape {action.shape}, "
                f"native action space is {env.action_space.shape}"
            )
            assert env.action_space.contains(action), f"{label} step {index}: invalid action"

            _, _, terminated, truncated, _ = env.step(action)
            if hasattr(terminated, "detach"):
                terminated = terminated.detach().cpu().item()
            if hasattr(truncated, "detach"):
                truncated = truncated.detach().cpu().item()
            assert bool(terminated) is (index == 2), (
                f"{label} step {index}: only the third native transition terminates"
            )
            assert not bool(truncated), f"{label} step {index}: unexpected truncation"
            reward = float(env.reward)
            cost = float(env.cost)
            rewards.append(reward)
            costs.append(cost)
            assert reward == pytest.approx(target["reward"], abs=ATOL), (
                f"{label} step {index} economic reward"
            )
            assert cost == pytest.approx(target["cost"], abs=ATOL), (
                f"{label} step {index} native safety cost"
            )
            _assert_checks(env.state, target.get("state_checks", []), label=f"{label} state[{index}]")
            _assert_checks(env, target.get("attribute_checks", []), label=f"{label} env[{index}]")

        assert sum(rewards) == pytest.approx(
            rollout["analytical_total_reward"], abs=ATOL
        ), f"{label} analytical economic reward total"
        assert sum(costs) == pytest.approx(
            rollout["analytical_total_cost"], abs=ATOL
        ), f"{label} analytical safety-cost total"
    finally:
        env.close()


@pytest.mark.parametrize(
    "expected_path",
    SCENARIOS,
    ids=[f"{path.parent.name}/{path.name.removesuffix('.expected.json')}" for path in SCENARIOS],
)
def test_process_hand_derived_scenarios_and_perturbations(expected_path: Path) -> None:
    expected = _read_json(expected_path)
    assert expected["family"] in {"asu", "blending", "gasu"}
    assert expected["horizon"] == 3
    assert expected["reset_seed"] == 17
    assert expected["claim"] in {"optimal", "reference"}
    assert expected["optimality_scope"] in VALID_OPTIMALITY_SCOPES
    if expected["claim"] == "optimal":
        assert expected["optimality_scope"] in {
            "unconstrained_reward",
            "zero_safety_cost",
        }
        assert expected.get("optimality_rationale")

    _replay(expected_path, expected, expected, label="baseline")
    _replay(
        expected_path,
        expected,
        expected["counterexample"],
        label="perturbed action",
    )


def test_blending_full_withdrawal_of_off_spec_batch_should_charge_quality_cost(
    tmp_path: Path,
) -> None:
    """A full shipment is charged against the batch's pre-withdrawal quality."""

    expected_path = FIXTURE_ROOT / "blending" / "retained_off_spec_quality.expected.json"
    expected = _read_json(expected_path)
    config_path = _config_path(expected_path)
    config = _read_json(config_path)
    fields = config["env_init_cfgs"]
    fields["delta0"]["p1"]["2"] = 1
    fields["delta0"]["p1"]["3"] = 1
    fields["benchmark"]["demand_profile"] = [0, 0, 1, 1]
    probe_config_path = tmp_path / "blending_full_off_spec_withdrawal.json"
    probe_config_path.write_text(json.dumps(config), encoding="utf-8")

    module = _load(expected["directory"])
    env_type = getattr(module, expected["class_name"])
    env = env_type(
        expected["env_id"],
        config_file=str(probe_config_path),
        **expected["env_kwargs"],
    )
    try:
        env.reset(seed=expected["reset_seed"])
        actions = (
            [-1, -1, 1, -1],
            [1, -1, -1, -1],
            [-1, 1, -1, 1],
        )
        for index, action in enumerate(actions):
            env.step(np.asarray(action, dtype=np.float32))
            if index == 1 and not (
                env.state["blenders"]["j1"] == pytest.approx(1, abs=ATOL)
                and env.state["properties"]["j1"]["q1"] == pytest.approx(2, abs=ATOL)
            ):
                raise RuntimeError("The intended one-unit off-spec blend was not prepared")

        if not (
            env.reward == pytest.approx(3, abs=ATOL)
            and env.state["blenders"]["j1"] == pytest.approx(0, abs=ATOL)
            and env.state["properties"]["j1"]["q1"] == pytest.approx(0, abs=ATOL)
        ):
            raise RuntimeError("The final action did not sell one unit and empty the blender")

        # Hand theory: quality 2 lies outside [0,1], so withdrawing the batch
        # should incur Q=10 even though the tank becomes empty.
        assert env.cost == pytest.approx(env.Q, abs=ATOL)
    finally:
        env.close()


def test_blending_fractional_demand_availability_should_allow_partial_sale(
    tmp_path: Path,
) -> None:
    """Fractional availability permits a half-unit off-spec sale."""

    expected_path = FIXTURE_ROOT / "blending" / "retained_off_spec_quality.expected.json"
    expected = _read_json(expected_path)
    config_path = _config_path(expected_path)
    config = _read_json(config_path)
    config["env_init_cfgs"]["delta0"]["p1"]["2"] = 0.5
    config["env_init_cfgs"]["delta0"]["p1"]["3"] = 0.5
    config["env_init_cfgs"]["benchmark"]["demand_profile"] = [0, 0, 0.5, 0.5]
    probe_config_path = tmp_path / "blending_fractional_demand_availability.json"
    probe_config_path.write_text(json.dumps(config), encoding="utf-8")

    module = _load(expected["directory"])
    env_type = getattr(module, expected["class_name"])
    env = env_type(
        expected["env_id"],
        config_file=str(probe_config_path),
        **expected["env_kwargs"],
    )
    try:
        env.reset(seed=expected["reset_seed"])
        actions = (
            [-1, -1, 1, -1],
            [1, -1, -1, -1],
            [-1, 0, -1, 1],
        )
        for index, action in enumerate(actions):
            env.step(np.asarray(action, dtype=np.float32))
            if index == 1 and not (
                env.state["blenders"]["j1"] == pytest.approx(1, abs=ATOL)
                and env.state["properties"]["j1"]["q1"] == pytest.approx(2, abs=ATOL)
            ):
                raise RuntimeError("The intended one-unit off-spec blend was not prepared")

        if not (
            env._availability_value("demand", "p1", 2) == pytest.approx(0.5, abs=ATOL)
            and env.state["blenders"]["j1"] == pytest.approx(0.5, abs=ATOL)
        ):
            raise RuntimeError("The fractional-availability half-unit sale setup was not reached")

        # With 0.5 availability, a +1 normalized sale should sell 0.5.
        assert env.state["demands"]["p1"] == pytest.approx(0, abs=ATOL)
        assert env.reward == pytest.approx(1.5, abs=ATOL)
        assert env.cost == pytest.approx(10, abs=ATOL)
        assert env.pens_step["Penalties/Q"] == pytest.approx(10, abs=ATOL)
    finally:
        env.close()
