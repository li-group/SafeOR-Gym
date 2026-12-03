"""Generic native replays for purchase versus no-purchase fixture pairs."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest

from environments.gymnasium_api import _load


FIXTURE_ROOT = Path(__file__).resolve().parents[1] / "fixtures" / "diagnostic_scenarios"
EXPECTED_FILES = sorted(FIXTURE_ROOT.rglob("purchase_required_three_period.expected.json"))
ATOL = 1e-5


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _resolve_path(root, path):
    value = root
    for part in path:
        if isinstance(value, Mapping):
            key = tuple(part) if isinstance(part, list) else part
            if key not in value and isinstance(part, str):
                try:
                    key = int(part)
                except ValueError:
                    pass
            if key not in value and isinstance(part, int):
                key = str(part)
            assert key in value, f"path component {part!r} is absent"
            value = value[key]
        elif isinstance(part, str) and not isinstance(value, (list, tuple, np.ndarray)):
            value = getattr(value, part)
        else:
            value = value[int(part)]
    return value


def _assert_value(actual, expected, *, label: str) -> None:
    if hasattr(actual, "detach"):
        actual = actual.detach().cpu().numpy()
    np.testing.assert_allclose(
        np.asarray(actual, dtype=float),
        np.asarray(expected, dtype=float),
        atol=ATOL,
        rtol=0,
        err_msg=label,
    )


def _assert_checks(root, checks, *, label: str) -> None:
    for check in checks:
        _assert_value(
            _resolve_path(root, check["path"]),
            check["value"],
            label=f"{label}: {check['path']}",
        )


def _new_env(metadata: dict, config_path: Path):
    module = _load(metadata["directory"])
    env_type = getattr(module, metadata["class_name"])
    env = env_type(
        metadata["env_id"],
        config_file=str(config_path),
        **metadata["env_kwargs"],
    )
    env.reset(seed=metadata["reset_seed"])
    _assert_checks(env.state, metadata.get("initial_state_checks", []), label="initial state")
    _assert_checks(env, metadata.get("initial_attribute_checks", []), label="initial env")
    for check in metadata["purchase_checks"].get("feasibility", []):
        root = env if check["root"] == "env" else env.state
        _assert_value(
            _resolve_path(root, check["path"]),
            check["value"],
            label=f"feasibility: {check['path']}",
        )
    return env


def _replay(env, actions: list[list[float]], expected_steps: list[dict], *, label: str) -> tuple[float, float]:
    assert len(actions) == len(expected_steps) == 3
    total_reward = 0.0
    total_cost = 0.0
    for period, (values, expected) in enumerate(zip(actions, expected_steps, strict=True)):
        action = np.asarray(values, dtype=np.float32)
        assert action.shape == env.action_space.shape, f"{label} period {period}: action shape"
        assert env.action_space.contains(action), f"{label} period {period}: infeasible action"
        _, _, terminated, truncated, *_ = env.step(action)
        if hasattr(terminated, "detach"):
            terminated = terminated.detach().cpu().item()
        if hasattr(truncated, "detach"):
            truncated = truncated.detach().cpu().item()
        assert bool(terminated) is (period == 2), f"{label} period {period}: termination"
        assert not bool(truncated), f"{label} period {period}: truncation"

        reward = float(env.reward)
        cost = float(env.cost)
        assert reward == pytest.approx(expected["reward"], abs=ATOL), f"{label} period {period}: reward"
        assert cost == pytest.approx(expected["cost"], abs=ATOL), f"{label} period {period}: cost"
        _assert_checks(env.state, expected.get("state_checks", []), label=f"{label} state[{period}]")
        _assert_checks(env, expected.get("attribute_checks", []), label=f"{label} env[{period}]")
        total_reward += reward
        total_cost += cost
    return total_reward, total_cost


@pytest.mark.parametrize(
    "expected_path",
    EXPECTED_FILES,
    ids=lambda path: str(path.relative_to(FIXTURE_ROOT)),
)
def test_native_purchase_and_no_purchase_diagnostics(expected_path: Path) -> None:
    metadata = _read_json(expected_path)
    config_path = expected_path.with_name(
        expected_path.name.removesuffix(".expected.json") + ".json"
    )
    assert config_path.is_file()
    assert metadata["horizon"] == 3
    assert metadata["claim"] == "reference"
    assert metadata["optimality_scope"] == "reference_only"

    trajectories = {
        "purchase": metadata["actions"],
        "no_purchase": metadata["counterexample"]["actions"],
    }
    for check in metadata["purchase_checks"].get("actions", []):
        assert trajectories[check["trajectory"]][check["period"]][check["index"]] == pytest.approx(
            check["value"], abs=ATOL
        )

    results = {}
    for trajectory, steps, expected in (
        ("purchase", metadata["expected"], metadata),
        ("no_purchase", metadata["counterexample"]["expected"], metadata["counterexample"]),
    ):
        env = _new_env(metadata, config_path)
        try:
            total_reward, total_cost = _replay(
                env,
                trajectories[trajectory],
                steps,
                label=trajectory,
            )
            assert total_reward == pytest.approx(expected["analytical_total_reward"], abs=ATOL)
            assert total_cost == pytest.approx(expected["analytical_total_cost"], abs=ATOL)
            results[trajectory] = (total_reward, total_cost)
        finally:
            close = getattr(env, "close", None)
            if close is not None:
                close()

    assert results["purchase"] != results["no_purchase"]
