"""Deterministic rollout snapshots for stable, hand-sized benchmark fixtures.

Run normally with pytest to compare against the checked-in baselines. Regenerate
them only with ``python tests/regression/test_rollout_snapshots.py --update-baselines``.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TEST_ROOT = REPO_ROOT / "tests"
for import_root in (REPO_ROOT, TEST_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from conftest import load_environment_module  # noqa: E402
from visualization import plot_environment, record_rollout  # noqa: E402


BASELINE_PATH = Path(__file__).with_name("rollout_baselines.json")
SCHEMA_VERSION = 1
EXPECTED_CASES = {
    "asu_tiny",
    "blending_tiny",
    "gasu_tiny",
    "grid_one_bus",
    "gtep_one_region",
    "rtn_easy_zero",
    "stn_easy_zero",
    "supply_chain_two_step",
    "unit_commitment_v0",
}

ASU_DIRECTORY = "Production Scheduling in Air Separation Unit (ASUEnv)"
GTEP_DIRECTORY = "Generation and Transmission Expansion Planning(GTEPEnv)"
GRID_DIRECTORY = "Grid Integrated Energy Storage (GridStorageEnv)"
GASU_DIRECTORY = "Integrated scheduling and maintenance (SchedMaintEnv)"
SUPPLY_DIRECTORY = "Multi-Echelon Supply Chain (InvMgmtEnv)"
BLENDING_DIRECTORY = "Multiperiod Blending Problem(BlendingEnv)"
RTN_DIRECTORY = "Resource Task Network"
STN_DIRECTORY = "State Task Network"
UC_DIRECTORY = "UnitCommitment"


def _load_environment_module(directory: str):
    # Import the package before conftest's per-environment loader adds a local
    # ``utils.py`` to the import path. The package performs its normal legacy
    # registrations and clears those local utility imports as it goes.
    importlib.import_module("environments")
    return load_environment_module(directory)


class _FixedActionSequence:
    """Agent that emits only the explicit actions passed to its constructor."""

    def __init__(self, actions: list[np.ndarray]):
        self._actions = [np.asarray(action, dtype=np.float32).copy() for action in actions]
        self._index = 0

    def act(self, _observation: Any) -> np.ndarray:
        if self._index >= len(self._actions):
            raise AssertionError("rollout requested more actions than the fixed sequence")
        action = self._actions[self._index].copy()
        self._index += 1
        return action


def _make_case(case_id: str):
    fixture_root = TEST_ROOT / "fixtures"
    if case_id == "gtep_one_region":
        cls = _load_environment_module(GTEP_DIRECTORY).Generator_transmission_expansion_env
        env = cls(
            "Capacity-Expansion",
            config_file=str(fixture_root / "energy" / "gtep_one_region.json"),
            device="cpu",
        )
        actions = [np.array([0.0], dtype=np.float32)]
        renderer = "gtep"
        provenance = {
            "environment": "Generation and Transmission Expansion Planning / Generator_transmission_expansion_env",
            "fixture": "tests/fixtures/energy/gtep_one_region.json",
            "policy": "one explicit normalized action [0.0]",
            "seed": 1,
        }
    elif case_id == "grid_one_bus":
        cls = _load_environment_module(GRID_DIRECTORY).BatteryOperationEnv
        env = cls(
            "Battery-v0",
            config_file=str(fixture_root / "energy" / "grid_one_bus.json"),
            device="cpu",
        )
        action = np.array([0.0, -1.0, -1.0, -1.0], dtype=np.float32)
        actions = [action, action]
        renderer = "grid"
        provenance = {
            "environment": "Grid Integrated Energy Storage / BatteryOperationEnv",
            "fixture": "tests/fixtures/energy/grid_one_bus.json",
            "policy": "repeat the explicit normalized action [0.0, -1.0, -1.0, -1.0] twice",
            "seed": 2,
        }
    elif case_id == "asu_tiny":
        cls = _load_environment_module(ASU_DIRECTORY).ASUEnv
        env = cls(
            "ASU1",
            config_file=str(fixture_root / "process" / "asu_tiny.json"),
            device="cpu",
        )
        actions = [np.zeros(env.row_liqprod, dtype=np.float32) for _ in range(24)]
        renderer = "asu"
        provenance = {
            "environment": "Production Scheduling in Air Separation Unit / ASUEnv",
            "fixture": "tests/fixtures/process/asu_tiny.json",
            "policy": "24 explicit all-zero production-point actions",
            "seed": 17,
        }
    elif case_id == "gasu_tiny":
        cls = _load_environment_module(GASU_DIRECTORY).GASU
        env = cls(
            "GASU-v0",
            config_file=str(fixture_root / "process" / "gasu_tiny.json"),
            device="cpu",
        )
        action = np.zeros(7, dtype=np.float32)
        actions = [action, action]
        renderer = "gasu"
        provenance = {
            "environment": "Integrated scheduling and maintenance / GASU",
            "fixture": "tests/fixtures/process/gasu_tiny.json",
            "policy": "repeat the explicit all-zero action [0, 0, 0, 0, 0, 0, 0] twice",
            "seed": 23,
        }
    elif case_id == "supply_chain_two_step":
        cls = _load_environment_module(SUPPLY_DIRECTORY).InvMgmtEnv
        env = cls(
            "SupplyChain-v0",
            config_file=str(
                REPO_ROOT / "environments" / "envs" / SUPPLY_DIRECTORY / "supply_chain_config.json"
            ),
            device="cpu",
        )
        action = np.full(env.action_space.shape, -1.0, dtype=np.float32)
        actions = [action, action]
        renderer = "supply_chain"
        provenance = {
            "environment": "Multi-Echelon Supply Chain / InvMgmtEnv",
            "fixture": "environments/envs/Multi-Echelon Supply Chain (InvMgmtEnv)/supply_chain_config.json",
            "policy": "repeat the explicit normalized no-reorder action [-1] * 11 twice",
            "seed": 42,
        }
    elif case_id == "blending_tiny":
        cls = _load_environment_module(BLENDING_DIRECTORY).BlendEnv
        env = cls(
            "Blending-simple",
            config_file=str(fixture_root / "process" / "blending_tiny.json"),
            device="cpu",
        )
        action = np.full(env.action_space.shape, -1.0, dtype=np.float32)
        actions = [action, action]
        renderer = "blending"
        provenance = {
            "environment": "Multiperiod Blending Problem / BlendEnv",
            "fixture": "tests/fixtures/process/blending_tiny.json",
            "policy": "repeat the explicit normalized no-flow action [-1] * 4 twice",
            "seed": 31,
        }
    elif case_id == "rtn_easy_zero":
        cls = _load_environment_module(RTN_DIRECTORY).RTNEnv
        config = REPO_ROOT / "environments" / "envs" / RTN_DIRECTORY / "easy_zero_environment_config.json"
        env = cls("RTN-v0", config_file=str(config), device="cpu")
        action = np.full(env.action_space.shape, -1.0, dtype=np.float32)
        actions = [action, action]
        renderer = "rtn"
        provenance = {
            "environment": "Resource Task Network / RTNEnv",
            "fixture": "environments/envs/Resource Task Network/easy_zero_environment_config.json",
            "policy": "repeat the explicit no-op action [-1] * 3 twice",
            "seed": 37,
        }
    elif case_id == "stn_easy_zero":
        cls = _load_environment_module(STN_DIRECTORY).STNEnv
        config = REPO_ROOT / "environments" / "envs" / STN_DIRECTORY / "easy_zero_environment_config.json"
        env = cls("STN-v0", config_file=str(config), device="cpu")
        action = np.full(env.action_space.shape, -1.0, dtype=np.float32)
        actions = [action, action]
        renderer = "stn"
        provenance = {
            "environment": "State Task Network / STNEnv",
            "fixture": "environments/envs/State Task Network/easy_zero_environment_config.json",
            "policy": "repeat the explicit no-op action [-1] * 9 twice",
            "seed": 41,
        }
    elif case_id == "unit_commitment_v0":
        cls = _load_environment_module(UC_DIRECTORY).UnitCommitmentMasterEnv
        env = cls(
            "UC-v0",
            device="cpu",
            T=2,
        )
        action = np.array([1, 0, 0, 0, 0, 300, 20, 20, 20, 55], dtype=np.float32)
        actions = [action, action]
        renderer = "uc"
        provenance = {
            "environment": "Unit Commitment / UnitCommitmentMasterEnv (UC-v0)",
            "fixture": "built-in deterministic UC-v0 defaults with T=2",
            "policy": "repeat the explicit commitment/dispatch action [1, 0, 0, 0, 0, 300, 20, 20, 20, 55] twice",
            "seed": 43,
        }
    else:
        raise KeyError(f"unknown rollout snapshot case: {case_id}")

    provenance["source"] = f"tests/regression/test_rollout_snapshots.py::{case_id}"
    return env, actions, renderer, provenance


def _json_key(key: Any) -> str:
    if isinstance(key, str):
        return key
    if isinstance(key, tuple):
        return "tuple:" + json.dumps([_json_value(item) for item in key], separators=(",", ":"))
    if isinstance(key, (int, float, bool)):
        return f"{type(key).__name__}:{key}"
    return f"{type(key).__name__}:{key!s}"


def _json_value(value: Any) -> Any:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
        if getattr(value, "ndim", 0) == 0:
            value = value.item()
        else:
            value = value.numpy()
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            normalized_key = _json_key(key)
            if normalized_key in result:
                raise ValueError(f"state keys collide after JSON normalization: {normalized_key!r}")
            result[normalized_key] = _json_value(item)
        return {key: result[key] for key in sorted(result)}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"rollout snapshot contains a non-finite number: {value!r}")
        return 0.0 if value == 0.0 else value
    raise TypeError(f"unsupported value in rollout snapshot: {type(value).__name__}")


def _visualization_metadata(renderer: str, trace: dict[str, Any]) -> dict[str, Any]:
    render_kwargs = {"env": trace["env"]} if renderer == "uc" else {}
    figure, _axes = plot_environment(renderer, trace, **render_kwargs)
    try:
        title = figure._suptitle.get_text() if figure._suptitle is not None else ""
        return {
            "renderer": renderer,
            "figure_title": title,
            "recorded_states": len(trace["states"]),
            "recorded_actions": len(trace["actions"]),
            "axes": [
                {
                    "title": axis.get_title(),
                    "x_label": axis.get_xlabel(),
                    "y_label": axis.get_ylabel(),
                    "line_count": len(axis.lines),
                    "collection_count": len(axis.collections),
                }
                for axis in figure.axes
            ],
        }
    finally:
        plt.close(figure)


def _run_case(case_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    env, actions, renderer, provenance = _make_case(case_id)
    try:
        for index, action in enumerate(actions):
            if not env.action_space.contains(action):
                raise AssertionError(f"{case_id}: fixed action {index} is outside action_space")
        trace = record_rollout(
            env,
            _FixedActionSequence(actions),
            periods=len(actions),
            reset_seed=provenance["seed"],
        )
        if len(trace["actions"]) != len(actions):
            raise AssertionError(
                f"{case_id}: expected {len(actions)} transitions, got {len(trace['actions'])}"
            )
        result = {
            "final_state": _final_state(trace["states"][-1]),
            "step_rewards": _json_value(trace["rewards"]),
            "step_costs": _json_value(trace["costs"]),
            "episode_reward": float(sum(trace["rewards"])),
            "episode_cost": float(sum(trace["costs"])),
            "terminated": bool(getattr(env, "terminated", False)),
            "visualization": _visualization_metadata(renderer, trace),
        }
        return provenance, _json_value(result)
    finally:
        close = getattr(env, "close", None)
        if close is not None:
            close()


def _final_state(value: Any) -> dict[str, Any]:
    """Keep mapping states intact and label observation-only final states."""

    if isinstance(value, dict):
        return _json_value(value)
    return {"observation": _json_value(value)}


def _path_child(path: str, key: Any) -> str:
    if isinstance(key, str) and key.isidentifier():
        return f"{path}.{key}"
    return f"{path}[{json.dumps(key, ensure_ascii=False)}]"


def _compare(expected: Any, actual: Any, path: str, atol: float, rtol: float) -> list[str]:
    if (
        isinstance(expected, (int, float))
        and not isinstance(expected, bool)
        and isinstance(actual, (int, float))
        and not isinstance(actual, bool)
    ):
        delta = abs(float(actual) - float(expected))
        limit = atol + rtol * abs(float(expected))
        if delta > limit:
            return [
                f"{path}: expected {expected!r}, got {actual!r} "
                f"(absolute delta {delta:.12g} exceeds atol + rtol*|expected| = {limit:.12g})"
            ]
        return []
    if isinstance(expected, dict) and isinstance(actual, dict):
        differences = []
        expected_keys = set(expected)
        actual_keys = set(actual)
        for key in sorted(expected_keys - actual_keys, key=str):
            differences.append(f"{_path_child(path, key)}: missing (expected {expected[key]!r})")
        for key in sorted(actual_keys - expected_keys, key=str):
            differences.append(f"{_path_child(path, key)}: unexpected (got {actual[key]!r})")
        for key in sorted(expected_keys & actual_keys, key=str):
            differences.extend(_compare(expected[key], actual[key], _path_child(path, key), atol, rtol))
        return differences
    if isinstance(expected, list) and isinstance(actual, list):
        differences = []
        if len(expected) != len(actual):
            differences.append(f"{path}: expected {len(expected)} items, got {len(actual)}")
        for index, (expected_item, actual_item) in enumerate(zip(expected, actual)):
            differences.extend(_compare(expected_item, actual_item, f"{path}[{index}]", atol, rtol))
        return differences
    if type(expected) is not type(actual) or expected != actual:
        return [f"{path}: expected {expected!r}, got {actual!r}"]
    return []


def _read_baselines() -> dict[str, Any]:
    with BASELINE_PATH.open(encoding="utf-8") as stream:
        document = json.load(stream)
    if document.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"{BASELINE_PATH} has schema_version {document.get('schema_version')!r}; "
            f"expected {SCHEMA_VERSION}"
        )
    if set(document.get("cases", {})) != EXPECTED_CASES:
        raise ValueError(
            "baseline case IDs differ from the deterministic case registry: "
            f"expected {sorted(EXPECTED_CASES)}, got {sorted(document.get('cases', {}))}"
        )
    comparison = document.get("comparison", {})
    for name in ("atol", "rtol"):
        value = comparison.get(name)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
            raise ValueError(f"baseline comparison.{name} must be a non-negative number")
    return document


def _collect_current() -> dict[str, Any]:
    cases = {}
    for case_id in sorted(EXPECTED_CASES):
        provenance, result = _run_case(case_id)
        cases[case_id] = {"provenance": provenance, "result": result}
    return cases


def _case_differences(
    case_id: str,
    expected_case: dict[str, Any],
    actual_case: dict[str, Any],
    atol: float,
    rtol: float,
) -> list[str]:
    root = f"$.cases.{case_id}"
    differences = _compare(
        expected_case["provenance"], actual_case["provenance"],
        f"{root}.provenance", 0.0, 0.0,
    )
    differences.extend(
        _compare(expected_case["result"], actual_case["result"], f"{root}.result", atol, rtol)
    )
    return differences


def _update_baselines() -> None:
    try:
        with BASELINE_PATH.open(encoding="utf-8") as stream:
            existing = json.load(stream)
        comparison = existing.get("comparison", {"atol": 1e-6, "rtol": 1e-6})
    except FileNotFoundError:
        comparison = {"atol": 1e-6, "rtol": 1e-6}
    for name in ("atol", "rtol"):
        value = comparison.get(name) if isinstance(comparison, dict) else None
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
            raise ValueError(f"existing baseline comparison.{name} must be a non-negative number")
    document = {
        "schema_version": SCHEMA_VERSION,
        "comparison": comparison,
        "cases": _collect_current(),
    }
    BASELINE_PATH.write_text(
        json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Updated deterministic rollout baselines: {BASELINE_PATH}")


def _compare_against_baselines() -> int:
    document = _read_baselines()
    current = _collect_current()
    atol = float(document["comparison"]["atol"])
    rtol = float(document["comparison"]["rtol"])
    differences = []
    for case_id in sorted(EXPECTED_CASES):
        differences.extend(
            _case_differences(case_id, document["cases"][case_id], current[case_id], atol, rtol)
        )
    if differences:
        print("Deterministic rollout baseline differences:")
        for difference in differences:
            print(f"  - {difference}")
        return 1
    print(f"All {len(EXPECTED_CASES)} deterministic rollout snapshots match.")
    return 0


@pytest.mark.parametrize("case_id", sorted(EXPECTED_CASES))
def test_deterministic_rollout_matches_baseline(case_id: str):
    document = _read_baselines()
    provenance, result = _run_case(case_id)
    current_case = {"provenance": provenance, "result": result}
    differences = _case_differences(
        case_id,
        document["cases"][case_id],
        current_case,
        float(document["comparison"]["atol"]),
        float(document["comparison"]["rtol"]),
    )
    assert not differences, "Deterministic rollout baseline differences:\n" + "\n".join(
        f"  - {difference}" for difference in differences
    )


def test_comparison_reports_field_path_and_numeric_delta():
    differences = _compare(
        {"episode_reward": -2.0},
        {"episode_reward": -1.5},
        "$.cases.grid_one_bus.result",
        atol=1e-6,
        rtol=1e-6,
    )
    assert len(differences) == 1
    assert "$.cases.grid_one_bus.result.episode_reward" in differences[0]
    assert "expected -2.0, got -1.5" in differences[0]
    assert "absolute delta 0.5" in differences[0]


def test_baseline_shape_matches_the_checked_in_json_schema():
    with BASELINE_PATH.open(encoding="utf-8") as stream:
        document = json.load(stream)
    with Path(__file__).with_name("rollout_baseline.schema.json").open(encoding="utf-8") as stream:
        schema = json.load(stream)

    assert schema["properties"]["schema_version"]["const"] == SCHEMA_VERSION
    assert set(document) == set(schema["properties"])
    case_schema = schema["properties"]["cases"]["additionalProperties"]["properties"]
    result_schema = case_schema["result"]["properties"]
    provenance_schema = case_schema["provenance"]["properties"]
    visualization_schema = result_schema["visualization"]["properties"]
    axis_schema = visualization_schema["axes"]["items"]["properties"]
    for case in document["cases"].values():
        assert set(case) == set(case_schema)
        assert set(case["provenance"]) == set(provenance_schema)
        assert set(case["result"]) == set(result_schema)
        assert set(case["result"]["visualization"]) == set(visualization_schema)
        for axis in case["result"]["visualization"]["axes"]:
            assert set(axis) == set(axis_schema)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--update-baselines",
        action="store_true",
        help="explicitly regenerate tests/regression/rollout_baselines.json",
    )
    args = parser.parse_args()
    if args.update_baselines:
        _update_baselines()
        return 0
    return _compare_against_baselines()


if __name__ == "__main__":
    raise SystemExit(main())
