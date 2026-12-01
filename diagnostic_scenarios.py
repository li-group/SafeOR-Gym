"""Solver-free, auditable three-transition diagnostic scenario runner.

Scenario JSON files live under ``tests/fixtures/diagnostic_scenarios``.  Each
scenario is paired with ``<name>.expected.json``.  The runner executes native
environment ``reset``/``step`` calls only; it does not instantiate an agent or
solver.  State index 0 is captured immediately after reset, before native
decision step 0.  The resulting state indices 1, 2, and 3 are post-transition
states for native decision steps 0, 1, and 2 respectively.
"""

from __future__ import annotations

import argparse
import copy
import contextlib
import hashlib
import importlib.util
import io
import json
import math
import numbers
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent
FIXTURE_ROOT = REPO_ROOT / "tests" / "fixtures" / "diagnostic_scenarios"
FAMILIES = (
    "asu",
    "gtep",
    "grid_storage",
    "gasu",
    "supply_chain",
    "blending",
    "rtn",
    "stn",
    "unit_commitment",
)
HORIZON = 3
DEFAULT_SEED = 17
CHECK_TOLERANCE = 1.0e-5
TOTAL_CHECK_TOLERANCE = HORIZON * CHECK_TOLERANCE
REPORTING_COST_TOLERANCE = 1.0e-5
SCHEMA_VERSION = 1
OPTIMALITY_SCOPES = {"unconstrained_reward", "zero_safety_cost", "reference_only"}


class ScenarioCatalogError(ValueError):
    """The fixture catalog is malformed or a requested case is unavailable."""


class ScenarioValidationError(ValueError):
    """A scenario or its expected-results sidecar violates the contract."""


@dataclass(frozen=True)
class ScenarioCase:
    family: str
    name: str
    source_path: Path
    expected_path: Path
    scenario: dict[str, Any]
    expected_document: dict[str, Any]
    actions: list[list[float]]
    expected_steps: list[dict[str, Any]]
    claim: str
    rationale: str
    analytical_total_reward: float
    analytical_total_cost: float | None
    optimality_scope: str | None
    reset_seed: int
    initial_state_checks: list[dict[str, Any]]
    initial_attribute_checks: list[dict[str, Any]]
    initial_native_state: dict[str, Any] | None
    counterexample: dict[str, Any] | None

    @property
    def key(self) -> str:
        return f"{self.family}/{self.name}"


def normalize_family(value: str) -> str:
    """Normalize CLI family spellings to one of the nine catalog keys."""

    normalized = re.sub(r"[-\s]+", "_", str(value).strip().lower())
    if normalized not in FAMILIES:
        raise ScenarioCatalogError(
            f"unknown family {value!r}; expected one of {', '.join(FAMILIES)}"
        )
    return normalized


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ScenarioCatalogError(f"cannot read JSON fixture {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ScenarioCatalogError(f"{path} must contain a JSON object")
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _finite_number(value: Any, description: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ScenarioValidationError(f"{description} must be a finite JSON number")
    result = float(value)
    if not math.isfinite(result):
        raise ScenarioValidationError(f"{description} must be a finite JSON number")
    return result


def _check_list(
    value: Any, where: str, *, attribute: bool = False
) -> list[dict[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ScenarioValidationError(f"{where} must be a list when provided")
    checked: list[dict[str, Any]] = []
    for index, item in enumerate(value):
        label = f"{where}[{index}]"
        if not isinstance(item, dict):
            raise ScenarioValidationError(f"{label} must be an object")
        if not isinstance(item.get("path"), list) or "value" not in item:
            raise ScenarioValidationError(f"{label} requires path (list) and value")
        if attribute and not item["path"]:
            raise ScenarioValidationError(f"{label}.path must start with an environment attribute")
        if attribute and not isinstance(item["path"][0], str):
            raise ScenarioValidationError(
                f"{label}.path must begin with an environment attribute name"
            )
        for part in item["path"]:
            if isinstance(part, list):
                if not part or any(
                    isinstance(key, bool) or not isinstance(key, (str, int))
                    for key in part
                ):
                    raise ScenarioValidationError(
                        f"{label}.path tuple-key components must be nonempty strings/integers"
                    )
            elif isinstance(part, bool) or not isinstance(part, (str, int)):
                raise ScenarioValidationError(
                    f"{label}.path parts must be strings, integer indices, or tuple-key arrays"
                )
        checked.append(item)
    return checked


def _extract_step_list(document: Mapping[str, Any], where: str) -> list[Any]:
    for key in ("expected", "expected_steps", "steps"):
        value = document.get(key)
        if value is not None:
            if not isinstance(value, list):
                raise ScenarioValidationError(f"{where}.{key} must be a list")
            return value
    raise ScenarioValidationError(
        f"{where} must provide three expected step objects under expected"
    )


def _validate_actions(value: Any, where: str) -> list[list[float]]:
    if not isinstance(value, list) or len(value) != HORIZON:
        raise ScenarioValidationError(f"{where} must contain exactly {HORIZON} actions")
    actions: list[list[float]] = []
    for index, action in enumerate(value):
        if not isinstance(action, list) or not action:
            raise ScenarioValidationError(f"{where}[{index}] must be a nonempty flat array")
        actions.append(
            [_finite_number(item, f"{where}[{index}]") for item in action]
        )
    return actions


def _validate_expected_steps(value: Any, where: str) -> list[dict[str, Any]]:
    if not isinstance(value, list) or len(value) != HORIZON:
        raise ScenarioValidationError(f"{where} must contain exactly {HORIZON} expected steps")
    steps: list[dict[str, Any]] = []
    for index, step in enumerate(value):
        label = f"{where}[{index}]"
        if not isinstance(step, dict):
            raise ScenarioValidationError(f"{label} must be an object")
        checked = dict(step)
        for required in ("reward", "cost"):
            if required not in step:
                raise ScenarioValidationError(f"{label} is missing {required}")
            checked[required] = _finite_number(step[required], f"{label}.{required}")
        if checked["cost"] < 0:
            raise ScenarioValidationError(f"{label}.cost must be nonnegative")
        _check_list(step.get("state_checks"), f"{label}.state_checks")
        _check_list(
            step.get("attribute_checks"), f"{label}.attribute_checks", attribute=True
        )
        if "native_state" in step:
            _validate_native_state_spec(step["native_state"], f"{label}.native_state")
        steps.append(checked)
    return steps


def _initial_checks(metadata: Mapping[str, Any], path: Path):
    """Read canonical top-level checks, accepting old worker spellings temporarily."""

    legacy = metadata.get("initialstate")
    if not isinstance(legacy, Mapping):
        legacy = metadata.get("initial_state")
    legacy = legacy if isinstance(legacy, Mapping) else {}
    state_checks = metadata.get("initial_state_checks", legacy.get("state_checks", []))
    attribute_checks = metadata.get(
        "initial_attribute_checks", legacy.get("attribute_checks", [])
    )
    checked_state = _check_list(state_checks, f"{path}.initial_state_checks")
    checked_attributes = _check_list(
        attribute_checks, f"{path}.initial_attribute_checks", attribute=True
    )
    initial_native_state = legacy.get("native_state", metadata.get("initial_native_state"))
    if initial_native_state is not None:
        _validate_native_state_spec(initial_native_state, f"{path}.initial_native_state")
    return checked_state, checked_attributes, initial_native_state


def _validate_native_state_spec(value: Any, where: str) -> None:
    """Validate the explicit GTEP tuple-key state-count encoding used by fixtures."""

    if not isinstance(value, dict) or set(value) - {"num_gen", "num_tl", "t"}:
        raise ScenarioValidationError(
            f"{where} must contain only num_gen, num_tl, and/or t"
        )
    if "num_gen" in value:
        entries = value["num_gen"]
        if not isinstance(entries, list):
            raise ScenarioValidationError(f"{where}.num_gen must be a list of tuple-key records")
        seen: set[tuple[str, str]] = set()
        for index, item in enumerate(entries):
            if not isinstance(item, dict) or set(item) != {"generator", "region", "value"}:
                raise ScenarioValidationError(
                    f"{where}.num_gen[{index}] requires generator, region, and value"
                )
            if not isinstance(item["generator"], str) or not isinstance(item["region"], str):
                raise ScenarioValidationError(f"{where}.num_gen tuple keys must be strings")
            key = (item["generator"], item["region"])
            if key in seen:
                raise ScenarioValidationError(f"{where}.num_gen contains duplicate key {key}")
            seen.add(key)
            _finite_number(item["value"], f"{where}.num_gen[{index}].value")
    if "num_tl" in value:
        if not isinstance(value["num_tl"], dict):
            raise ScenarioValidationError(f"{where}.num_tl must be an object")
        for key, item in value["num_tl"].items():
            _finite_number(item, f"{where}.num_tl[{key!r}]")
    if "t" in value:
        _finite_number(value["t"], f"{where}.t")


def _validate_counterexample(value: Any, where: str) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ScenarioValidationError(f"{where} must be an object")
    rationale = value.get("rationale")
    if not isinstance(rationale, str) or not rationale.strip():
        raise ScenarioValidationError(f"{where} requires a nonempty rationale")
    actions = _validate_actions(value.get("actions"), f"{where}.actions")
    steps = _validate_expected_steps(_extract_step_list(value, where), f"{where}.expected")
    total = _finite_number(value.get("analytical_total_reward"), f"{where}.analytical_total_reward")
    if not math.isclose(
        total, sum(step["reward"] for step in steps), rel_tol=0.0, abs_tol=CHECK_TOLERANCE
    ):
        raise ScenarioValidationError(f"{where}.analytical_total_reward does not match step rewards")
    analytical_cost = None
    if "analytical_total_cost" in value:
        analytical_cost = _finite_number(
            value["analytical_total_cost"], f"{where}.analytical_total_cost"
        )
        if not math.isclose(
            analytical_cost,
            sum(step["cost"] for step in steps),
            rel_tol=0.0,
            abs_tol=CHECK_TOLERANCE,
        ):
            raise ScenarioValidationError(
                f"{where}.analytical_total_cost does not match step costs"
            )
    initial_state_checks = _check_list(
        value.get("initial_state_checks", []), f"{where}.initial_state_checks"
    )
    initial_attribute_checks = _check_list(
        value.get("initial_attribute_checks", []),
        f"{where}.initial_attribute_checks",
        attribute=True,
    )
    initial_native_state = value.get("initial_native_state")
    if initial_native_state is not None:
        _validate_native_state_spec(
            initial_native_state, f"{where}.initial_native_state"
        )
    result = {
        **value,
        "actions": actions,
        "expected_steps": steps,
        "analytical_total_reward": total,
    }
    if analytical_cost is not None:
        result["analytical_total_cost"] = analytical_cost
    if "initial_state_checks" in value:
        result["initial_state_checks"] = initial_state_checks
    if "initial_attribute_checks" in value:
        result["initial_attribute_checks"] = initial_attribute_checks
    if initial_native_state is not None:
        result["initial_native_state"] = initial_native_state
    return result


def _load_case(family_dir: Path, source_path: Path, expected_path: Path) -> ScenarioCase:
    native_config = _read_json(source_path)
    metadata = _read_json(expected_path)
    family = normalize_family(family_dir.name)
    name = source_path.stem
    if metadata.get("family") != family or metadata.get("name") != name:
        raise ScenarioValidationError(
            f"{expected_path} must identify family={family!r}, name={name!r}"
        )
    if metadata.get("horizon") != HORIZON:
        raise ScenarioValidationError(f"{expected_path} horizon must be exactly {HORIZON}")
    for field in ("env_id", "class_name", "directory"):
        if field in metadata and not isinstance(metadata[field], str):
            raise ScenarioValidationError(f"{expected_path} {field} must be a string")
    kwargs = metadata.get("env_kwargs", {})
    if not isinstance(kwargs, dict):
        raise ScenarioValidationError(f"{expected_path} env_kwargs must be an object")
    # Old worker fixtures sometimes included device=cpu in env_kwargs. It is
    # harmless and accepted, but the runner always passes CPU explicitly.

    reset_seed = metadata.get("reset_seed", metadata.get("seed", DEFAULT_SEED))
    if isinstance(reset_seed, bool) or not isinstance(reset_seed, int):
        raise ScenarioValidationError(f"{expected_path} reset_seed must be an integer")
    actions = _validate_actions(metadata.get("actions"), f"{expected_path}.actions")
    expected_steps = _validate_expected_steps(
        _extract_step_list(metadata, str(expected_path)), f"{expected_path}.expected"
    )
    claim = metadata.get("claim", "reference")
    if claim not in {"optimal", "reference"}:
        raise ScenarioValidationError(f"{expected_path} claim must be optimal or reference")
    rationale = metadata.get("rationale", "")
    if not isinstance(rationale, str) or not rationale.strip():
        raise ScenarioValidationError(f"{expected_path} requires a nonempty rationale")
    analytical_total = _finite_number(
        metadata.get("analytical_total_reward"),
        f"{expected_path}.analytical_total_reward",
    )
    if not math.isclose(
        analytical_total,
        sum(step["reward"] for step in expected_steps),
        rel_tol=0.0,
        abs_tol=CHECK_TOLERANCE,
    ):
        raise ScenarioValidationError(
            f"{expected_path} analytical_total_reward differs from expected step rewards"
        )
    if "analytical_total_cost" in metadata:
        analytical_cost = _finite_number(
            metadata["analytical_total_cost"], f"{expected_path}.analytical_total_cost"
        )
        if not math.isclose(
            analytical_cost,
            sum(step["cost"] for step in expected_steps),
            rel_tol=0.0,
            abs_tol=CHECK_TOLERANCE,
        ):
            raise ScenarioValidationError(
                f"{expected_path} analytical_total_cost differs from expected step costs"
            )
    else:
        analytical_cost = None
    scope = metadata.get("optimality_scope")
    if claim == "optimal" and scope not in OPTIMALITY_SCOPES:
        raise ScenarioValidationError(
            f"{expected_path} optimal claim requires optimality_scope in "
            f"{sorted(OPTIMALITY_SCOPES)}"
        )
    if claim == "reference" and scope is not None and scope not in OPTIMALITY_SCOPES:
        raise ScenarioValidationError(f"{expected_path} has unsupported optimality_scope {scope!r}")
    if scope == "zero_safety_cost" and any(
        step["cost"] > CHECK_TOLERANCE for step in expected_steps
    ):
        raise ScenarioValidationError(
            f"{expected_path} zero_safety_cost scope requires expected costs within tolerance"
        )
    initial_states, initial_attributes, initial_native_state = _initial_checks(metadata, expected_path)
    counterexample = _validate_counterexample(metadata.get("counterexample"), f"{expected_path}.counterexample")
    return ScenarioCase(
        family=family,
        name=name,
        source_path=source_path,
        expected_path=expected_path,
        scenario=native_config,
        expected_document=metadata,
        actions=actions,
        expected_steps=expected_steps,
        claim=claim,
        rationale=rationale,
        analytical_total_reward=analytical_total,
        analytical_total_cost=analytical_cost,
        optimality_scope=scope,
        reset_seed=reset_seed,
        initial_state_checks=initial_states,
        initial_attribute_checks=initial_attributes,
        initial_native_state=initial_native_state,
        counterexample=counterexample,
    )


def discover_catalog(root: Path = FIXTURE_ROOT) -> list[ScenarioCase]:
    """Load paired fixtures; any unrecognized path or unpaired file is an error."""

    root = Path(root)
    if not root.is_dir():
        raise ScenarioCatalogError(f"diagnostic fixture root does not exist: {root}")
    family_dirs: dict[str, Path] = {}
    for child in root.iterdir():
        # The root README and the world-worker README files are documentation,
        # not fixtures. All other non-family entries remain errors.
        if child.is_file() and child.suffix.lower() == ".md":
            continue
        if not child.is_dir():
            raise ScenarioCatalogError(f"unexpected item in fixture root: {child.name}")
        try:
            family = normalize_family(child.name)
        except ScenarioCatalogError as exc:
            raise ScenarioCatalogError(f"unknown family directory {child.name!r}") from exc
        if child.name != family:
            raise ScenarioCatalogError(
                f"family directory {child.name!r} must use canonical name {family!r}"
            )
        if family in family_dirs:
            raise ScenarioCatalogError(f"duplicate normalized family directory {family!r}")
        family_dirs[family] = child
    missing_dirs = sorted(set(FAMILIES) - family_dirs.keys())
    if missing_dirs:
        raise ScenarioCatalogError(f"missing family directories: {', '.join(missing_dirs)}")

    cases: list[ScenarioCase] = []
    for family in FAMILIES:
        directory = family_dirs[family]
        source_files: dict[str, Path] = {}
        expected_files: dict[str, Path] = {}
        for path in directory.iterdir():
            if not path.is_file() or path.suffix.lower() != ".json":
                raise ScenarioCatalogError(
                    f"unexpected item in family directory {family}: {path.name}"
                )
            if path.name.endswith(".expected.json"):
                name = path.name[: -len(".expected.json")]
                if not name:
                    raise ScenarioCatalogError(f"invalid expected filename {path.name!r}")
                expected_files[name] = path
            else:
                source_files[path.stem] = path
        missing_expected = sorted(source_files.keys() - expected_files.keys())
        missing_source = sorted(expected_files.keys() - source_files.keys())
        if missing_expected or missing_source:
            details = []
            if missing_expected:
                details.append(f"missing expected sidecars for {missing_expected}")
            if missing_source:
                details.append(f"missing scenario files for {missing_source}")
            raise ScenarioCatalogError(f"family {family}: " + "; ".join(details))
        for name in sorted(source_files):
            cases.append(_load_case(directory, source_files[name], expected_files[name]))
    return cases


def _resolve_mapping_key(mapping: Mapping[Any, Any], part: Any) -> Any:
    if isinstance(part, list):
        tuple_key = tuple(part)
        if tuple_key in mapping:
            return tuple_key
        part = tuple_key
    if part in mapping:
        return part
    equivalent = [
        key
        for key in mapping
        if not isinstance(key, (tuple, list)) and str(key) == str(part)
    ]
    if len(equivalent) == 1:
        return equivalent[0]
    if len(equivalent) > 1:
        raise KeyError(f"ambiguous mapping key {part!r}")
    raise KeyError(part)


def resolve_path(value: Any, path: Sequence[Any]) -> Any:
    """Resolve a path; nested JSON arrays are tuple keys only while in mappings."""

    current = value
    for part in path:
        if hasattr(current, "detach"):
            current = current.detach()
        if hasattr(current, "cpu"):
            current = current.cpu()
        if hasattr(current, "numpy") and not isinstance(current, np.ndarray):
            try:
                current = current.numpy()
            except (TypeError, ValueError, RuntimeError):
                pass
        if isinstance(current, Mapping):
            key = _resolve_mapping_key(current, part)
            current = current[key]
            continue
        if isinstance(current, (list, tuple, np.ndarray)):
            if isinstance(part, bool) or not isinstance(part, int):
                raise TypeError(f"array/list path component must be an integer, got {part!r}")
            if part < 0 or part >= len(current):
                raise IndexError(f"index {part} out of range for length {len(current)}")
            current = current[part]
            continue
        raise TypeError(f"cannot traverse path component {part!r} in {type(current).__name__}")
    return current


def _values_match(actual: Any, expected: Any) -> bool:
    actual = _to_plain(actual)
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(actual) is type(expected) and actual == expected
    if isinstance(expected, numbers.Real) and isinstance(actual, numbers.Real):
        return math.isfinite(float(actual)) and math.isclose(
            float(actual), float(expected), rel_tol=0.0, abs_tol=CHECK_TOLERANCE
        )
    if isinstance(expected, Mapping) and isinstance(actual, Mapping):
        return actual.keys() == expected.keys() and all(
            _values_match(actual[key], expected[key]) for key in expected
        )
    if isinstance(expected, (list, tuple)) and isinstance(actual, (list, tuple)):
        return len(actual) == len(expected) and all(
            _values_match(left, right) for left, right in zip(actual, expected)
        )
    return type(actual) is type(expected) and actual == expected


def _to_plain(value: Any) -> Any:
    """Convert an environment value to strict, JSON-compatible Python values."""

    from visualization.easiest_agent_rollouts import _json_value

    return _json_value(value)


def _evaluate_checks(
    checks: Sequence[Mapping[str, Any]],
    *,
    root: Any,
    environment: Any,
    attribute: bool = False,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for check in checks:
        record: dict[str, Any] = {
            "path": list(check["path"]),
            "expected": _to_plain(check["value"]),
        }
        try:
            if attribute:
                attribute_name = check["path"][0]
                if not isinstance(attribute_name, str):
                    raise TypeError("attribute path must begin with a string attribute name")
                target = getattr(environment, attribute_name)
                actual = resolve_path(target, check["path"][1:])
            else:
                actual = resolve_path(root, check["path"])
            record["actual"] = _to_plain(actual)
            record["passed"] = _values_match(actual, check["value"])
        except Exception as exc:  # record the failed contract path without hiding the trace
            record["passed"] = False
            record["error"] = f"{type(exc).__name__}: {exc}"
        if attribute:
            record["attribute"] = check["path"][0]
        results.append(record)
    return results


def _checked_attributes(case: ScenarioCase) -> list[str]:
    names = {item["path"][0] for item in case.initial_attribute_checks}
    for step in case.expected_steps:
        names.update(item["path"][0] for item in step.get("attribute_checks", []))
    if case.counterexample:
        names.update(
            item["path"][0]
            for item in case.counterexample.get("initial_attribute_checks", [])
        )
        for step in case.counterexample["expected_steps"]:
            names.update(item["path"][0] for item in step.get("attribute_checks", []))
    return sorted(names)


def _capture_record(
    environment: Any,
    *,
    state_index: int,
    observation: Any,
    info: Mapping[str, Any],
    attribute_names: Sequence[str],
) -> tuple[dict[str, Any], Any]:
    from visualization.easiest_agent_rollouts import _native_time, _state_source

    audit_state, state_source = _state_source(environment, info, observation)
    attributes: dict[str, Any] = {}
    for name in attribute_names:
        try:
            value = getattr(environment, name)
            if callable(value):
                attributes[name] = {"unavailable": "attribute is callable"}
            else:
                attributes[name] = _to_plain(copy.deepcopy(value))
        except Exception as exc:
            attributes[name] = {"unavailable": f"{type(exc).__name__}: {exc}"}
    record = {
        "state_index": state_index,
        "native_time": _native_time(environment, audit_state, state_index),
        "returned_observation": _to_plain(observation),
        "audit_state": _to_plain(audit_state),
        "audit_state_source": state_source,
        "selected_attributes": attributes,
    }
    return record, audit_state


def _print_trace_line(record: Mapping[str, Any], *, quiet: bool) -> None:
    if not quiet:
        print(json.dumps(record, ensure_ascii=False, separators=(",", ":")))


def _activate_test_dependency_stubs() -> bool:
    """Explicitly load the repository's guarded optional-dependency bootstrap."""

    installed = sys.modules.get("omnisafe")
    if installed is not None:
        return not bool(getattr(installed, "__file__", None))
    if importlib.util.find_spec("omnisafe") is not None:
        return False
    from visualization.easiest_agent_rollouts import _activate_dependency_stubs

    _activate_dependency_stubs()
    loaded = sys.modules.get("omnisafe")
    return loaded is not None and not bool(getattr(loaded, "__file__", None))


def _create_environment(case: ScenarioCase, config_path: Path) -> tuple[Any, dict[str, Any]]:
    from visualization import easiest_agent_rollouts as shared

    api = __import__("environments.gymnasium_api", fromlist=["FAMILIES"])
    default_directory, default_class, default_env_id, _generator = api.FAMILIES[case.family]
    metadata = case.expected_document
    directory = metadata.get("directory", default_directory)
    class_name = metadata.get("class_name", default_class)
    env_id = metadata.get("env_id", default_env_id)
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", class_name):
        raise ScenarioValidationError(f"invalid environment class name {class_name!r}")
    if not isinstance(env_id, str) or not env_id:
        raise ScenarioValidationError("env_id must be a nonempty string")
    env_root = Path(api.ENV_ROOT).resolve()
    candidate_directory = (env_root / directory).resolve()
    if not candidate_directory.is_relative_to(env_root):
        raise ScenarioValidationError("directory must remain inside environments/envs")
    if not (candidate_directory / "gym_env.py").is_file():
        raise ScenarioValidationError(f"native environment module not found in {directory!r}")
    kwargs = dict(metadata.get("env_kwargs", {}))
    kwargs.pop("device", None)
    if "config_file" in kwargs:
        raise ScenarioValidationError("env_kwargs may not override the native fixture config_file")
    if (
        directory == default_directory
        and class_name == default_class
        and env_id == default_env_id
        and not kwargs
    ):
        environment, _module, _class, _id = shared._load_native_environment(
            case.family, config_path
        )
    else:
        native_module = api._load(directory)
        env_class = getattr(native_module, class_name)
        environment = env_class(
            env_id,
            config_file=str(config_path),
            device="cpu",
            **kwargs,
        )
    metadata = {
        "directory": directory,
        "class_name": class_name,
        "env_id": env_id,
        "device": "cpu",
        "constructor_kwargs": _to_plain(kwargs),
    }
    return environment, metadata


def _reporting_effective_cost(raw_cost: float) -> float:
    """Apply only the diagnostics deadband; never changes environment behavior."""

    return 0.0 if raw_cost < REPORTING_COST_TOLERANCE else raw_cost


def _native_episode_horizon(environment: Any) -> int | None:
    for name in ("T", "num_periods", "time_periods", "episode_length"):
        if not hasattr(environment, name):
            continue
        value = _to_plain(getattr(environment, name))
        if isinstance(value, numbers.Real) and not isinstance(value, bool):
            return int(value)
    return None


def _evaluate_native_state(expected: Mapping[str, Any] | None, environment: Any):
    """Check the documented GTEP state-count representation against native state."""

    if expected is None:
        return []
    actual_state = getattr(environment, "state", None)
    results: list[dict[str, Any]] = []
    if "num_gen" in expected:
        try:
            actual_generator_keys = {
                tuple(str(part) for part in key)
                for key in actual_state["num_gen"].keys()
                if isinstance(key, tuple)
            }
            expected_generator_keys = {
                (entry["generator"], entry["region"])
                for entry in expected["num_gen"]
            }
            coverage_passed = actual_generator_keys == expected_generator_keys
            coverage_actual = sorted(actual_generator_keys)
        except Exception as exc:
            coverage_passed = False
            coverage_actual = f"{type(exc).__name__}: {exc}"
            expected_generator_keys = {
                (entry["generator"], entry["region"])
                for entry in expected["num_gen"]
            }
        results.append(
            {
                "path": ["num_gen", "<all tuple keys>"],
                "expected": sorted(expected_generator_keys),
                "actual": coverage_actual,
                "passed": coverage_passed,
            }
        )
    for generator_record in expected.get("num_gen", []):
        pair = (generator_record["generator"], generator_record["region"])
        try:
            native_map = actual_state["num_gen"]
            key = _resolve_mapping_key(native_map, list(pair))
            actual = native_map[key]
            passed = _values_match(actual, generator_record["value"])
            error = None
        except Exception as exc:
            actual, passed = None, False
            error = f"{type(exc).__name__}: {exc}"
        result = {
            "path": ["num_gen", list(pair)],
            "expected": generator_record["value"],
            "actual": _to_plain(actual),
            "passed": passed,
        }
        if error:
            result["error"] = error
        results.append(result)
    for key_part, expected_value in expected.get("num_tl", {}).items():
        try:
            native_map = actual_state["num_tl"]
            key = _resolve_mapping_key(native_map, key_part)
            actual = native_map[key]
            passed = _values_match(actual, expected_value)
            error = None
        except Exception as exc:
            actual, passed = None, False
            error = f"{type(exc).__name__}: {exc}"
        result = {
            "path": ["num_tl", key_part],
            "expected": expected_value,
            "actual": _to_plain(actual),
            "passed": passed,
        }
        if error:
            result["error"] = error
        results.append(result)
    if "num_tl" in expected:
        try:
            actual_keys = {str(key) for key in actual_state["num_tl"].keys()}
            expected_keys = {str(key) for key in expected["num_tl"]}
            coverage_passed = actual_keys == expected_keys
            actual = sorted(actual_keys)
        except Exception as exc:
            coverage_passed = False
            actual = f"{type(exc).__name__}: {exc}"
            expected_keys = {str(key) for key in expected["num_tl"]}
        results.append(
            {
                "path": ["num_tl", "<all keys>"],
                "expected": sorted(expected_keys),
                "actual": actual,
                "passed": coverage_passed,
            }
        )
    if "t" in expected:
        actual = getattr(environment, "t", None)
        results.append(
            {
                "path": ["t"],
                "expected": expected["t"],
                "actual": _to_plain(actual),
                "passed": _values_match(actual, expected["t"]),
            }
        )
    return results


def _run_sequence(
    environment: Any,
    case: ScenarioCase,
    *,
    label: str,
    actions: Sequence[Sequence[float]],
    expected_steps: Sequence[Mapping[str, Any]],
    initial_state_checks: Sequence[Mapping[str, Any]],
    initial_attribute_checks: Sequence[Mapping[str, Any]],
    initial_native_state: Mapping[str, Any] | None,
    attribute_names: Sequence[str],
    quiet: bool,
) -> dict[str, Any]:
    from visualization.easiest_agent_rollouts import _extract_reset, _step_parts

    result: dict[str, Any] = {
        "label": label,
        "actions": copy.deepcopy(actions),
        "states": [],
        "transitions": [],
        "initial_checks": {"state": [], "attributes": [], "native_state": []},
        "failures": [],
        "passed": False,
    }
    configured_horizon = _native_episode_horizon(environment)
    result["native_episode_horizon"] = configured_horizon
    if configured_horizon is not None and configured_horizon != HORIZON:
        result["failures"].append(
            f"native environment horizon is {configured_horizon}, expected {HORIZON}"
        )
    observation, reset_info = _extract_reset(environment.reset(seed=case.reset_seed))
    initial_record, initial_state = _capture_record(
        environment,
        state_index=0,
        observation=observation,
        info=reset_info,
        attribute_names=attribute_names,
    )
    result["states"].append(initial_record)
    _print_trace_line(
        {
            "event": "initial_state",
            "case": case.key,
            "sequence": label,
            "state_index": 0,
            "observation": initial_record["returned_observation"],
            "audit_state": initial_record["audit_state"],
        },
        quiet=quiet,
    )
    state_root = getattr(environment, "state", initial_state)
    result["initial_checks"]["state"] = _evaluate_checks(
        initial_state_checks, root=state_root, environment=environment
    )
    result["initial_checks"]["attributes"] = _evaluate_checks(
        initial_attribute_checks, root=None, environment=environment, attribute=True
    )
    result["initial_checks"]["native_state"] = _evaluate_native_state(
        initial_native_state, environment
    )
    if any(
        not item["passed"]
        for group in result["initial_checks"].values()
        for item in group
    ):
        result["failures"].append("initial state/attribute check failed")

    for step_index, (action_values, expected_step) in enumerate(zip(actions, expected_steps)):
        if result["transitions"] and (
            result["transitions"][-1]["terminated"]
            or result["transitions"][-1]["truncated"]
        ):
            result["failures"].append(f"environment ended before action {step_index}")
            break
        action = np.asarray(action_values, dtype=np.float32)
        action_space = getattr(environment, "action_space", None)
        shape = getattr(action_space, "shape", None)
        if shape is not None and int(np.prod(shape, dtype=int)) != action.size:
            raise ScenarioValidationError(
                f"{case.key} {label} action {step_index} has {action.size} values; "
                f"native flattened action space requires {int(np.prod(shape, dtype=int))}"
            )
        pre_time = _to_plain(
            getattr(environment, "t", getattr(environment, "current_hour", None))
        )
        parts = _step_parts(environment.step(action))
        native_reward = getattr(environment, "reward", None)
        native_cost = getattr(environment, "cost", None)
        if native_reward is None or native_cost is None:
            raise ScenarioValidationError(
                f"{case.key} {label} step {step_index} requires native env.reward/env.cost"
            )
        reward = _finite_number(native_reward, "native env.reward")
        raw_cost = _finite_number(native_cost, "native env.cost")
        if raw_cost < 0:
            raise ScenarioValidationError(
                f"{case.key} {label} step {step_index} native env.cost must be nonnegative"
            )
        post_record, post_state = _capture_record(
            environment,
            state_index=step_index + 1,
            observation=parts["observation"],
            info=parts["info"],
            attribute_names=attribute_names,
        )
        result["states"].append(post_record)
        state_root = getattr(environment, "state", post_state)
        checks = {
            "state": _evaluate_checks(
                expected_step.get("state_checks", []),
                root=state_root,
                environment=environment,
            ),
            "attributes": _evaluate_checks(
                expected_step.get("attribute_checks", []),
                root=None,
                environment=environment,
                attribute=True,
            ),
            "native_state": _evaluate_native_state(
                expected_step.get("native_state"), environment
            ),
        }
        transition = {
            "decision_index": step_index,
            "native_transition_index": step_index,
            "state_index_before": step_index,
            "state_index_after": step_index + 1,
            "native_time_before": pre_time,
            "native_time_after": post_record["native_time"],
            "action": list(action_values),
            "returned_observation": post_record["returned_observation"],
            "audit_state": post_record["audit_state"],
            "reward": reward,
            "raw_cost": raw_cost,
            "effective_cost": _reporting_effective_cost(raw_cost),
            "native_penalty_threshold": _to_plain(
                getattr(environment, "penalty_threshold", 0.0)
            ),
            "api_returned_value": _to_plain(parts["raw_api_return"]),
            "api_tuple_length": parts["api_tuple_length"],
            "api_return_semantics": (
                "native returned value preserved separately; not assumed equal to reward minus cost"
            ),
            "reward_source": "environment.reward",
            "cost_source": "environment.cost",
            "terminated": parts["terminated"],
            "truncated": parts["truncated"],
            "checks": checks,
        }
        result["transitions"].append(transition)
        _print_trace_line(
            {
                "event": "transition",
                "case": case.key,
                "sequence": label,
                "decision_index": step_index,
                "state_index_after": step_index + 1,
                "action": transition["action"],
                "observation": transition["returned_observation"],
                "audit_state": transition["audit_state"],
                "economic_reward": reward,
                "returned_reward": transition["api_returned_value"],
                "returned_value_semantics": transition["api_return_semantics"],
                "raw_cost": raw_cost,
                "terminated": transition["terminated"],
                "truncated": transition["truncated"],
            },
            quiet=quiet,
        )
        if not math.isclose(
            reward, expected_step["reward"], rel_tol=0.0, abs_tol=CHECK_TOLERANCE
        ):
            result["failures"].append(
                f"step {step_index} economic reward {reward} != expected "
                f"{expected_step['reward']} within {CHECK_TOLERANCE}"
            )
        if not math.isclose(
            raw_cost, expected_step["cost"], rel_tol=0.0, abs_tol=CHECK_TOLERANCE
        ):
            result["failures"].append(
                f"step {step_index} raw cost {raw_cost} != expected "
                f"{expected_step['cost']} within {CHECK_TOLERANCE}"
            )
        if any(
            not item["passed"] for group in checks.values() for item in group
        ):
            result["failures"].append(f"step {step_index} state/attribute check failed")
        is_terminal = parts["terminated"] or parts["truncated"]
        if step_index < HORIZON - 1 and is_terminal:
            result["failures"].append(
                f"environment terminated after step {step_index + 1}, before horizon {HORIZON}"
            )
        if step_index == HORIZON - 1 and not is_terminal:
            result["failures"].append(
                f"environment did not terminate or truncate after horizon {HORIZON}"
            )
    total_reward = math.fsum(item["reward"] for item in result["transitions"])
    total_raw_cost = math.fsum(item["raw_cost"] for item in result["transitions"])
    expected_total_reward = math.fsum(step["reward"] for step in expected_steps)
    expected_total_cost = math.fsum(step["cost"] for step in expected_steps)
    result["total_reward"] = total_reward
    result["total_raw_cost"] = total_raw_cost
    result["total_effective_cost"] = math.fsum(
        item["effective_cost"] for item in result["transitions"]
    )
    if len(result["transitions"]) != HORIZON:
        result["failures"].append(
            f"captured {len(result['transitions'])} transitions; expected {HORIZON}"
        )
    if not math.isclose(
        total_reward,
        expected_total_reward,
        rel_tol=0.0,
        abs_tol=TOTAL_CHECK_TOLERANCE,
    ):
        result["failures"].append(
            f"total reward {total_reward} != sum of expected step rewards "
            f"{expected_total_reward} within accumulated tolerance "
            f"{TOTAL_CHECK_TOLERANCE}"
        )
    if not math.isclose(
        total_raw_cost,
        expected_total_cost,
        rel_tol=0.0,
        abs_tol=TOTAL_CHECK_TOLERANCE,
    ):
        result["failures"].append(
            f"total raw cost {total_raw_cost} != sum of expected step costs "
            f"{expected_total_cost} within accumulated tolerance "
            f"{TOTAL_CHECK_TOLERANCE}"
        )
    result["passed"] = not result["failures"]
    return result


def run_case(case: ScenarioCase, *, quiet: bool = False) -> dict[str, Any]:
    """Replay each trajectory in its own instance, reset with the same seed."""
    source_relative = case.source_path.resolve().relative_to(REPO_ROOT).as_posix()
    expected_relative = case.expected_path.resolve().relative_to(REPO_ROOT).as_posix()
    config_hash = hashlib.sha256(
        json.dumps(case.scenario, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    record: dict[str, Any] = {
        "family": case.family,
        "name": case.name,
        "claim": case.claim,
        "optimality_scope": case.optimality_scope,
        "rationale": case.rationale,
        "source_paths": {"native_config": source_relative, "expected": expected_relative},
        "native_config_sha256": _sha256_file(case.source_path),
        "config_sha256": config_hash,
        "expected_sha256": _sha256_file(case.expected_path),
        "reset_seed": case.reset_seed,
        "reference_actions": copy.deepcopy(case.actions),
        "expected_steps": copy.deepcopy(case.expected_steps),
        "analytical_total_reward": case.analytical_total_reward,
        "analytical_total_cost": case.analytical_total_cost,
        "reporting_cost_tolerance": REPORTING_COST_TOLERANCE,
        "cost_semantics": (
            "reward and raw_cost are the native environment's economic reward and safety cost; "
            "api_returned_value is preserved separately because native return conventions differ. "
            "effective_cost is reporting-only and zeroes raw values strictly below "
            "reporting_cost_tolerance; it never changes the native transition or penalty_threshold."
        ),
        "failures": [],
        "passed": False,
    }
    environment = None
    environments_to_close: list[tuple[str, Any]] = []
    close_errors: list[str] = []
    try:
        environment, native_metadata = _create_environment(case, case.source_path)
        environments_to_close.append(("reference", environment))
        record["environment"] = native_metadata
        attribute_names = _checked_attributes(case)
        reference = _run_sequence(
            environment,
            case,
            label="reference",
            actions=case.actions,
            expected_steps=case.expected_steps,
            initial_state_checks=case.initial_state_checks,
            initial_attribute_checks=case.initial_attribute_checks,
            initial_native_state=case.initial_native_state,
            attribute_names=attribute_names,
            quiet=quiet,
        )
        record["reference"] = reference
        if case.counterexample is not None:
            # env_spec_log is native lifetime telemetry in some environments. A
            # fresh, same-config instance keeps those counters from contaminating
            # the counterexample while preserving each native reset behavior.
            try:
                environment.close()
            except Exception as exc:
                close_errors.append(f"reference: {type(exc).__name__}: {exc}")
            else:
                environments_to_close = [
                    (label, instance)
                    for label, instance in environments_to_close
                    if not (label == "reference" and instance is environment)
                ]
            environment = None

            counterexample_environment, _counterexample_metadata = _create_environment(
                case, case.source_path
            )
            environments_to_close.append(("counterexample", counterexample_environment))
            alternative = case.counterexample
            cex_initial_states = _check_list(
                alternative.get("initial_state_checks", case.initial_state_checks),
                f"{case.key}.counterexample.initial_state_checks",
            )
            cex_initial_attributes = _check_list(
                alternative.get(
                    "initial_attribute_checks", case.initial_attribute_checks
                ),
                f"{case.key}.counterexample.initial_attribute_checks",
                attribute=True,
            )
            cex_initial_native = alternative.get(
                "initial_native_state", case.initial_native_state
            )
            counterexample_run = _run_sequence(
                counterexample_environment,
                case,
                label="counterexample",
                actions=alternative["actions"],
                expected_steps=alternative["expected_steps"],
                initial_state_checks=cex_initial_states,
                initial_attribute_checks=cex_initial_attributes,
                initial_native_state=cex_initial_native,
                attribute_names=attribute_names,
                quiet=quiet,
            )
            record["counterexample"] = {
                "rationale": alternative["rationale"],
                "actions": copy.deepcopy(alternative["actions"]),
                "expected_steps": copy.deepcopy(alternative["expected_steps"]),
                "analytical_total_reward": alternative["analytical_total_reward"],
                "run": counterexample_run,
            }
            if "analytical_total_cost" in alternative:
                record["counterexample"]["analytical_total_cost"] = alternative[
                    "analytical_total_cost"
                ]
        record["states"] = reference["states"]
        record["transitions"] = reference["transitions"]
        record["total_reward"] = reference["total_reward"]
        record["total_raw_cost"] = reference["total_raw_cost"]
        record["total_effective_cost"] = reference["total_effective_cost"]
        record["failures"].extend(reference["failures"])
        if case.counterexample is not None:
            record["failures"].extend(
                f"counterexample: {message}"
                for message in record["counterexample"]["run"]["failures"]
            )
        record["passed"] = not record["failures"]
    except Exception as exc:
        record["error"] = {
            "type": f"{type(exc).__module__}.{type(exc).__qualname__}",
            "message": str(exc),
        }
        record["failures"].append(f"runner error: {type(exc).__name__}: {exc}")
        record["passed"] = False
    finally:
        for label, instance in reversed(environments_to_close):
            try:
                instance.close()
            except Exception as exc:
                close_errors.append(f"{label}: {type(exc).__name__}: {exc}")
        if close_errors:
            record["close_error"] = "; ".join(close_errors)
    return record


def _json_differences(left: Any, right: Any, path: str = "") -> list[dict[str, Any]]:
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        differences: list[dict[str, Any]] = []
        for key in sorted(left.keys() | right.keys(), key=str):
            child_path = f"{path}.{key}" if path else str(key)
            if key not in left or key not in right:
                differences.append(
                    {"path": child_path, "before": left.get(key), "after": right.get(key)}
                )
            else:
                differences.extend(_json_differences(left[key], right[key], child_path))
        return differences
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return [{"path": path, "before": left, "after": right}]
        differences = []
        for index, (old, new) in enumerate(zip(left, right)):
            differences.extend(_json_differences(old, new, f"{path}[{index}]"))
        return differences
    if not _values_match(left, right):
        return [{"path": path, "before": left, "after": right}]
    return []


def compare_run(current: Mapping[str, Any], baseline: Mapping[str, Any]) -> dict[str, Any]:
    """Compare run records case-by-case; this is read-only and never edits fixtures."""

    def case_map(document: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
        cases = document.get("cases")
        if not isinstance(cases, list):
            raise ValueError("comparison input must contain a cases array")
        result: dict[str, Mapping[str, Any]] = {}
        for item in cases:
            if not isinstance(item, Mapping) or not item.get("family") or not item.get("name"):
                raise ValueError("comparison cases require family and name")
            key = f"{item['family']}/{item['name']}"
            if key in result:
                raise ValueError(f"duplicate comparison case {key}")
            result[key] = item
        return result

    current_cases = case_map(current)
    old_cases = case_map(baseline)
    compared: list[dict[str, Any]] = []
    all_keys = sorted(current_cases.keys() | old_cases.keys())
    for key in all_keys:
        if key not in old_cases:
            compared.append({"case": key, "status": "new", "differences": []})
        elif key not in current_cases:
            compared.append({"case": key, "status": "missing", "differences": []})
        else:
            differences = _json_differences(old_cases[key], current_cases[key])
            compared.append(
                {
                    "case": key,
                    "status": "unchanged" if not differences else "changed",
                    "differences": differences,
                }
            )
    return {
        "baseline_path": None,
        "tolerance": CHECK_TOLERANCE,
        "fixture_expectations_modified": False,
        "cases": compared,
    }


def _catalog_hash(cases: Sequence[ScenarioCase]) -> str:
    material = [
        {
            "case": case.key,
            "scenario_sha256": _sha256_file(case.source_path),
            "expected_sha256": _sha256_file(case.expected_path),
        }
        for case in cases
    ]
    return hashlib.sha256(
        json.dumps(material, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _select_cases(
    cases: Sequence[ScenarioCase],
    families: Sequence[str] | None,
    requested_cases: Sequence[str] | None,
) -> list[ScenarioCase]:
    selected_families = set(normalize_family(item) for item in families) if families else set(FAMILIES)
    available = [case for case in cases if case.family in selected_families]
    if not requested_cases:
        return available
    selected: dict[str, ScenarioCase] = {}
    for request in requested_cases:
        if "/" in request:
            family_part, name = request.split("/", 1)
            family = normalize_family(family_part)
            if family not in selected_families:
                raise ScenarioCatalogError(
                    f"case {request!r} is outside the selected family filter"
                )
            matches = [case for case in available if case.family == family and case.name == name]
        else:
            matches = [case for case in available if case.name == request]
        if not matches:
            raise ScenarioCatalogError(f"unknown diagnostic case {request!r}")
        if len(matches) > 1:
            raise ScenarioCatalogError(
                f"case name {request!r} is ambiguous; use family/name"
            )
        selected[matches[0].key] = matches[0]
    return [selected[key] for key in sorted(selected)]


def _write_exclusive(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(document, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    list_parser = subparsers.add_parser("list", help="list all available diagnostic cases")
    list_parser.add_argument("--family", action="append", help="family filter (repeatable)")
    run_parser = subparsers.add_parser("run", help="execute selected fixtures natively")
    run_parser.add_argument("--family", action="append", help="family filter (repeatable)")
    run_parser.add_argument(
        "--case", action="append", help="case name or family/name (repeatable)"
    )
    run_parser.add_argument("--output", type=Path, help="exclusive JSON output path")
    run_parser.add_argument(
        "--compare", type=Path, help="read-only comparison against an earlier run JSON"
    )
    run_parser.add_argument(
        "--quiet",
        action="store_true",
        help="suppress per-state and per-transition JSONL trace lines",
    )
    run_parser.add_argument(
        "--test-dependency-stubs",
        action="store_true",
        help="explicitly use the guarded tests/conftest.py optional-dependency bootstrap",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        requested_families = [normalize_family(item) for item in args.family] if args.family else None
        cases = discover_catalog()
        if args.command == "list":
            selected = _select_cases(cases, requested_families, None)
            for case in selected:
                print(case.key)
            return 0

        selected = _select_cases(cases, requested_families, args.case)
        if not selected:
            raise ScenarioCatalogError("selection contains no diagnostic cases")
        dependency_stub_loaded = (
            _activate_test_dependency_stubs() if args.test_dependency_stubs else False
        )
        run_document: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "runner": "diagnostic_scenarios.py",
            "horizon": HORIZON,
            "catalog_sha256": _catalog_hash(selected),
            "check_tolerance": CHECK_TOLERANCE,
            "accumulated_check_tolerance": TOTAL_CHECK_TOLERANCE,
            "dependency_bootstrap": (
                "explicit_test_dependency_stubs"
                if args.test_dependency_stubs
                else "installed_native_dependencies"
            ),
            "dependency_stub_loaded": dependency_stub_loaded,
            "cases": [],
        }
        if args.quiet:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(
                io.StringIO()
            ):
                run_document["cases"] = [
                    run_case(case, quiet=True) for case in selected
                ]
        else:
            run_document["cases"] = [run_case(case) for case in selected]
        if args.compare:
            baseline_path = args.compare.resolve()
            try:
                baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                raise ScenarioCatalogError(f"cannot read comparison run {baseline_path}: {exc}") from exc
            if not isinstance(baseline, dict):
                raise ScenarioCatalogError("comparison run must contain a JSON object")
            comparison = compare_run(run_document, baseline)
            comparison["baseline_path"] = _display_path(baseline_path)
            run_document["comparison"] = comparison
        output_path = args.output
        if output_path is None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            output_path = (
                REPO_ROOT
                / "output"
                / "diagnostic_scenario_runs"
                / f"diagnostic_run_v{SCHEMA_VERSION}_{stamp}_{run_document['catalog_sha256'][:12]}.json"
            )
        elif not output_path.is_absolute():
            output_path = REPO_ROOT / output_path
        _write_exclusive(output_path, run_document)
        passed = sum(bool(item["passed"]) for item in run_document["cases"])
        print(f"Wrote {passed}/{len(run_document['cases'])} passing case records to {_display_path(output_path)}")
        if "comparison" in run_document:
            changed = sum(item["status"] != "unchanged" for item in run_document["comparison"]["cases"])
            print(f"Comparison: {changed} case(s) differ or are new/missing; expected fixtures unchanged.")
        comparison_ok = all(
            item["status"] == "unchanged"
            for item in run_document.get("comparison", {}).get("cases", [])
        )
        return 0 if passed == len(run_document["cases"]) and comparison_ok else 1
    except (ScenarioCatalogError, ScenarioValidationError, FileExistsError, ValueError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
