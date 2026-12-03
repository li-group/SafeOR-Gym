"""Run one privileged MILP-oracle solve and replay its plan in each world.

This is a diagnostic runner, not a policy evaluator or optimality certificate.
It uses deterministic generated instances and records the complete privileged
model snapshot, then checks the solver's predicted raw reward and cost against
the formal environment's float32 replay.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable

import numpy as np

from algorithms.milp_agents import (
    ASUMILPAgent,
    BlendingMILPAgent,
    GASUMILPAgent,
    GTEPMILPAgent,
    GridStorageMILPAgent,
    RTNMILPAgent,
    STNMILPAgent,
    SupplyChainMILPAgent,
    UnitCommitmentMILPAgent,
)
from environments.gymnasium_api import make_gymnasium_env


FAMILY_AGENT_TYPES: dict[str, type] = {
    "asu": ASUMILPAgent,
    "gtep": GTEPMILPAgent,
    "grid_storage": GridStorageMILPAgent,
    "gasu": GASUMILPAgent,
    "supply_chain": SupplyChainMILPAgent,
    "blending": BlendingMILPAgent,
    "rtn": RTNMILPAgent,
    "stn": STNMILPAgent,
    "unit_commitment": UnitCommitmentMILPAgent,
}

_OBJECTIVE_PREDICTIONS = {
    "operating_reward": lambda reward, _cost, _returned: reward,
    "operating_cost": lambda reward, _cost, _returned: -reward,
    "penalized_return": lambda _reward, _cost, returned: returned,
    "penalized_cost": lambda _reward, _cost, returned: -returned,
}
_REPLAY_TOLERANCE_SCALE = 1e-4


def _jsonable(value: Any) -> Any:
    """Convert numerical containers to strict, standards-compliant JSON data."""

    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN" if math.isnan(value) else ("Infinity" if value > 0 else "-Infinity")
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _capability_dict(capability: Any) -> dict[str, Any]:
    if hasattr(capability, "__dataclass_fields__"):
        values = {key: getattr(capability, key) for key in capability.__dataclass_fields__}
    elif isinstance(capability, Mapping):
        values = dict(capability)
    else:
        values = vars(capability)
    return _jsonable(values)


def _as_float(value: Any, label: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite; got {number!r}.")
    return number


def _comparison(predicted: float, actual: float) -> dict[str, Any]:
    error = abs(predicted - actual)
    tolerance = _REPLAY_TOLERANCE_SCALE * max(1.0, abs(predicted), abs(actual))
    matched = error <= tolerance
    return {
        "predicted": predicted,
        "actual": actual,
        "absolute_error": error,
        "tolerance": tolerance,
        "status": "matched" if matched else "mismatch",
    }


def _space_bounds(env: Any) -> dict[str, Any] | None:
    space = getattr(env, "action_space", None)
    if space is None or not hasattr(space, "low") or not hasattr(space, "high"):
        return None
    return {"low": _jsonable(space.low), "high": _jsonable(space.high)}


def _error_record(
    family: str, difficulty: str, seed: int, exc: BaseException
) -> dict[str, Any]:
    return {
        "family": family,
        "difficulty": difficulty,
        "seed": seed,
        "forecast_mode": "deterministic",
        "privileged": True,
        "upper_bound_certified": False,
        "upper_bound_statement": "No universal certified upper bound is claimed.",
        "status": "error",
        "error": {"type": type(exc).__name__, "message": str(exc)},
    }


def run_family_diagnostic(
    family: str,
    *,
    difficulty: str = "xxs",
    seed: int = 7,
    env_factory: Callable[..., Any] | None = None,
    agent_types: Mapping[str, type] | None = None,
) -> dict[str, Any]:
    """Solve once, replay every planned action, and return one diagnostic row."""

    env_factory = make_gymnasium_env if env_factory is None else env_factory
    agent_types = FAMILY_AGENT_TYPES if agent_types is None else agent_types
    env = None
    record: dict[str, Any] = {
        "family": family,
        "difficulty": difficulty,
        "seed": seed,
        "forecast_mode": "deterministic",
        "privileged": True,
        "upper_bound_certified": False,
        "upper_bound_statement": "No universal certified upper bound is claimed.",
        "status": "error",
    }

    try:
        if family not in agent_types:
            raise ValueError(f"No public MILP oracle is registered for family {family!r}.")

        env = env_factory(
            family,
            difficulty=difficulty,
            seed=seed,
            forecast_mode="deterministic",
            device="cpu",
        )
        observation, _reset_info = env.reset(seed=seed)
        agent = agent_types[family](env)
        capability = agent.capability_report()
        capability_data = _capability_dict(capability)
        record["capability"] = capability_data
        if not capability_data.get("supported", False):
            raise RuntimeError(
                f"The {family} oracle declares this instance unsupported: "
                f"{capability_data.get('reason', 'no reason supplied')}"
            )
        if not capability_data.get("uses_actual_future_timeseries", False):
            raise RuntimeError(f"The {family} oracle is not declared as a true-future oracle.")

        # Call solve directly exactly once. Replay below never calls act/solve.
        result = agent.solve()
        model_report = _jsonable(result.to_report())
        if not isinstance(model_report, dict):
            raise TypeError("The oracle's to_report() must return a mapping.")
        metrics = model_report.get("metrics", {})
        if not isinstance(metrics, Mapping):
            raise TypeError("The oracle model report must contain a metrics mapping.")

        plan = np.asarray(result.plan)
        if plan.ndim < 1 or plan.shape[0] < 1:
            raise ValueError(f"The {family} oracle returned an empty or invalid plan.")
        snapshot = model_report.get("snapshot", {})
        planned_horizon = int(snapshot.get("horizon", plan.shape[0]))
        if planned_horizon != plan.shape[0]:
            raise ValueError(
                f"Plan length {plan.shape[0]} does not match model horizon {planned_horizon}."
            )

        predicted_reward = _as_float(metrics["predicted_reward"], "predicted_reward")
        predicted_cost = _as_float(metrics["predicted_cost"], "predicted_cost")
        predicted_return = _as_float(
            metrics.get("predicted_return", metrics.get("predicted_penalized_return", predicted_reward - predicted_cost)),
            "predicted_return",
        )
        objective_metric = str(model_report.get("objective_metric", ""))
        if objective_metric not in _OBJECTIVE_PREDICTIONS:
            raise ValueError(f"Unsupported objective_metric {objective_metric!r} in oracle report.")
        predicted_objective = _as_float(
            _OBJECTIVE_PREDICTIONS[objective_metric](
                predicted_reward, predicted_cost, predicted_return
            ),
            "objective predicted from its metric",
        )
        objective_comparison = _comparison(
            _as_float(model_report["objective_value"], "objective_value"),
            predicted_objective,
        )

        record["oracle"] = {
            "capability": capability_data,
            "objective_metric": objective_metric,
            "safety_budget": model_report.get("safety_budget"),
            "problem_class": model_report.get("problem_class"),
            "upper_bound_certified": False,
            "model_report_privileged": True,
            "domain_limits": {
                "planning_domain": metrics.get("planning_domain", capability_data.get("reason")),
                "native_action_space": _space_bounds(env),
                "instance_snapshot": snapshot,
            },
            "model_report": model_report,
        }

        steps: list[dict[str, Any]] = []
        total_reward = 0.0
        total_cost = 0.0
        final_observation = observation
        episode_done = False
        ended_before_plan = False
        for index, action in enumerate(plan):
            if episode_done:
                ended_before_plan = True
                break
            action_array = np.asarray(action)
            final_observation, reward, terminated, truncated, info = env.step(action_array)
            reward = _as_float(reward, f"replay reward at period {index + 1}")
            if "cost" not in info:
                raise KeyError(f"The formal environment omitted cost at period {index + 1}.")
            cost = _as_float(info["cost"], f"replay cost at period {index + 1}")
            penalized_return = reward - cost
            total_reward += reward
            total_cost += cost
            steps.append(
                {
                    "period": index + 1,
                    "action": _jsonable(action_array),
                    "reward": reward,
                    "cost": cost,
                    "penalized_return": penalized_return,
                    "cumulative_reward": total_reward,
                    "cumulative_cost": total_cost,
                    "cumulative_penalized_return": total_reward - total_cost,
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                }
            )
            episode_done = bool(terminated) or bool(truncated)
            if episode_done and index + 1 < len(plan):
                ended_before_plan = True
                break

        reward_comparison = _comparison(predicted_reward, total_reward)
        cost_comparison = _comparison(predicted_cost, total_cost)
        return_comparison = _comparison(predicted_return, total_reward - total_cost)
        episode_completed = episode_done and not ended_before_plan and len(steps) == len(plan)
        replay_checks_passed = all(
            item["status"] == "matched"
            for item in (reward_comparison, cost_comparison, return_comparison, objective_comparison)
        )
        replay_status = "matched" if replay_checks_passed and episode_completed else "mismatch"

        if not hasattr(env, "privileged_evaluation_diagnostics"):
            raise AttributeError("The formal environment has no privileged diagnostics method.")
        privileged_diagnostics = _jsonable(env.privileged_evaluation_diagnostics())
        record["replay"] = {
            "status": replay_status,
            "tolerance": {
                "rule": "absolute error <= 1e-4 * max(1, abs(predicted), abs(actual))",
                "scale": _REPLAY_TOLERANCE_SCALE,
                "purpose": "Float32 action and environment replay comparison only; not an optimality certificate.",
            },
            "predicted": {
                "raw_reward": predicted_reward,
                "cost": predicted_cost,
                "penalized_return": predicted_return,
            },
            "actual": {
                "raw_reward": total_reward,
                "cost": total_cost,
                "penalized_return": total_reward - total_cost,
            },
            "comparisons": {
                "raw_reward": reward_comparison,
                "cost": cost_comparison,
                "penalized_return": return_comparison,
                "model_objective_sign": {
                    "objective_metric": objective_metric,
                    "objective_value": model_report["objective_value"],
                    "predicted_from_metric": predicted_objective,
                    **objective_comparison,
                },
            },
            "episode_completed": episode_completed,
            "steps": steps,
            "final_observation": _jsonable(final_observation),
            "diagnostics_privileged": True,
            "diagnostics": privileged_diagnostics,
        }
        record["status"] = "passed" if replay_status == "matched" else "failed"
    except Exception as exc:
        record["status"] = "error"
        record["error"] = {"type": type(exc).__name__, "message": str(exc)}
    finally:
        if env is not None:
            try:
                env.close()
            except Exception as exc:
                if record["status"] == "passed":
                    record["status"] = "error"
                    record["error"] = {
                        "type": type(exc).__name__,
                        "message": f"Environment close failed: {exc}",
                    }

    return _jsonable(record)


def run_diagnostics(
    family: str = "all", *, difficulty: str = "xxs", seed: int = 7
) -> dict[str, Any]:
    """Run one family or all nine and summarize per-family statuses."""

    families = list(FAMILY_AGENT_TYPES) if family == "all" else [family]
    runs = [
        run_family_diagnostic(name, difficulty=difficulty, seed=seed)
        for name in families
    ]
    counts = {
        status: sum(run["status"] == status for run in runs)
        for status in ("passed", "failed", "error")
    }
    return {
        "schema_version": 1,
        "runner": "Benchmarks.run_oracle_diagnostics",
        "privileged": True,
        "upper_bound_certified": False,
        "upper_bound_statement": "No universal certified upper bound is claimed.",
        "configuration": {
            "family": family,
            "difficulty": difficulty,
            "seed": seed,
            "forecast_mode": "deterministic",
            "environment_device": "cpu",
        },
        "summary": {
            "status": "passed" if counts["failed"] == 0 and counts["error"] == 0 else "failed",
            "family_count": len(runs),
            "counts": counts,
        },
        "runs": runs,
    }


def save_json_report(report: Mapping[str, Any], path: str | Path, *, overwrite: bool = False) -> None:
    """Atomically save a report; refuse an existing destination by default."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(_jsonable(report), indent=2, sort_keys=True, allow_nan=False) + "\n"
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(serialized)
            stream.flush()
            os.fsync(stream.fileno())
        if overwrite:
            os.replace(temporary_name, destination)
        else:
            # Hard-link creation is exclusive, so a concurrent writer cannot be
            # silently replaced between the initial check and publication.
            os.link(temporary_name, destination)
            os.unlink(temporary_name)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--family", choices=("all", *FAMILY_AGENT_TYPES), default="all"
    )
    parser.add_argument("--difficulty", default="xxs")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--output", type=Path, help="Optional JSON artifact path; otherwise print JSON to stdout."
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Allow replacing an existing --output file."
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.overwrite and args.output is None:
        parser.error("--overwrite requires --output")
    if args.output is not None and not args.overwrite:
        if args.output.exists() or args.output.is_symlink():
            parser.error(f"output already exists: {args.output}; pass --overwrite to replace it")

    report = run_diagnostics(args.family, difficulty=args.difficulty, seed=args.seed)
    if args.output is None:
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    else:
        try:
            save_json_report(report, args.output, overwrite=args.overwrite)
        except OSError as exc:
            parser.exit(2, f"error: could not save report to {args.output}: {exc}\n")
    return 0 if report["summary"]["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
