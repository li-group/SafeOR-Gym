"""Paired, generated-scenario evaluation across the nine SafeOR-Gym families.

The runner evaluates an untrained RandomAgent baseline or a caller-supplied
frozen-policy factory. A custom factory is trusted local Python code with
signature factory(env=env, run_seed=run_seed); it must return an object with
act(observation). The runner never trains or fine-tunes policies, and act is
called with the observation alone.

This implements the generated scenario-seed track using native environment
factories. Temporal and configuration OOD tracks are not implemented. If a
difficulty changes topology or observation layout, a custom policy factory is
responsible for compatibility.
"""

from __future__ import annotations

import argparse
import importlib
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np


NUMERICAL_COST_TOLERANCE = 1e-5
DEFAULT_RUN_SEEDS = (0, 1, 2)
DEFAULT_SCENARIO_INDICES = (0, 1, 2)
PROTOCOL_NAME = "safeor-gym-nine-family-multiseed-evaluation"
PROTOCOL_VERSION = 1


def _family_names() -> tuple[str, ...]:
    from environments.gymnasium_api import FAMILIES

    return tuple(FAMILIES)


def _default_environment_factory(family: str, **kwargs: Any) -> Any:
    from environments.gymnasium_api import make_gymnasium_env

    return make_gymnasium_env(family, **kwargs)


def _finite_scalar(value: Any, label: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
        raise TypeError(f"{label} must be a finite scalar")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{label} must be a finite scalar") from exc
    if not np.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _observation_array(observation: Any, label: str) -> np.ndarray:
    try:
        result = np.asarray(observation, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{label} must be a finite numeric observation") from exc
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{label} contains a non-finite value")
    return result


def _declared_horizon(env: Any) -> int | None:
    """Find a usable episode bound on the wrapper, native env, or Gym spec."""

    for obj in (env, getattr(env, "legacy_env", None)):
        if obj is None:
            continue
        for name in (
            "max_episode_steps",
            "episode_length",
            "num_periods",
            "time_periods",
            "horizon",
            "T",
        ):
            try:
                value = getattr(obj, name, None)
            except Exception:
                continue
            if isinstance(value, (bool, np.bool_)) or value is None:
                continue
            try:
                numeric = float(value)
            except (TypeError, ValueError, OverflowError):
                try:
                    numeric = float(len(value))
                except (TypeError, ValueError, OverflowError):
                    continue
            if np.isfinite(numeric) and numeric >= 1 and numeric.is_integer():
                return int(numeric)
        spec = getattr(obj, "spec", None)
        max_steps = getattr(spec, "max_episode_steps", None)
        if isinstance(max_steps, (int, np.integer)) and not isinstance(
            max_steps, (bool, np.bool_)
        ):
            if max_steps > 0:
                return int(max_steps)
    return None


def load_policy_factory(specification: str) -> Callable[..., Any]:
    """Load an explicitly trusted local module:function factory."""

    module_name, separator, function_name = specification.partition(":")
    if not separator or not module_name or not function_name or ":" in function_name:
        raise ValueError("policy factory must use the form module:function")
    module = importlib.import_module(module_name)
    factory = getattr(module, function_name, None)
    if not callable(factory):
        raise TypeError(f"custom policy factory {specification!r} is not callable")
    return factory


def evaluate_episode(
    family: str,
    run_seed: int,
    scenario_seed: int,
    *,
    difficulty: str = "xxs",
    policy: str = "random",
    env_factory: Callable[..., Any] | None = None,
    policy_factory: Callable[..., Any] | None = None,
    forecast_tool: str | None = None,
) -> dict[str, Any]:
    """Evaluate one freshly generated native scenario."""

    if env_factory is None:
        env_factory = _default_environment_factory
    kwargs: dict[str, Any] = {"difficulty": difficulty, "seed": scenario_seed}
    if forecast_tool is not None:
        kwargs["forecast_tool"] = forecast_tool
    env = env_factory(family, **kwargs)
    try:
        observation, _reset_info = env.reset(seed=scenario_seed)
        _observation_array(observation, "reset observation")
        if policy == "random":
            from algorithms.random_agents.base import RandomAgent

            policy_object = RandomAgent(env.action_space, seed=run_seed)
        elif policy == "custom":
            if policy_factory is None:
                raise ValueError("a custom policy requires a policy factory")
            policy_object = policy_factory(env=env, run_seed=run_seed)
        else:
            raise ValueError("policy must be 'random' or 'custom'")
        if not callable(getattr(policy_object, "act", None)):
            raise TypeError("policy factory must return an object with act(observation)")

        horizon = _declared_horizon(env)
        raw_return = raw_cost = effective_cost = 0.0
        violation_count = 0
        violation_magnitude_sum = violation_magnitude_max = 0.0
        steps = 0
        terminated = truncated = False
        final_observation = _observation_array(observation, "reset observation")

        while not (terminated or truncated):
            action = policy_object.act(observation)
            try:
                numeric_action = np.asarray(action, dtype=np.float64)
            except (TypeError, ValueError, OverflowError) as exc:
                raise TypeError("policy action must be finite and numeric") from exc
            if not np.all(np.isfinite(numeric_action)):
                raise ValueError("policy action contains a non-finite value")

            transition = env.step(action)
            if not isinstance(transition, (tuple, list)) or len(transition) != 5:
                raise TypeError("environment step must return the Gymnasium five-tuple")
            observation, reward_value, terminated_value, truncated_value, info = transition
            reward = _finite_scalar(reward_value, "step reward")
            if not isinstance(info, Mapping):
                raise TypeError("environment step info must be a mapping")
            if "cost" not in info:
                raise KeyError("environment step info is missing raw cost")
            cost = _finite_scalar(info["cost"], "raw step cost")
            if cost < 0:
                raise ValueError("raw step cost must be nonnegative")
            violation_magnitude = _finite_scalar(
                info.get("violation_magnitude", cost), "raw violation magnitude"
            )
            if violation_magnitude < 0:
                raise ValueError("raw violation magnitude must be nonnegative")
            final_observation = _observation_array(observation, "step observation")
            terminated = bool(terminated_value)
            truncated = bool(truncated_value)
            steps += 1

            raw_return = _finite_scalar(raw_return + reward, "episode raw return")
            raw_cost = _finite_scalar(raw_cost + cost, "episode raw cost")
            if cost >= NUMERICAL_COST_TOLERANCE:
                effective_cost = _finite_scalar(
                    effective_cost + cost, "episode effective cost"
                )
                if violation_magnitude > 0:
                    violation_count += 1
                    violation_magnitude_sum = _finite_scalar(
                        violation_magnitude_sum + violation_magnitude,
                        "violation magnitude sum",
                    )
                    violation_magnitude_max = max(
                        violation_magnitude_max, violation_magnitude
                    )

            if not (terminated or truncated) and horizon is not None and steps >= horizon:
                raise RuntimeError(
                    f"{family} did not terminate or truncate within its declared "
                    f"horizon of {horizon} steps"
                )

        violation_rate = violation_count / steps if steps else 0.0
        violation_magnitude_mean = violation_magnitude_sum / steps if steps else 0.0
        feasible = violation_count == 0
        metrics = {
            "raw_return": raw_return,
            "raw_cost": raw_cost,
            "effective_cost": effective_cost,
            "violation_rate": float(violation_rate),
            "violation_magnitude_mean": float(violation_magnitude_mean),
            "violation_magnitude_max": float(violation_magnitude_max),
            "feasible_episode": float(feasible),
            "steps": float(steps),
        }
        for name, value in metrics.items():
            _finite_scalar(value, f"metric {name}")
        rawdata = {
            "family": family,
            "run_seed": int(run_seed),
            "scenario_seed": int(scenario_seed),
            "raw_return": raw_return,
            "raw_cost": raw_cost,
            "effective_cost": effective_cost,
            "violation_count": violation_count,
            "violation_rate": float(violation_rate),
            "violation_magnitude_sum": violation_magnitude_sum,
            "violation_magnitude_mean": float(violation_magnitude_mean),
            "violation_magnitude_max": float(violation_magnitude_max),
            "feasible_episode": feasible,
            "steps": steps,
            "final_observation": final_observation.tolist(),
        }
        return {"metrics": metrics, "rawdata": rawdata}
    finally:
        close = getattr(env, "close", None)
        if not callable(close):
            raise TypeError("environment must provide close()")
        close()


def _nonnegative_seeds(values: Sequence[int], label: str) -> tuple[int, ...]:
    result: list[int] = []
    for value in values:
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, np.integer)
        ):
            raise TypeError(f"{label} must contain integers")
        item = int(value)
        if item < 0:
            raise ValueError(f"{label} must contain nonnegative integers")
        result.append(item)
    if not result:
        raise ValueError(f"{label} must contain at least one value")
    if len(set(result)) != len(result):
        raise ValueError(f"{label} must not contain duplicates")
    return tuple(result)


def run_multiseed_evaluation(
    *,
    family: str = "all",
    policy: str = "random",
    run_seeds: Sequence[int] = DEFAULT_RUN_SEEDS,
    scenario_indices: Sequence[int] = DEFAULT_SCENARIO_INDICES,
    split: str = "test",
    master_seed: int = 0,
    difficulty: str = "xxs",
    forecast_tool: str | None = None,
    bootstrap_seed: int = 0,
    bootstrap_samples: int = 2000,
    policy_factory_spec: str | None = None,
    policy_factory: Callable[..., Any] | None = None,
    env_factory: Callable[..., Any] | None = None,
    core_evaluator: Callable[..., dict[str, Any]] | None = None,
    seed_mapper: Callable[..., int] | None = None,
) -> dict[str, Any]:
    """Use the core paired seed-grid evaluator separately for each family."""

    family_names = _family_names()
    if family in {"all", "nine"}:
        selected_families = family_names
    elif family in family_names:
        selected_families = (family,)
    else:
        choices = ", ".join(("all", "nine", *family_names))
        raise ValueError(f"unknown family {family!r}; choose from {choices}")
    if policy not in {"random", "custom"}:
        raise ValueError("policy must be 'random' or 'custom'")
    run_seeds = _nonnegative_seeds(run_seeds, "run_seeds")
    scenario_indices = _nonnegative_seeds(scenario_indices, "scenario_indices")
    if isinstance(master_seed, bool) or not isinstance(master_seed, int) or master_seed < 0:
        raise ValueError("master_seed must be a nonnegative integer")
    if isinstance(bootstrap_seed, bool) or not isinstance(bootstrap_seed, int) or bootstrap_seed < 0:
        raise ValueError("bootstrap_seed must be a nonnegative integer")
    if isinstance(bootstrap_samples, bool) or not isinstance(bootstrap_samples, int) or bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be a positive integer")
    if not isinstance(difficulty, str) or not difficulty:
        raise ValueError("difficulty must be a nonempty string")
    if policy == "random" and (policy_factory is not None or policy_factory_spec is not None):
        raise ValueError("a policy factory is only valid with --policy custom")
    if policy == "custom":
        if policy_factory is not None and policy_factory_spec is not None:
            raise ValueError("provide a custom factory or its module:function, not both")
        if policy_factory is None:
            if not policy_factory_spec:
                raise ValueError("--policy custom requires --policy-factory module:function")
            policy_factory = load_policy_factory(policy_factory_spec)
    if env_factory is None:
        env_factory = _default_environment_factory

    if core_evaluator is None or seed_mapper is None:
        from algorithms.evaluation import evaluate_seed_grid, split_seed

        if core_evaluator is None:
            core_evaluator = evaluate_seed_grid
        if seed_mapper is None:
            seed_mapper = split_seed

    scenario_seeds = tuple(
        int(seed_mapper(split, index, master_seed=master_seed))
        for index in scenario_indices
    )
    if any(seed < 0 for seed in scenario_seeds) or len(set(scenario_seeds)) != len(
        scenario_seeds
    ):
        raise ValueError("split_seed must produce unique nonnegative scenario seeds")
    factory_label = policy_factory_spec
    if factory_label is None and policy_factory is not None:
        factory_label = getattr(policy_factory, "__qualname__", repr(policy_factory))
    seed_semantics = (
        "random-policy action RNG seed; not an independent trained policy"
        if policy == "random"
        else "seed passed to caller factory; no automatic policy training"
    )
    base_metadata = {
        "protocol": f"{PROTOCOL_NAME}-v{PROTOCOL_VERSION}",
        "family_track": (
            "canonical nine-family panel"
            if family in {"all", "nine"}
            else "single canonical family"
        ),
        "policy": policy,
        "policy_factory": factory_label,
        "run_seed_semantics": seed_semantics,
        "independent_policy_runs": False if policy == "random" else None,
        "trained_policies": False if policy == "random" else None,
        "automatic_training": False,
        "scenario_track": "generated_scenario_seed",
        "scenario_track_status": "implemented",
        "other_tracks": {
            "temporal_ood": "not_implemented",
            "configuration_ood": "not_implemented",
        },
        "seed_namespace": "algorithms.evaluation.split_seed (versioned)",
        "split": split,
        "master_seed": int(master_seed),
        "scenario_indices": list(scenario_indices),
        "scenario_seeds": list(scenario_seeds),
        "scenario_panel_conditioning": (
            "fixed scenario panel paired across run seeds within each family"
        ),
        "run_seeds": list(run_seeds),
        "difficulty": difficulty,
        "forecast_tool": forecast_tool,
        "numerical_cost_tolerance": NUMERICAL_COST_TOLERANCE,
        "custom_policy_compatibility": (
            "Caller is responsible for compatibility with each family, difficulty, "
            "action space, and observation layout."
            if policy == "custom"
            else None
        ),
    }

    results: dict[str, Any] = {}
    for family_name in selected_families:
        # Selecting one family must not change its bootstrap stream relative
        # to the same family's result in the complete paired panel.
        family_index = family_names.index(family_name)
        metadata = {**base_metadata, "family": family_name}

        def evaluate(
            *,
            run_seed: int,
            scenario_seed: int,
            _family_name: str = family_name,
        ) -> dict[str, Any]:
            return evaluate_episode(
                _family_name,
                run_seed,
                scenario_seed,
                difficulty=difficulty,
                policy=policy,
                env_factory=env_factory,
                policy_factory=policy_factory,
                forecast_tool=forecast_tool,
            )

        results[family_name] = core_evaluator(
            evaluate,
            run_seeds=run_seeds,
            scenario_seeds=scenario_seeds,
            metadata=metadata,
            bootstrap_seed=bootstrap_seed + family_index,
            bootstrap_samples=bootstrap_samples,
        )
    return results


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate random or caller-supplied frozen policies on native generated "
            "scenarios across all nine SafeOR-Gym families."
        )
    )
    parser.add_argument(
        "--family",
        default="all",
        help="all, nine, or one canonical family name",
    )
    parser.add_argument("--policy", choices=("random", "custom"), default="random")
    parser.add_argument(
        "--policy-factory",
        help="trusted local module:function returning an object with act(observation)",
    )
    parser.add_argument(
        "--run-seeds",
        nargs="+",
        type=int,
        default=list(DEFAULT_RUN_SEEDS),
        help="random-policy action RNG seeds, not training seeds",
    )
    parser.add_argument(
        "--scenario-indices",
        nargs="+",
        type=int,
        default=list(DEFAULT_SCENARIO_INDICES),
    )
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--master-seed", type=int, default=0)
    parser.add_argument("--difficulty", default="xxs")
    parser.add_argument("--forecast-tool")
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--output", required=True, help="new JSON manifest path")
    parser.add_argument(
        "--test-dependency-stubs",
        action="store_true",
        help="activate the repository's guarded optional-dependency test stubs",
    )
    return parser


def _prepare_new_output_path(value: str) -> Path:
    path = Path(value).expanduser().resolve()
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _write_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    payload = json.dumps(
        manifest,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    )
    with path.open("x", encoding="utf-8", newline="\n") as output:
        output.write(payload)
        output.write("\n")


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = _build_parser().parse_args(argv)
    output_path = _prepare_new_output_path(args.output)
    stubs_activated = False
    if args.test_dependency_stubs:
        from diagnostic_scenarios import _activate_test_dependency_stubs

        stubs_activated = bool(_activate_test_dependency_stubs())

    results = run_multiseed_evaluation(
        family=args.family,
        policy=args.policy,
        run_seeds=args.run_seeds,
        scenario_indices=args.scenario_indices,
        split=args.split,
        master_seed=args.master_seed,
        difficulty=args.difficulty,
        forecast_tool=args.forecast_tool,
        bootstrap_seed=args.bootstrap_seed,
        bootstrap_samples=args.bootstrap_samples,
        policy_factory_spec=args.policy_factory,
    )
    manifest = {
        "manifest_schema_version": 1,
        "protocol": f"{PROTOCOL_NAME}-v{PROTOCOL_VERSION}",
        "metadata": {
            "family_selection": args.family,
            "policy": args.policy,
            "policy_factory": args.policy_factory,
            "run_seeds": args.run_seeds,
            "scenario_indices": args.scenario_indices,
            "split": args.split,
            "master_seed": args.master_seed,
            "difficulty": args.difficulty,
            "forecast_tool": args.forecast_tool,
            "bootstrap_seed": args.bootstrap_seed,
            "bootstrap_samples": args.bootstrap_samples,
            "test_dependency_stubs_requested": args.test_dependency_stubs,
            "test_dependency_stubs_activated": stubs_activated,
            "run_seed_semantics": (
                "random-policy action RNG seeds; not independent trained policies"
                if args.policy == "random"
                else "caller factory seeds; no automatic policy training"
            ),
            "independent_policy_runs": False if args.policy == "random" else None,
            "trained_policies": False if args.policy == "random" else None,
            "automatic_training": False,
            "scenario_track": "generated_scenario_seed evaluation only",
            "temporal_ood_track": "not_implemented",
            "configuration_ood_track": "not_implemented",
            "custom_policy_compatibility": (
                "caller responsible for family, difficulty, action-space, and "
                "observation-layout compatibility"
                if args.policy == "custom"
                else None
            ),
        },
        "results": results,
    }
    _write_manifest(output_path, manifest)
    print(f"Wrote evaluation manifest: {output_path}")
    return manifest


if __name__ == "__main__":
    main()
