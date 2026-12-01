"""Evaluate categorized seed plans using the shared episode metrics and seed grid."""
from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
from pathlib import Path


def run_panel(*, families, difficulty="xxs", split="test", run_indices=(0, 1, 2),
              episode_indices=(0, 1, 2), trial_index=0, experiment_file=None,
              world_file=None, agent_file=None, overrides=None,
              bootstrap_seed=0, bootstrap_samples=2000):
    from algorithms.evaluation import evaluate_seed_grid
    from algorithms.random_agents.base import RandomAgent
    from Benchmarks.run_multiseed_evaluation import evaluate_episode
    from environments.seeding import SeedPlan
    from environments.seeded_env import make_seeded_gymnasium_env

    families = tuple(families)
    if not families:
        raise ValueError("at least one family is required")
    if world_file is not None and len(families) != 1:
        raise ValueError("a family-specific world seed file requires one family")
    reports = {}
    for family in families:
        plan = SeedPlan.from_files(experiment_file, world_file, agent_file,
                                   family=family, agent="random", overrides=overrides)

        def evaluate(*, run_seed, scenario_seed):
            created = {}

            def make_env(_family, **unused):
                env = make_seeded_gymnasium_env(
                    _family, difficulty=difficulty, seed_plan=plan, split=split,
                    run_index=run_seed, trial_index=trial_index,
                )
                created["env"] = env
                return env

            def make_policy(*, env, run_seed):
                seed = env.seed_manifest["seeds"]["execution"]["action_sampling"]
                return RandomAgent(env.action_space, seed=seed)

            # Legacy worlds print configuration values; keep them out of the
            # CLI stream. Full seed/config provenance is in the saved record.
            with contextlib.redirect_stdout(io.StringIO()):
                result = evaluate_episode(
                    family, run_seed, scenario_seed, difficulty=difficulty,
                    policy="custom", env_factory=make_env, policy_factory=make_policy,
                )
            manifest = copy.deepcopy(created["env"].seed_manifest)
            roles = manifest.setdefault("seed_roles", {"consumed": [], "inactive": []})
            roles["inactive"] = [
                entry for entry in roles["inactive"]
                if entry["role"] != "execution.action_sampling"
            ]
            roles["consumed"].append({
                "role": "execution.action_sampling",
                "consumer": "RandomAgent local NumPy generator in evaluator",
            })
            result["rawdata"]["seed_manifest"] = manifest
            return result

        reports[family] = evaluate_seed_grid(
            evaluate, run_seeds=tuple(run_indices), scenario_seeds=tuple(episode_indices),
            metadata={
                "family": family, "split": split, "difficulty": difficulty,
                "policy": "random", "trained_policies": False,
                "run_seed_semantics": "policy run index, not an RL training run",
                "scenario_seed_semantics": "episode index, not the resolved world seed",
                "trial_index": trial_index, "seed_plan": plan.to_dict(),
            },
            bootstrap_seed=bootstrap_seed, bootstrap_samples=bootstrap_samples,
        )
    return {"schema_version": 1, "reports": reports}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", default="all")
    parser.add_argument("--difficulty", default="xxs")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--run-indices", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--episode-indices", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--trial-index", type=int, default=0)
    parser.add_argument("--experiment-file")
    parser.add_argument("--world-file")
    parser.add_argument("--agent-file")
    parser.add_argument("--overrides-file")
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--test-dependency-stubs", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    if args.test_dependency_stubs:
        from diagnostic_scenarios import _activate_test_dependency_stubs
        _activate_test_dependency_stubs()
    from environments.gymnasium_api import FAMILIES
    if args.family != "all" and args.family not in FAMILIES:
        parser.error(f"unknown family {args.family!r}")
    overrides = None
    if args.overrides_file:
        overrides = json.loads(Path(args.overrides_file).read_text(encoding="utf-8"))
    report = run_panel(
        families=tuple(FAMILIES) if args.family == "all" else (args.family,),
        difficulty=args.difficulty, split=args.split, run_indices=args.run_indices,
        episode_indices=args.episode_indices, trial_index=args.trial_index,
        experiment_file=args.experiment_file, world_file=args.world_file,
        agent_file=args.agent_file, overrides=overrides,
        bootstrap_seed=args.bootstrap_seed, bootstrap_samples=args.bootstrap_samples,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(f"Saved categorized seed evaluation: {args.output}")
    return report


if __name__ == "__main__":
    main()

