"""Build or explicitly run an OmniSafe job from categorized seed files.

This module imports OmniSafe only when --train is supplied. OmniSafe's current
integration consumes one global initialization seed; separate training-order
and action-sampling roles are recorded as inactive for this training path.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping


_ROOT = Path(__file__).resolve().parents[1]


def _seed_paths(family: str, agent: str, experiment_file, world_file, agent_file):
    seed_root = _ROOT / "environments" / "seed_configs"
    agent_root = _ROOT / "algorithms" / "seed_configs"
    return (
        Path(experiment_file).expanduser().resolve()
        if experiment_file is not None else seed_root / "experiment.json",
        Path(world_file).expanduser().resolve()
        if world_file is not None else seed_root / f"{family}.json",
        Path(agent_file).expanduser().resolve()
        if agent_file is not None else agent_root / f"{agent}.json",
    )


def build_training_config(
    *,
    family: str,
    difficulty: str = "m",
    experiment_file: str | Path | None = None,
    world_file: str | Path | None = None,
    agent_file: str | Path | None = None,
    agent: str = "rl",
    overrides: Mapping[str, Any] | None = None,
    run_index: int = 0,
    trial_index: int = 0,
    worker_index: int = 0,
    base_config_file: str | Path | None = None,
    device: str = "cpu",
    total_steps: int = 10_000,
    steps_per_epoch: int = 1_000,
    torch_threads: int = 1,
    log_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Pure OmniSafe custom-config builder; does not import or start OmniSafe."""
    from environments.gymnasium_api import FAMILIES
    from environments.seeding import SeedPlan

    for name, value in (
        ("total_steps", total_steps),
        ("steps_per_epoch", steps_per_epoch),
    ):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if total_steps % steps_per_epoch:
        raise ValueError("total_steps must be divisible by steps_per_epoch")
    family = family.lower()
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}; choose one of {tuple(FAMILIES)}")
    files = _seed_paths(family, agent, experiment_file, world_file, agent_file)
    plan = SeedPlan.from_files(
        *files, family=family, agent=agent, overrides=overrides
    )
    initial_seeds = plan.resolve(
        split="train", run_index=run_index, episode_index=0,
        trial_index=trial_index, worker_index=worker_index,
    )
    try:
        global_seed = initial_seeds["learning"]["initialization"]
    except KeyError as error:
        raise ValueError(
            "the selected agent seed file must define learning.initialization"
        ) from error

    _directory, _class_name, _env_id, _generator = FAMILIES[family]
    seed_envelope = {
        "plan_files": {
            "experiment_file": str(files[0]),
            "world_file": str(files[1]),
            "agent_file": str(files[2]),
        },
        "family": family,
        "agent": agent,
        "overrides": None if overrides is None else dict(overrides),
        "plan_state": plan.to_dict(),
        "split": "train",
        "run_index": run_index,
        "trial_index": trial_index,
        "worker_index": worker_index,
        "externally_consumed_roles": ["learning.initialization"],
        "externally_inactive_roles": {
            "learning.training_order": (
                "OmniSafe exposes one global seed and no independent training-order RNG hook"
            ),
            "execution.action_sampling": (
                "not independently consumed by the OmniSafe training adapter"
            ),
        },
    }
    env_init_cfgs = {
        "difficulty": difficulty,
        "seed_config": seed_envelope,
        "device": device,
    }
    if base_config_file is not None:
        env_init_cfgs["base_config_file"] = str(
            Path(base_config_file).expanduser().resolve()
        )
    config: dict[str, Any] = {
        "seed": int(global_seed),
        "env_cfgs": {
            "env_init_cfgs": env_init_cfgs,
        },
        "train_cfgs": {
            "total_steps": int(total_steps),
            "vector_env_nums": 1,
            "parallel": 1,
            "torch_threads": int(torch_threads),
            "device": device,
        },
        "algo_cfgs": {
            "steps_per_epoch": int(steps_per_epoch),
            "update_iters": 1,
        },
        "logger_cfgs": {
            "use_wandb": False,
            "use_tensorboard": False,
        },
    }
    if log_dir is not None:
        config["logger_cfgs"]["log_dir"] = str(Path(log_dir).expanduser().resolve())
    return config


def main(argv: list[str] | None = None) -> dict[str, Any]:
    from environments.gymnasium_api import FAMILIES

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=tuple(FAMILIES), required=True)
    parser.add_argument("--difficulty", default="m")
    parser.add_argument("--experiment-file", type=Path)
    parser.add_argument("--world-file", type=Path)
    parser.add_argument("--agent-file", type=Path)
    parser.add_argument("--agent", default="rl")
    parser.add_argument("--overrides-file", type=Path)
    parser.add_argument("--base-config-file", type=Path)
    parser.add_argument("--algorithm", default="PPO")
    parser.add_argument("--run-index", type=int, default=0)
    parser.add_argument("--trial-index", type=int, default=0)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--total-steps", type=int, default=10_000)
    parser.add_argument("--steps-per-epoch", type=int, default=1_000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument(
        "--train", action="store_true",
        help="instantiate OmniSafe Agent and run learning; otherwise print config only",
    )
    args = parser.parse_args(argv)
    overrides = (
        None if args.overrides_file is None
        else json.loads(args.overrides_file.read_text(encoding="utf-8"))
    )
    config = build_training_config(
        family=args.family, difficulty=args.difficulty,
        experiment_file=args.experiment_file, world_file=args.world_file,
        agent_file=args.agent_file, agent=args.agent, overrides=overrides,
        run_index=args.run_index, trial_index=args.trial_index,
        worker_index=args.worker_index, base_config_file=args.base_config_file,
        device=args.device, total_steps=args.total_steps,
        steps_per_epoch=args.steps_per_epoch, log_dir=args.log_dir,
    )
    print(json.dumps(config, indent=2, allow_nan=False))
    if args.train:
        from omnisafe import Agent

        env_id = FAMILIES[args.family][2]
        Agent(args.algorithm, env_id, custom_cfgs=config).learn()
    return config


if __name__ == "__main__":
    main()
