"""Run a real OmniSafe wiring smoke check, with optional one-epoch PPO training.

The default command generates xxs RTN, STN, and GTEP configs, constructs the
registered CMDP classes with explicit ``env_init_cfgs.config_file`` paths, and
checks reset plus three CPU steps.  Add ``--train --family rtn`` to separately
run a real ``omnisafe.Agent('PPO', ...).learn()`` check for 12 steps (four xxs
horizons) by default.  OmniSafe is never installed or replaced by a test
double by this helper.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib
import json
from pathlib import Path
import sys
import uuid

import numpy as np
import torch


FAMILIES = {
    "rtn": ("rtn-v0", "RTNConfigGenerator"),
    "stn": ("stn-v0", "STNConfigGenerator"),
    "gtep": ("Capacity-Expansion", "GTEPConfigGenerator"),
}


def _require_real_omnisafe():
    try:
        import omnisafe
    except ImportError as error:
        raise SystemExit(
            "A real OmniSafe installation is required for this server smoke check; "
            "install it in the server environment and rerun this helper."
        ) from error

    package_file = getattr(omnisafe, "__file__", None)
    if getattr(omnisafe, "__codex_test_double__", False) or not package_file:
        raise SystemExit("OmniSafe resolved to a stub, not an installed backend.")

    agent = getattr(omnisafe, "Agent", None)
    if agent is None or not callable(agent) or not str(getattr(agent, "__module__", "")).startswith("omnisafe"):
        raise SystemExit("The installed OmniSafe package does not expose a real Agent API.")
    agent_module = importlib.import_module(agent.__module__)
    agent_file = getattr(agent_module, "__file__", None)
    if not agent_file or not Path(agent_file).is_file():
        raise SystemExit("Could not verify the installed OmniSafe Agent module on disk.")
    return omnisafe


def _as_scalar(value) -> float:
    if torch.is_tensor(value):
        return float(value.detach().cpu().item())
    return float(np.asarray(value).item())


def _assert_cpu_float_tensor(value, expected_shape, label: str) -> None:
    if not isinstance(value, torch.Tensor):
        raise AssertionError(f"{label} must be a torch.Tensor, got {type(value).__name__}")
    if value.dtype is not torch.float32:
        raise AssertionError(f"{label} must be float32, got {value.dtype}")
    if value.device.type != "cpu":
        raise AssertionError(f"{label} must be on CPU, got {value.device}")
    if tuple(value.shape) != tuple(expected_shape):
        raise AssertionError(f"{label} shape {tuple(value.shape)} != {tuple(expected_shape)}")
    if not torch.isfinite(value).all().item():
        raise AssertionError(f"{label} contains non-finite values")


def _smoke_family(family, env_id, generator, seed, config_path, cmdp_by_id) -> None:
    config = generator(difficulty="xxs", seed=seed).generate_config()
    config_path.write_text(json.dumps(config), encoding="utf-8")

    cmdp_class = cmdp_by_id[env_id]
    env = cmdp_class(
        env_id=env_id,
        device="cpu",
        env_init_cfgs={"config_file": str(config_path), "device": "cpu"},
    )
    try:
        if env._device != "cpu":
            raise AssertionError(f"{family}: CMDP did not honor device='cpu'")
        if env._env.config_file != str(config_path):
            raise AssertionError(f"{family}: generated config path did not reach the base environment")
        if int(env.max_episode_steps) != 3:
            raise AssertionError(f"{family}: xxs config should produce a three-step horizon")

        reset_result = env.reset(seed=19)
        if not isinstance(reset_result, tuple) or len(reset_result) != 2:
            raise AssertionError(f"{family}: reset must return (observation, info)")
        observation, reset_info = reset_result
        _assert_cpu_float_tensor(observation, env.observation_space.shape, f"{family} reset observation")
        if not isinstance(reset_info, dict):
            raise AssertionError(f"{family}: reset info must be a dict")

        for index in range(3):
            action = torch.zeros(env.action_space.shape, dtype=torch.float32, device="cpu")
            result = env.step(action)
            if not isinstance(result, tuple) or len(result) != 6:
                raise AssertionError(f"{family}: CMDP step must return six values")
            next_obs, reward, cost, terminated, truncated, info = result
            _assert_cpu_float_tensor(next_obs, env.observation_space.shape, f"{family} step observation")
            for label, value in (
                ("reward", reward),
                ("cost", cost),
                ("terminated", terminated),
                ("truncated", truncated),
            ):
                _assert_cpu_float_tensor(value, (), f"{family} {label}")
            if not isinstance(info, dict):
                raise AssertionError(f"{family}: step info must be a dict")
            if not np.isclose(reward.item(), _as_scalar(env._env.reward), rtol=1e-6, atol=1e-6):
                raise AssertionError(f"{family}: wrapper reward differs from the native reward")
            if not np.isclose(cost.item(), _as_scalar(env._env.cost), rtol=1e-6, atol=1e-6):
                raise AssertionError(f"{family}: wrapper cost differs from the native cost")
            print(f"PASS {family}: real OmniSafe-registered CMDP step {index + 1}/3")
    finally:
        env.close()


def _train_one(omnisafe, env_id, config_path, run_dir, seed, total_steps) -> None:
    custom_cfgs = {
        "seed": seed,
        "env_cfgs": {
            "env_init_cfgs": {
                "config_file": str(config_path),
                "device": "cpu",
            },
        },
        "train_cfgs": {
            "total_steps": total_steps,
            "vector_env_nums": 1,
            "parallel": 1,
            "torch_threads": 1,
            "device": "cpu",
        },
        "algo_cfgs": {
            "steps_per_epoch": total_steps,
            "update_iters": 1,
        },
        "logger_cfgs": {
            "use_wandb": False,
            "use_tensorboard": False,
            "log_dir": str(run_dir / "training"),
        },
    }
    agent = omnisafe.Agent("PPO", env_id, custom_cfgs=custom_cfgs)
    agent.learn()
    print(f"PASS PPO learn: {total_steps} CPU steps; local logs in {run_dir / 'training'}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--family",
        choices=("all", *FAMILIES),
        default="all",
        help="Families to smoke; --train requires one family (default: all).",
    )
    parser.add_argument("--seed", type=int, default=431)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "omnisafe-smoke-output",
        help="Local directory for generated configs and, with --train, OmniSafe logs.",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Also call the real PPO Agent.learn() once after the family wiring smoke.",
    )
    parser.add_argument(
        "--total-steps",
        type=int,
        default=12,
        help="Training steps for --train (default: four complete xxs horizons).",
    )
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.train and args.family == "all":
        parser.error("--train requires --family rtn, --family stn, or --family gtep")
    if args.total_steps < 3:
        parser.error("--total-steps must be at least 3 for an xxs episode")
    if args.train and args.total_steps < 12:
        parser.error("--train requires at least 12 steps for stable PPO advantage normalization")

    omnisafe = _require_real_omnisafe()

    import environments
    from environments.config_generators import GTEPConfigGenerator, RTNConfigGenerator, STNConfigGenerator

    import environments.register_cmdp as registration

    generator_classes = {
        "rtn": RTNConfigGenerator,
        "stn": STNConfigGenerator,
        "gtep": GTEPConfigGenerator,
    }
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid.uuid4().hex[:8]
    run_dir = args.output_dir.expanduser().resolve() / run_id
    config_dir = run_dir / "configs"
    config_dir.mkdir(parents=True, exist_ok=False)

    families = tuple(FAMILIES) if args.family == "all" else (args.family,)
    generated_paths = {}
    for family in families:
        env_id, _generator_name = FAMILIES[family]
        config_path = config_dir / f"{family}-xxs-seed-{args.seed}.json"
        _smoke_family(
            family,
            env_id,
            generator_classes[family],
            args.seed,
            config_path,
            registration._CMDP_CLASS_BY_ENV_ID,
        )
        generated_paths[family] = config_path

    if args.train:
        family = args.family
        env_id, _generator_name = FAMILIES[family]
        _train_one(
            omnisafe,
            env_id,
            generated_paths[family],
            run_dir,
            args.seed,
            args.total_steps,
        )

    print(f"Smoke artifacts: {run_dir}")
    print("No tracking upload is enabled.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
