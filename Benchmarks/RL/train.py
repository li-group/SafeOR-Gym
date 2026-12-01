"""Launch seeded OmniSafe training jobs for one family or the nine-family panel.

Example Slurm command::

    python -m Benchmarks.RL.train --rl-root "$RL_ROOT" --family all \
        --algorithm all --difficulty m --run-index 0 --device cpu
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .omnisafe_support import ALGORITHMS, DEFAULT_EPISODE_INDICES, train_panel, train_policy


def build_parser() -> argparse.ArgumentParser:
    from environments.gymnasium_api import FAMILIES
    from environments.forecasting import FORECAST_VARIANT_MODES

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rl-root", type=Path, required=True)
    parser.add_argument("--family", default="all", choices=("all", *FAMILIES))
    parser.add_argument("--algorithm", default="all", choices=("all", *ALGORITHMS))
    parser.add_argument("--difficulty", default="m")
    parser.add_argument(
        "--forecast-variant",
        choices=tuple(FORECAST_VARIANT_MODES),
        default="deterministic",
        help="forecast information mode used for training and seeded evaluation",
    )
    parser.add_argument("--run-index", type=int, default=0)
    parser.add_argument("--trial-index", type=int, default=0)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--total-steps", type=int, default=10_000)
    parser.add_argument("--steps-per-epoch", type=int, default=1_000)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--episode-indices", nargs="+", type=int,
        default=list(DEFAULT_EPISODE_INDICES),
        help="seeded validation/test episode indices (default: 0 1 2)",
    )
    parser.add_argument(
        "--skip-evaluation", action="store_true",
        help="train and verify checkpoints without validation/test rollouts",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    from environments.gymnasium_api import FAMILIES
    from environments.seeding import SeedPlan

    args = build_parser().parse_args(argv)
    algorithms = tuple(ALGORITHMS) if args.algorithm == "all" else (args.algorithm,)
    selected_families = tuple(FAMILIES) if args.family == "all" else (args.family,)
    plans = {
        family: SeedPlan.from_files(family=family, agent="rl")
        for family in selected_families
    }
    common = {
        "difficulty": args.difficulty,
        "forecast_variant": args.forecast_variant,
        "run_index": args.run_index,
        "trial_index": args.trial_index,
        "worker_index": args.worker_index,
        "total_steps": args.total_steps,
        "steps_per_epoch": args.steps_per_epoch,
        "torch_threads": args.torch_threads,
        "device": args.device,
        "episode_indices": tuple(args.episode_indices),
        "evaluate": not args.skip_evaluation,
    }
    if args.family == "all":
        result = train_panel(
            seed_plans=plans,
            rl_root=args.rl_root,
            algorithms=algorithms,
            **common,
        )
        print(json.dumps({
            "status": result["status"],
            "panel_manifest": str(args.rl_root.resolve() / f"panel-run-{args.run_index:03d}.json"),
            "job_count": len(result["jobs"]),
            "failure_count": result["failure_count"],
        }, indent=2))
        return 1 if result["status"] != "complete" else 0

    failures = 0
    records = []
    family = args.family
    for algorithm in algorithms:
        run_dir = (
            args.rl_root.expanduser().resolve()
            / family / algorithm / f"run-{args.run_index:03d}"
        )
        try:
            record = train_policy(
                family=family,
                algorithm=algorithm,
                seed_plan=plans[family],
                run_dir=run_dir,
                **common,
            )
        except Exception as error:
            failures += 1
            evidence = run_dir / "evidence.json"
            record = json.loads(evidence.read_text(encoding="utf-8")) if evidence.is_file() else {
                "status": "failed", "training_status": "failed", "error": str(error)
            }
        if record.get("training_status") != "complete" or record.get("evaluation_failures"):
            failures += 0 if record.get("status") == "failed" else 1
        records.append({
            "family": family,
            "algorithm": algorithm,
            "status": record.get("status"),
            "training_status": record.get("training_status"),
            "run_dir": str(run_dir),
            "checkpoint_path": record.get("checkpoint_path"),
        })
    print(json.dumps({"jobs": records, "failure_count": failures}, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
