"""Verify an OmniSafe run from its progress CSV and plot training metrics."""

import argparse
import csv
import json
import math
from pathlib import Path


def report_training(progress: Path, output: Path, expected_steps: int, *, plot: bool = True) -> dict:
    with progress.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    columns = ("TotalEnvSteps", "Metrics/EpRet", "Metrics/EpCost")
    series = {column: [float(row[column]) for row in rows] for column in columns}
    steps, returns, costs = (series[column] for column in columns)
    if not steps or not all(math.isfinite(x) for values in series.values() for x in values):
        raise ValueError("Training progress must contain finite step, return and cost values")
    if steps[0] <= 0 or any(a >= b for a, b in zip(steps, steps[1:])):
        raise ValueError("Training step counts must be positive and strictly increasing")

    checkpoints = sorted(
        path.name for path in (progress.parent / "torch_save").glob("*.pt")
        if path.is_file() and path.stat().st_size
    )
    complete = steps[-1] >= expected_steps
    result = {
        "training_steps_complete": complete,
        "expected_steps": expected_steps,
        "recorded_steps": steps[-1],
        "logged_epochs": len(rows),
        "first_episode_return": returns[0],
        "last_episode_return": returns[-1],
        "first_episode_cost": costs[0],
        "last_episode_cost": costs[-1],
        "checkpoint_files": checkpoints,
    }
    if plot:
        result["plot"] = "training_curves.png"
        plot_training(steps, returns, costs, output / result["plot"])
    with (output / "training_report.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    return result


def plot_training(steps, returns, costs, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 6), layout="constrained")
    try:
        axes[0].plot(steps, returns)
        axes[0].set_ylabel("Mean episode return")
        axes[1].plot(steps, costs, color="tab:orange")
        axes[1].set_ylabel("Mean episode cost")
        axes[1].set_xlabel("Environment steps")
        for axis in axes:
            axis.grid(alpha=0.3)
        figure.savefig(path, dpi=160)
    finally:
        plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("progress", type=Path)
    parser.add_argument("--expected-steps", type=int, default=12000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-plot", action="store_true", help="write only the verification JSON")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    result = report_training(args.progress, args.output, args.expected_steps, plot=not args.no_plot)
    return 0 if result["training_steps_complete"] and result["checkpoint_files"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
