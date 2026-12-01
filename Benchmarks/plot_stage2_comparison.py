"""Plot completed benchmark cells locally from the comparison JSON summary."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    runs = summary["families"]
    variant = summary.get("forecast_variant", "legacy forecast settings")
    args.output.mkdir(parents=True, exist_ok=False)
    metrics = {
        "raw_return": "Episode reward",
        "raw_cost": "Episode safety cost",
        "decision_seconds": "Decision latency (s/step)",
        "step_seconds": "Simulator latency (s/step)",
    }
    if any("unmet_demand_penalty" in policy["metrics"]
           for family in runs.values() for policy in family.values()):
        metrics["unmet_demand_penalty"] = "Episode unmet-demand penalty"
    for key, title in metrics.items():
        figure, axes = plt.subplots(3, 3, figsize=(14, 10), layout="constrained")
        for axis, (family, policies) in zip(axes.flat, runs.items()):
            names, values, deviations = [], [], []
            for name, result in policies.items():
                metric = result["metrics"].get(key)
                if metric:
                    names.append(f"{name}\n{result['complete']}/{result['attempted']}")
                    values.append(metric["mean"])
                    deviations.append(metric["sd"] or 0)
            if key.endswith("_seconds"):
                axis.scatter(range(len(names)), values)
                axis.set_xticks(range(len(names)), names)
                if values and min(values) > 0:
                    axis.set_yscale("log")
            else:
                axis.bar(names, values, yerr=deviations, capsize=2)
            axis.set_title(family)
            axis.tick_params(axis="x", labelrotation=35)
            axis.grid(axis="y", alpha=0.25)
        for axis in list(axes.flat)[len(runs):]:
            axis.set_visible(False)
        detail = "mean, log scale" if key.endswith("_seconds") else "mean ± scenario SD"
        figure.suptitle(f"{title} ({detail}) · {variant}")
        figure.savefig(args.output / f"{key}.png", dpi=160)
        plt.close(figure)


if __name__ == "__main__":
    main()
