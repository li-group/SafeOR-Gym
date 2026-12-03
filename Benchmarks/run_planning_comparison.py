"""Compare causal rolling solvers and Qwen with a privileged full-horizon oracle."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from math import isfinite
from pathlib import Path
from statistics import mean, stdev
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from Benchmarks.overestimate_diagnostics import _make_agent
from Benchmarks.run_oracle_diagnostics import FAMILY_AGENT_TYPES, _comparison
from algorithms.llm_agents.qwen_agent import make_qwen_policy
from algorithms.optimization_agents.rolling import (
    RollingPolicy, RollingSolver, asu_lp_action, resource_network_lp_action,
)
from environments.config_generators.planning import (
    LONG_PLANNING_CASES, PLANNING_CASES, PLANNING_HORIZONS,
    SURPLUS_TERMS, make_planning_config, with_surplus_charge,
)
from environments.forecasting import FORECAST_VARIANT_MODES
from environments.gymnasium_api import FAMILIES, SafeORGymnasiumEnv, _load
from environments.seeded_configs import generate_seeded_config
from environments.seeding import SeedPlan


POLICIES = ("rolling_lp", "rolling_milp", "oracle", "qwen")
METRICS = ("reward", "safety_cost", "unmet_demand", "surplus_charge", "runtime_seconds")


def _fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def make_policy(env, family, name, args, decoding_seed, charge):
    if name == "qwen":
        return make_qwen_policy(family, env, args.model, decoding_seed, operating_charge=charge)
    solver = RollingSolver(args.solver, lp=name == "rolling_lp", seconds=args.solve_seconds)
    if family == "supply_chain" and name in {"rolling_lp", "rolling_milp"} and args.solver.startswith("gurobi"):
        # Keep inventory and accumulated holding/backlog residuals within replay tolerance.
        solver.solver.options["FeasibilityTol"] = 1e-9
    if name == "oracle":
        result = FAMILY_AGENT_TYPES[family](env, solver=solver).solve()
        actions = iter(result.plan)
        return SimpleNamespace(act=lambda _observation: next(actions), solver=solver,
                               oracle=result)
    if name == "rolling_lp" and family == "asu":
        return SimpleNamespace(act=lambda obs: asu_lp_action(env, obs, solver), solver=solver)
    if name == "rolling_lp" and family in {"rtn", "stn"}:
        return SimpleNamespace(act=lambda obs: resource_network_lp_action(family, env, obs, solver),
                               solver=solver)
    rolling = RollingPolicy(family, env, solver, _make_agent(family, env, solver))
    if name == "rolling_lp" and family == "gasu":
        from algorithms.milp_agents.base import MILPOracleError

        # The relaxed state network can split one compressor across incompatible
        # maintenance paths. Use the integer rolling solve when no arc is executable.
        def repaired_action(observation):
            try:
                return rolling.act(observation)
            except MILPOracleError as error:
                reason = str(error)
                if not any(message in reason for message in ("omitted a compressor transition",
                                                            "violates the zero-safety-cost budget")):
                    raise
                integer_solver = RollingSolver(args.solver, lp=False, seconds=args.solve_seconds)
                action = _make_agent(family, env, integer_solver).act(observation)
                solver.last_solve = {"lp": solver.last_solve, "repair": integer_solver.last_solve,
                                     "repair_fallback": f"GASU LP action invalid; rolling MILP ({reason})"}
                return action

        return SimpleNamespace(act=repaired_action, solver=solver)
    return rolling


def evaluate(family, name, config_file, args, reset_seed, decoding_seed, charge, identity):
    directory, class_name, env_id, _ = FAMILIES[family]
    row = dict(identity, policy=name, charged=charge["rate"] > 0.0, charge=charge, steps=[])
    try:
        # Suppress native/solver chatter but retain per-step solve and model evidence.
        with redirect_stdout(StringIO()):
            native = getattr(_load(directory), class_name)(env_id, config_file=str(config_file), device="cpu")
            horizon = charge["episode_horizon"]
            if native.T != horizon:
                raise ValueError(f"Configured horizon {horizon} disagrees with simulator horizon {native.T}")
            with SafeORGymnasiumEnv(native, family=family) as env:
                observation, _ = env.reset(seed=reset_seed)
                row["initial_observation_sha256"] = _fingerprint(observation.tolist())
                begin = perf_counter()
                policy = make_policy(env, family, name, args, decoding_seed, charge)
                row["setup_seconds"] = perf_counter() - begin
                if name == "oracle":
                    result = policy.oracle
                    row["oracle"] = {
                        "objective": float(result.objective_value), "metric": result.objective_metric,
                        "problem_class": result.problem_class,
                        "predicted_reward": float(result.metrics["predicted_reward"]),
                        "predicted_safety_cost": float(result.metrics["predicted_cost"]),
                    }

                for t in range(horizon):
                    decision = {"t": t, "observation": observation.tolist()}
                    row["steps"].append(decision)
                    begin = perf_counter()
                    try:
                        action = np.asarray(policy.act(observation), dtype=env.action_space.dtype)
                    finally:
                        decision["decision_seconds"] = perf_counter() - begin
                        solver = getattr(policy, "solver", None)
                        solver_report = None if solver is None else solver.last_solve
                        decision["solver"] = solver_report
                        decision["fallback_reason"] = (getattr(policy, "fallback_reason", None)
                                                       or (solver_report or {}).get("repair_fallback"))
                        if name == "qwen":
                            decision["model_call"] = policy.backend.last_call
                            decision["physical_action"] = policy.last_physical_action
                    decision["action"] = action.tolist()
                    if action.shape != env.action_space.shape or not np.all(np.isfinite(action)):
                        raise ValueError("Policy returned an invalid action")
                    begin = perf_counter()
                    observation, reward, terminated, truncated, info = env.step(action)
                    decision.update(step_seconds=perf_counter() - begin, reward=float(reward),
                                    safety_cost=float(info["cost"]), unmet_demand=float(info["unmet_demand"]),
                                    surplus_charge=float(info["surplus_charge"]))
                    if "backup_generation" in info:
                        decision["backup_generation"] = float(info["backup_generation"])
                    if terminated or truncated:
                        if t != horizon - 1 or truncated:
                            raise RuntimeError(f"episode ended after {t + 1} of {horizon} periods (truncated={truncated})")
                        break
                else:
                    raise RuntimeError(f"episode did not terminate after {horizon} periods")

        row["metrics"] = {key: sum(step[key] for step in row["steps"]) for key in METRICS[:-1]}
        row["metrics"]["runtime_seconds"] = row["setup_seconds"] + sum(
            step["decision_seconds"] + step["step_seconds"] for step in row["steps"]
        )
        if name == "oracle":
            report = row["oracle"]
            report["reward_replay"] = _comparison(report["predicted_reward"], row["metrics"]["reward"])
            report["safety_cost_replay"] = _comparison(report["predicted_safety_cost"], row["metrics"]["safety_cost"])
            if any(report[key]["status"] != "matched" for key in ("reward_replay", "safety_cost_replay")):
                raise RuntimeError("Oracle predicted reward or safety cost disagreed with its native replay")
        row["status"] = "passed"
    except Exception as error:
        row.update(status="failed", error=f"{type(error).__name__}: {error}")
    return row


def summarize(rows, *, by_case=True):
    groups = defaultdict(dict)
    failures = []
    for row in rows:
        scenario = (row["case"], row["forecast_variant"], row["episode"])
        group = (row["family"], row["policy"], *scenario[:2]) if by_case else (row["family"], row["policy"])
        groups[group].setdefault(scenario, {})[row["charged"]] = row
        if row["status"] != "passed":
            failures.append({key: row[key] for key in (
                "family", "case", "forecast_variant", "episode", "policy", "charged", "error",
            )})
    summary = []
    for (family, policy, *scenario_group), episodes in sorted(groups.items()):
        matched = []
        for pair in episodes.values():
            if len(pair) != 2 or any(row["status"] != "passed" for row in pair.values()):
                continue
            off, on = pair[False], pair[True]
            if any(off[key] != on[key] for key in ("world_sha256", "initial_observation_sha256")):
                raise ValueError("Charged and free runs must start from identical scenarios and forecasts")
            matched.append((off["metrics"], on["metrics"]))
        metrics = {}
        for key in METRICS:
            if matched:
                deltas = [on[key] - off[key] for off, on in matched]
                metrics[key] = {
                    "off_mean": mean(off[key] for off, _ in matched),
                    "on_mean": mean(on[key] for _, on in matched),
                    "delta_mean": mean(deltas), "delta_sd": stdev(deltas) if len(deltas) > 1 else None,
                }
        by_charge = {}
        for enabled, label in ((False, "off"), (True, "on")):
            selected = [pair[enabled] for pair in episodes.values() if enabled in pair]
            if not selected:
                continue
            passed = [row["metrics"] for row in selected if row["status"] == "passed"]
            charge_metrics = {}
            for key in METRICS:
                values = [row[key] for row in passed]
                if values:
                    charge_metrics[key] = dict(mean=mean(values), sd=stdev(values) if len(values) > 1 else None)
            by_charge[label] = dict(attempted=len(selected), passed=len(passed), metrics=charge_metrics)
        group_report = dict(family=family, policy=policy, paired=len(matched), by_charge=by_charge,
                            attempted=len(episodes), metrics=metrics,
                            fallback_steps=sum(bool(step.get("fallback_reason"))
                                               for pair in episodes.values() for row in pair.values()
                                               for step in row.get("steps", [])))
        if scenario_group:
            group_report["case"], group_report["forecast_variant"] = scenario_group
        summary.append(group_report)
    return summary, failures


def audit_matched_rollouts(rows):
    """Check that every policy saw the same starting world and public observation."""
    fingerprints = {}
    for row in rows:
        key = tuple(row[field] for field in ("family", "case", "forecast_variant", "episode", "charged"))
        if "initial_observation_sha256" not in row:
            continue
        current = row["world_sha256"], row["initial_observation_sha256"]
        if fingerprints.setdefault(key, current) != current:
            raise ValueError(f"Policies started from different scenarios or observations for {key}")


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    scenarios = []
    charge_settings = {"off": (False,), "on": (True,), "both": (False, True)}[args.charges]
    with TemporaryDirectory(prefix="safeor-planning-") as temp, (args.output / "episodes.jsonl").open("x", encoding="utf8") as stream:
        config_file = Path(temp) / "config.json"
        for family in args.families:
            world_plan = SeedPlan.from_files(family=family, agent="rl")
            llm_plan = SeedPlan.from_files(family=family, agent="llm")
            for episode in args.episode:
                seeds = world_plan.resolve(split="test", episode_index=episode)
                decoding_seed = llm_plan.resolve(split="test", episode_index=episode)["execution"]["llm_decoding"]
                for variant in args.variant:
                    base = generate_seeded_config(family, "m", seeds=seeds,
                                                  forecast_mode=FORECAST_VARIANT_MODES[variant])
                    for case in args.case:
                        world = make_planning_config(base, family, case, horizon=args.horizon) if case != "base" else base
                        identity = dict(family=family, case=case, forecast_variant=variant, episode=episode,
                                        world_sha256=_fingerprint(world), reset_seed=seeds["information"]["forecast_error"])
                        scenario = dict(identity, resolved_seeds=seeds, qwen_decoding_seed=decoding_seed, configs={})
                        scenarios.append(scenario)
                        for enabled in charge_settings:
                            config = with_surplus_charge(world, family, enabled)
                            rate, quantity = SURPLUS_TERMS[family]
                            charge = {"rate": rate if enabled else 0.0, "per_unit_of": quantity,
                                      "episode_horizon": args.horizon}
                            config_file.write_text(json.dumps(config, allow_nan=False), encoding="utf8")
                            scenario["configs"]["on" if enabled else "off"] = dict(
                                sha256=_fingerprint(config), charge_rate=charge["rate"])
                            for name in args.policies:
                                row = evaluate(family, name, config_file, args, identity["reset_seed"],
                                               decoding_seed, charge, identity)
                                records.append(row)
                                stream.write(json.dumps(row, allow_nan=False) + "\n")
                                stream.flush()
                                print(f"{family} {case} {variant} {episode} charge={charge['rate']} {name}: "
                                      f"{row.get('error', row['status'])}", flush=True)
    groups, failures = summarize(records)
    families, _ = summarize(records, by_case=False)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    changes = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                             capture_output=True, text=True, check=False)
    summary = dict(revision=revision.stdout.strip(), working_tree_modified=bool(changes.stdout.strip()),
                   split="test", horizon=args.horizon, charges=args.charges, model=args.model, solver=args.solver,
                   solve_seconds=args.solve_seconds, families=families, groups=groups, failures=failures)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8")
    manifest = dict(revision=summary["revision"], working_tree_modified=summary["working_tree_modified"],
                    split="test", topology_size="m", horizon=args.horizon, forecast_window=4,
                    forecast_modes={key: FORECAST_VARIANT_MODES[key] for key in args.variant},
                    charges=args.charges, policies=list(args.policies), model=args.model,
                    solver=args.solver, solve_seconds=args.solve_seconds,
                    scenarios=scenarios, rollouts=len(records), failures=len(failures))
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf8")
    audit_matched_rollouts(records)
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", nargs="+", choices=tuple(FAMILIES))
    parser.add_argument("--horizon", type=int, choices=PLANNING_HORIZONS, default=12)
    parser.add_argument("--charges", choices=("on", "off", "both"),
                        help="Surplus charges (default: both at 12 periods, on at 24 and 48 periods)")
    parser.add_argument("--case", nargs="+", choices=("base", *PLANNING_CASES, *LONG_PLANNING_CASES))
    parser.add_argument("--variant", nargs="+", choices=tuple(FORECAST_VARIANT_MODES), default=tuple(FORECAST_VARIANT_MODES))
    parser.add_argument("--episode", nargs="+", type=int, default=(0,))
    parser.add_argument("--policies", nargs="+", choices=POLICIES)
    parser.add_argument("--solver", default="gurobi_direct")
    parser.add_argument("--solve-seconds", type=float, default=20)
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.charges = args.charges or ("both" if args.horizon == 12 else "on")
    args.families = args.families or tuple(FAMILIES)
    args.case = args.case or (PLANNING_CASES if args.horizon == 12 else LONG_PLANNING_CASES)
    args.policies = args.policies or ("rolling_lp", "rolling_milp", "qwen")
    if args.horizon != 12 and "base" in args.case:
        parser.error("base is available only for 12-period runs")
    if args.horizon == 12 and set(args.case) & set(LONG_PLANNING_CASES):
        parser.error("easy, medium, and hard are available for 24- and 48-period runs")
    if min(args.episode) < 0 or not isfinite(args.solve_seconds) or args.solve_seconds <= 0:
        parser.error("episode indices must be nonnegative and solve-seconds must be positive and finite")
    for values in (args.families, args.case, args.variant, args.episode, args.policies):
        if len(set(values)) != len(values):
            parser.error("each list of selection arguments must contain distinct values")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
