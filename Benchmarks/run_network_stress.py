"""Replay RTN/STN baselines on controlled medium-instance stress cases."""

import argparse
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from math import isfinite
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from Benchmarks.overestimate_diagnostics import _make_agent
from Benchmarks.run_stage2_comparison import make_periodic_network_policy
from algorithms.optimization_agents.rolling import RollingSolver, resource_network_lp_action
from algorithms.milp_agents.rtn_agent import RTNMILPAgent
from algorithms.milp_agents.stn_agent import STNMILPAgent
from environments.forecasting import FORECAST_VARIANT_MODES
from environments.gymnasium_api import FAMILIES, SafeORGymnasiumEnv, _load
from environments.penalties import threshold_violation
from environments.seeded_configs import generate_seeded_config
from environments.seeding import SeedPlan


FAMILIES_TO_TEST = ("rtn", "stn")
POLICIES = ("periodic", "rolling", "lp", "oracle", "idle")


def _policy(env, family, name, solver_name, solve_seconds):
    if name == "periodic":
        return make_periodic_network_policy(family, env).act
    if name == "idle":
        return lambda obs: env.action_space.low.copy()
    if name == "oracle":
        agent_type = RTNMILPAgent if family == "rtn" else STNMILPAgent
        solver = RollingSolver(solver_name, lp=False, seconds=solve_seconds)
        result = agent_type(env, solver=solver).solve()
        actions = iter(result.plan)
        return lambda obs: next(actions)
    solver = RollingSolver(solver_name, lp=name == "lp", seconds=solve_seconds)
    if name == "lp":
        return lambda obs: resource_network_lp_action(family, env, obs, solver)
    return _make_agent(family, env, solver).act


def replay(family, variant, case, level, episode, policy, config, path, solver, solve_seconds):
    """Score actions through the same native dynamics as the comparison panel."""
    directory, class_name, env_id, _ = FAMILIES[family]
    steps = []
    case_data = {k: v for k, v in config.items() if k != "forecast"}
    row = {
        "family": family, "variant": variant, "case": case, "level": level,
        "episode": episode, "policy": policy, "steps": steps,
        "world_sha256": sha256(json.dumps(case_data, sort_keys=True).encode()).hexdigest(),
        "disposal_rates": {p: float(spec.get("disposal_cost", 0.0))
                           for p, spec in config["products"].items()},
    }
    try:
        with redirect_stdout(StringIO()):
            native = getattr(_load(directory), class_name)(env_id, config_file=str(path), device="cpu")
            with SafeORGymnasiumEnv(native, family=family) as env:
                observation, _ = env.reset(seed=config["forecast"]["seed"])
                row["initial_observation"] = observation.tolist()
                products = native.products
                indices = [native.resources.index(p) for p in products]
                # The medium cases use positive production lags, and no task consumes
                # a finished product. Demand can therefore use the inventory at action time.
                product_names = set(products)
                for task in config["tasks"].values():
                    if product_names & (task["raw_dist"].keys() | task["int_react_dist"].keys()):
                        raise ValueError("stress diagnostics require tasks to leave finished stock untouched")
                    if any((task["p"][p] if family == "stn" else task["tau"]) < 1
                           for p in product_names & task["prod_dist"].keys()):
                        raise ValueError("stress diagnostics require positive finished-product lead times")
                begin = perf_counter()
                act = _policy(env, family, policy, solver, solve_seconds)
                row["setup_seconds"] = perf_counter() - begin
                for t in range(native.T):
                    stock = native.inventory[indices].copy()
                    demand = np.array([-config["demand"][p][str(t + 1)] for p in products])
                    unmet = np.maximum(0, demand - np.maximum(0, stock - native.lower_bounds[indices]))
                    available = {r: float(native.inventory[native.resources.index(r)])
                                 for r in config["equipments"]}
                    begin = perf_counter()
                    action = act(observation)
                    decision_seconds = perf_counter() - begin
                    observation, reward, terminated, truncated, info = env.step(action)
                    steps.append({
                        "t": t, "reward": float(reward), "safety_cost": float(info["cost"]),
                        "unmet_units": unmet.tolist(), "decision_seconds": decision_seconds,
                        "product_stock": stock.tolist(), "equipment_available": available,
                        "demand": demand.tolist(), "action": action.tolist(),
                    })
                    if terminated or truncated:
                        break
                if len(steps) != native.T:
                    raise RuntimeError(f"episode ended at {len(steps)} of {native.T} periods")
                row["reward_components"] = {
                    k.split("/", 1)[1]: float(v) for k, v in native.env_spec_log.items()
                    if k.startswith("Rewards/")
                }
                row["ending_product_stock"] = native.inventory[indices].tolist()
                row["pending_finished_goods"] = {
                    p: sum(float(q) for arrivals in native.delayed_production_queue.values()
                           for r, q in arrivals if r == p)
                    for p in products
                }
                expected_disposal = sum(
                    (max(0.0, stock) + row["pending_finished_goods"][p]) * row["disposal_rates"][p]
                    for p, stock in zip(products, row["ending_product_stock"])
                )
                if not np.isclose(expected_disposal, row["reward_components"].get("disposal_cost", 0.0)):
                    raise ValueError("finished stock and pipeline disagree with the native disposal charge")
                shortage_penalty = sum(
                    1.5 * threshold_violation(q, native.penalty_threshold) * config["products"][p]["cost"]
                    for step in steps for p, q in zip(products, step["unmet_units"])
                )
                if not np.isclose(shortage_penalty, row["reward_components"]["unmet_penalty"], atol=1e-4):
                    raise ValueError("reconstructed shortages disagree with the native reward ledger")
        row.update(
            status="passed", reward=sum(s["reward"] for s in steps),
            safety_cost=sum(s["safety_cost"] for s in steps),
            unmet_units=sum(sum(s["unmet_units"]) for s in steps),
            decision_seconds=mean(s["decision_seconds"] for s in steps),
        )
    except Exception as error:
        row.update(status="failed", error=f"{type(error).__name__}: {error}")
    return row


def main():
    from environments.config_generators.network_stress import STRESS_SCENARIOS, make_network_stress_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", nargs="+", choices=FAMILIES_TO_TEST, default=FAMILIES_TO_TEST)
    parser.add_argument("--variant", nargs="+", choices=tuple(FORECAST_VARIANT_MODES),
                        default=tuple(FORECAST_VARIANT_MODES))
    parser.add_argument("--case", nargs="+", choices=("base", *STRESS_SCENARIOS),
                        default=("base", *STRESS_SCENARIOS))
    parser.add_argument("--level", nargs="+", type=int, choices=(1, 2, 3), default=(1, 2, 3))
    parser.add_argument("--episode", nargs="+", type=int, default=(0, 1, 2))
    parser.add_argument("--policy", nargs="+", choices=POLICIES, default=POLICIES[:-1])
    parser.add_argument("--solver", default="gurobi_direct")
    parser.add_argument("--solve-seconds", type=float, default=20)
    parser.add_argument("--disposal-rate", type=float, default=0.0,
                        help="terminal charge per unit of leftover finished goods")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not isfinite(args.disposal_rate) or args.disposal_rate < 0:
        parser.error("--disposal-rate must be finite and nonnegative")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    errors = 0
    with args.output.open("x", encoding="utf-8") as stream, TemporaryDirectory() as temporary:
        path = Path(temporary) / "config.json"
        for family in args.family:
            plan = SeedPlan.from_files(family=family, agent="rl")
            for episode in args.episode:
                seeds = plan.resolve(split="test", episode_index=episode)
                for variant in args.variant:
                    base = generate_seeded_config(
                        family, seeds=seeds, forecast_mode=FORECAST_VARIANT_MODES[variant],
                    )
                    if args.disposal_rate:
                        for product in base["products"].values():
                            product["disposal_cost"] = args.disposal_rate
                    for case in args.case:
                        for level in (0,) if case == "base" else args.level:
                            config = base if case == "base" else make_network_stress_config(base, case, level=level)
                            path.write_text(json.dumps(config), encoding="utf-8")
                            for policy in args.policy:
                                row = replay(family, variant, case, level, episode, policy, config,
                                             path, args.solver, args.solve_seconds)
                                stream.write(json.dumps(row, allow_nan=False) + "\n")
                                stream.flush()
                                if row["status"] == "failed":
                                    errors += 1
                                    print(f"{family}/{variant}/{case}/{level}/{episode}/{policy}: {row['error']}",
                                          flush=True)
    return int(errors > 0)


if __name__ == "__main__":
    raise SystemExit(main())
