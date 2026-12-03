"""Evaluate matched medium seeded worlds under a selected forecast variant."""

import argparse
import contextlib
from functools import lru_cache
import hashlib
import io
import json
import os
from pathlib import Path
from statistics import mean, stdev
import subprocess
from time import perf_counter
from types import SimpleNamespace
from urllib.request import Request, urlopen


def qwen_backend(model, seed, action_size):
    port = int(os.environ.get("SAFEOR_QWEN_PORT", "8000"))
    schema = {
        "type": "object",
        "properties": {"action": {
            "type": "array", "items": {"type": "number"},
            "minItems": action_size, "maxItems": action_size,
        }},
        "required": ["action"],
        "additionalProperties": False,
    }
    def call(prompt):
        body = {
            "model": model, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2, "seed": seed, "max_tokens": max(768, 24 * action_size),
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "physical_action", "strict": True, "schema": schema,
            }},
        }
        call.last_call = {"prompt": prompt, "decoding_seed": seed}
        request = Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                          data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=120) as response:
            choice = json.load(response)["choices"][0]
            answer = choice["message"]["content"]
        call.last_call["response"] = answer
        call.last_call["finish_reason"] = choice.get("finish_reason")
        if choice.get("finish_reason") == "length":
            raise ValueError("Qwen response exhausted its output token budget")
        return answer
    call.last_call = None
    return call


def make_qwen_policy(family, env, model, seed, *, operating_charge=None):
    from algorithms.llm_agents.physical_unit import PhysicalUnitLLMPolicyAdapter

    from math import prod

    backend = qwen_backend(model, seed, prod(env.action_space.shape))
    return PhysicalUnitLLMPolicyAdapter(
        getattr(env, "_safe_env", env), backend, family=family, report_rtn_feasibility=True,
        ordered_response=True, operating_charge=operating_charge, include_operating_rules=True,
    )


def _validate_checkpoint_variant(evidence, path, forecast_variant):
    trained_variant = evidence.get("forecast_variant")
    if trained_variant is None:
        raise ValueError(
            f"Checkpoint evidence at {path} has no forecast_variant. It is legacy "
            "evidence from an unmatched forecast run and cannot be used for this "
            f"{forecast_variant!r} comparison. Retrain with --forecast-variant "
            f"{forecast_variant}."
        )
    if trained_variant != forecast_variant:
        raise ValueError(
            f"Checkpoint evidence at {path} was trained with forecast_variant "
            f"{trained_variant!r}, but this comparison requests "
            f"{forecast_variant!r}."
        )


@lru_cache(maxsize=3)
def _trained_policy(family, algorithm, root, forecast_variant):
    from Benchmarks.RL.omnisafe_support import make_policy_factory, read_checkpoint_manifest

    path = root / family / algorithm / "run-000" / "evidence.json"
    evidence = read_checkpoint_manifest(path)
    _validate_checkpoint_variant(evidence, path, forecast_variant)
    if not evidence["checkpoint_path"] or evidence.get("checkpoint_status") != "verified":
        raise RuntimeError(f"No selected checkpoint in {path}: {evidence.get('error')}")
    if (evidence["family"], evidence["algorithm"], evidence["difficulty"]) != (family, algorithm, "m"):
        raise ValueError(f"Checkpoint manifest does not match the comparison cell: {path}")
    checkpoint = Path(evidence["checkpoint_path"])
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != evidence["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint has changed since training: {checkpoint}")
    return make_policy_factory(algorithm, path, device="cpu"), {
        "manifest": str(path), "sha256": evidence["checkpoint_sha256"],
    }


def make_rl_policy(family, algorithm, env, root, forecast_variant):
    factory, checkpoint = _trained_policy(
        family, algorithm, root.resolve(), forecast_variant
    )
    policy = factory(env=env, run_seed=0)
    return SimpleNamespace(act=policy.act, checkpoint=checkpoint)


def make_periodic_network_policy(family, env):
    """Run the fixed medium schedule used as a time-only reference."""
    native = env.legacy_env
    first = native.task_names.index("task_1")
    second = native.task_names.index("task_2")
    if family == "stn":
        n_equipment = len(native.equipments)
        first = first * n_equipment + native.equipments.index("equipment_1")
        second = second * n_equipment + native.equipments.index("equipment_2")

    def act(observation):
        action = env.action_space.low.copy()
        action[first] = env.action_space.high[first]
        if native.t % 2 == 0:
            action[second] = env.action_space.high[second]
        return action

    return SimpleNamespace(act=act)


class RollingPolicy:
    """Use the solver's first action or a logged no-order Supply Chain fallback."""

    def __init__(self, family, env, solver, agent):
        self.family, self.env, self.solver, self.agent = family, env, solver, agent
        self.fallback_reason = None

    def act(self, observation):
        from algorithms.milp_agents.base import MILPOracleError

        self.fallback_reason = None
        self.solver.last_solve = None
        try:
            return self.agent.act(observation)
        except MILPOracleError as error:
            reason = str(error)
            if self.family != "supply_chain" or not any(
                marker in reason for marker in (
                    "already exceeds an inventory capacity",
                    "below its zero-safety lower bound",
                    "termination=infeasible",
                )
            ):
                raise
            self.fallback_reason = reason
            return self.env.action_space.low.copy()


def summarize(records):
    groups = {}
    for row in records:
        groups.setdefault((row["family"], row["policy"]), []).append(row)
    summary = {}
    for (family, policy), rows in groups.items():
        valid = [row for row in rows if row["status"] == "passed"]
        data = {"complete": len(valid), "attempted": len(rows), "metrics": {},
                "fallback_steps": sum(bool(decision.get("fallback_reason"))
                                      for row in rows for decision in row["decisions"]),
                "outside_action_box_steps": sum(bool(decision.get("outside_action_box"))
                                               for row in rows for decision in row["decisions"])}
        for key in ("raw_return", "raw_cost", "violation_rate", "decision_seconds",
                    "step_seconds", "unmet_demand_penalty"):
            values = [row["metrics"][key] for row in valid if key in row["metrics"]]
            if values:
                data["metrics"][key] = {"mean": mean(values),
                                        "sd": stdev(values) if len(values) > 1 else None}
        summary.setdefault(family, {})[policy] = data
    return summary


def paired_differences(records):
    """Compare completed episodes that share a saved configuration fingerprint."""
    by_policy = {}
    for row in records:
        if row["status"] == "passed":
            by_policy.setdefault((row["family"], row["policy"]), {})[row["episode"]] = row
    pairs = {}
    for (family, policy), rows in by_policy.items():
        reference = by_policy.get((family, "rolling"), {})
        if policy == "rolling":
            continue
        matched = [(row, reference[episode]) for episode, row in rows.items()
                   if episode in reference
                   and row["seed_manifest"]["config_sha256"] == reference[episode]["seed_manifest"]["config_sha256"]]
        if matched:
            pairs.setdefault(family, {})[policy] = {
                "paired_episodes": len(matched),
                **{key: mean(a["metrics"][key] - b["metrics"][key] for a, b in matched)
                   for key in ("raw_return", "raw_cost", "decision_seconds")},
            }
    return pairs


def evaluate(
    family, name, episode, plan, expected_hash, policy_factory,
    forecast_variant,
):
    from Benchmarks.run_multiseed_evaluation import evaluate_episode
    from environments.forecasting import FORECAST_VARIANT_MODES
    from environments.seeded_env import make_seeded_gymnasium_env

    forecast_mode = FORECAST_VARIANT_MODES[forecast_variant]
    record = {
        "family": family,
        "policy": name,
        "episode": episode,
        "forecast_variant": forecast_variant,
        "forecast_mode": forecast_mode,
        "decisions": [],
    }
    decisions = record["decisions"]

    def make_env(family, **_):
        return make_seeded_gymnasium_env(
            family,
            difficulty="m",
            split="test",
            seed_plan=plan,
            forecast_mode=forecast_mode,
        )

    def make_policy(*, env, run_seed):
        manifest = env.seed_manifest
        record["seed_manifest"] = manifest
        if expected_hash is not None and manifest["config_sha256"] != expected_hash:
            raise ValueError("Scenario fingerprint differs between policies")
        agent = policy_factory(env)
        if hasattr(agent, "checkpoint"):
            record["checkpoint"] = agent.checkpoint
        step = env.step
        network_log = env.legacy_env.env_spec_log if family in {"rtn", "stn"} else None

        def act(observation):
            row = {"step": len(decisions), "observation": observation.tolist()}
            decisions.append(row)
            start = perf_counter()
            try:
                action = agent.act(observation)
                row["action"] = action.tolist()
                row["outside_action_box"] = bool(
                    ((action < env.action_space.low - 1e-6) | (action > env.action_space.high + 1e-6)).any()
                )
                return action
            finally:
                row["decision_seconds"] = perf_counter() - start
                solver = getattr(agent, "solver", None)
                if solver is not None:
                    row["solver"] = solver.last_solve
                    row["fallback_reason"] = (
                        getattr(agent, "fallback_reason", None)
                        or (solver.last_solve or {}).get("repair_fallback")
                    )
                backend = getattr(agent, "backend", None)
                if backend is not None and hasattr(backend, "last_call"):
                    row["model_call"] = backend.last_call
                    row["physical_action"] = agent.last_physical_action
                    row["feasibility_diagnostic"] = agent.last_feasibility_report

        def timed_step(action):
            unmet_before = network_log["Rewards/unmet_penalty"] if network_log is not None else None
            start = perf_counter()
            next_obs, reward, terminated, truncated, info = transition = step(action)
            decisions[-1].update(
                step_seconds=perf_counter() - start, reward=float(reward),
                cost=float(info["cost"]), next_observation=next_obs.tolist(),
            )
            if unmet_before is not None:
                decisions[-1]["unmet_demand_penalty"] = float(
                    network_log["Rewards/unmet_penalty"] - unmet_before
                )
            return transition

        env.step = timed_step
        return SimpleNamespace(act=act)

    try:
        with contextlib.redirect_stdout(io.StringIO()):
            result = evaluate_episode(family, 0, episode, difficulty="m", policy="custom",
                                      env_factory=make_env, policy_factory=make_policy)
        record.update(status="passed", **result)
        for key in ("decision_seconds", "step_seconds"):
            record["metrics"][key] = mean(row[key] for row in decisions)
        if family in {"rtn", "stn"}:
            record["metrics"]["unmet_demand_penalty"] = sum(
                row["unmet_demand_penalty"] for row in decisions
            )
    except Exception as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
    return record


def run(args):
    from algorithms.random_agents.base import RandomAgent
    from Benchmarks.overestimate_diagnostics import _make_agent
    from Benchmarks.stage2_solver import Stage2Solver, asu_lp_action, resource_network_lp_action
    from environments.gymnasium_api import FAMILIES
    from environments.seeding import SeedPlan
    from environments.forecasting import FORECAST_VARIANT_MODES

    forecast_mode = FORECAST_VARIANT_MODES[args.forecast_variant]
    families = tuple(FAMILIES) if args.family == "all" else (args.family,)
    if any(family not in FAMILIES for family in families):
        raise ValueError(f"Unknown family: {args.family}")
    if set(args.policies) & {"ppo", "ppolag", "sac"} and args.rl_root is None:
        raise ValueError("--rl-root is required to evaluate trained policies")
    if len(set(args.policies)) != len(args.policies):
        raise ValueError("Policies must be distinct")
    if "periodic" in args.policies and not set(families) <= {"rtn", "stn"}:
        raise ValueError("The periodic reference is defined for RTN and STN only")
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    with (args.output / "episodes.jsonl").open("x", encoding="utf-8") as stream:
        for family in families:
            plan = SeedPlan.from_files(family=family, agent="rl")
            llm_plan = SeedPlan.from_files(family=family, agent="llm")
            for episode in range(args.episodes):
                expected_hash = None
                for name in args.policies:
                    def build(env):
                        if name == "random":
                            return RandomAgent(env.action_space, seed=plan.resolve(
                                split="test", episode_index=episode)["execution"]["action_sampling"])
                        if name == "periodic":
                            return make_periodic_network_policy(family, env)
                        if name in {"rolling", "lp"}:
                            solver = Stage2Solver(args.solver, lp=name == "lp", seconds=args.solve_seconds)
                            if family == "asu" and name == "lp":
                                return SimpleNamespace(
                                    act=lambda obs: asu_lp_action(env._safe_env, obs, solver),
                                    solver=solver,
                                )
                            if family in {"rtn", "stn"} and name == "lp":
                                return SimpleNamespace(
                                    act=lambda obs: resource_network_lp_action(
                                        family, env._safe_env, obs, solver
                                    ),
                                    solver=solver,
                                )
                            agent = _make_agent(family, env._safe_env, solver)
                            return RollingPolicy(family, env, solver, agent)
                        if name == "qwen":
                            return make_qwen_policy(family, env, args.model, llm_plan.resolve(
                                split="test", episode_index=episode)["execution"]["llm_decoding"])
                        return make_rl_policy(
                            family, name, env, args.rl_root, args.forecast_variant
                        )

                    row = evaluate(
                        family,
                        name,
                        episode,
                        plan,
                        expected_hash,
                        build,
                        args.forecast_variant,
                    )
                    if expected_hash is None and "seed_manifest" in row:
                        expected_hash = row["seed_manifest"]["config_sha256"]
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    stream.flush()
                    records.append(row)
                    print(f"{family} episode={episode} {name}: {row['status']}", flush=True)
    with (args.output / "summary.json").open("x", encoding="utf-8") as stream:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], text=True,
                                  capture_output=True, check=False).stdout.strip()
        json.dump({"revision": revision, "difficulty": "m", "split": "test",
                   "forecast_variant": args.forecast_variant,
                   "forecast_mode": forecast_mode,
                   "scenarios_per_family": args.episodes,
                   "model": args.model, "solver": args.solver, "solve_seconds": args.solve_seconds,
                   "lp": "integer relaxation; quadratic terms replaced by an affine approximation; "
                         "RTN/STN first-action feasibility repair",
                   "solver_fallback": "Supply Chain can use zero orders for infeasible states; "
                                      "RTN/STN LP can use checked idle if a projected action is unsafe. "
                                      "Fallbacks are counted and logged.",
                   "runtime": "mean per-step wall-clock policy decision and environment step, measured separately",
                   "families": summarize(records), "paired_minus_rolling": paired_differences(records)},
                  stream, indent=2, allow_nan=False)
    return int(any(record["status"] != "passed" for record in records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    from environments.forecasting import FORECAST_VARIANT_MODES

    parser.add_argument("--family", default="all")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--solver", default="gurobi_direct")
    parser.add_argument("--solve-seconds", type=float, default=10)
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B")
    parser.add_argument(
        "--forecast-variant",
        choices=tuple(FORECAST_VARIANT_MODES),
        default="deterministic",
        help="scenario forecast information pattern (default: deterministic)",
    )
    parser.add_argument("--rl-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    policies = ("rolling", "lp", "ppo", "ppolag", "sac", "qwen")
    parser.add_argument("--policies", nargs="+", choices=(*policies, "random", "periodic"),
                        default=policies)
    parser.add_argument("--test-dependency-stubs", action="store_true")
    args = parser.parse_args()
    if args.episodes < 1 or not 0 < args.solve_seconds < float("inf"):
        parser.error("episodes and solve-seconds must be positive")
    if args.test_dependency_stubs:
        from diagnostic_scenarios import _activate_test_dependency_stubs
        _activate_test_dependency_stubs()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
