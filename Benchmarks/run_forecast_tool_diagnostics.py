"""Record causal tool windows and physical rollouts; no LLM API is required."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from algorithms.forecast_tools import ForecastToolSession
from algorithms.llm_agents.base import LLMAgent
from algorithms.random_agents.base import RandomAgent
from environments.forecast_tools import ForecastService
from environments.gymnasium_api import FAMILIES, make_gymnasium_env


def run_family(family: str, *, difficulty: str, seed: int, model: str) -> dict:
    service = ForecastService()
    env = make_gymnasium_env(
        family, difficulty=difficulty, seed=seed,
        forecast_tool=model, forecast_service=service,
    )
    try:
        observation, _ = env.reset(seed=seed)
        random = RandomAgent(env.action_space, seed=seed)
        frames = []
        done = False
        while not done:
            request = env.forecast_request()
            target_action = random.act(observation)
            tool_results = []

            def backend(prompt):
                if not tool_results:
                    # This scripted backend only verifies the tool protocol; it
                    # is NOT an LLM policy or a performance benchmark.
                    tool_results.append(None)
                    return {"forecast_calls": [
                        {"model": "gaussian"}, {"model": "persistence"},
                    ]}
                payload = prompt.split("and metadata):\n", 1)[1].split("\nReturn", 1)[0]
                tool_results[:] = json.loads(payload)["forecast_results"]
                return {"action": target_action.tolist()}

            agent = LLMAgent(
                env.action_space, backend,
                forecast_tools=ForecastToolSession(service, env.forecast_request),
                max_tool_rounds=1, tool_budget=2,
            )
            action = agent.act(observation)
            next_observation, reward, terminated, truncated, info = env.step(action)
            frames.append({
                "issue_time": request.issue_time,
                "channel_names": list(request.channel_names),
                "observed_history": request.history.tolist(),
                "observation": observation.tolist(),
                "tool_results": tool_results,
                "action": action.tolist(),
                "reward": reward,
                "cost": info["cost"],
                "next_observation": next_observation.tolist(),
                "terminated": terminated, "truncated": truncated,
            })
            observation = next_observation
            done = terminated or truncated
        return {
            "family": family, "difficulty": difficulty, "seed": seed,
            "fixed_model": model, "backend": "scripted_tool_protocol_check",
            "cumulative_reward": sum(frame["reward"] for frame in frames),
            "cumulative_cost": sum(frame["cost"] for frame in frames),
            "final_observation": observation.tolist(), "frames": frames,
        }
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("all", *FAMILIES), default="all")
    parser.add_argument("--difficulty", default="s")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--model", default="gaussian")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--test-dependency-stubs", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; choose a new path to preserve older results")
    if args.test_dependency_stubs:
        from diagnostic_scenarios import _activate_test_dependency_stubs
        _activate_test_dependency_stubs()
    families = tuple(FAMILIES) if args.family == "all" else (args.family,)
    results = [run_family(family, difficulty=args.difficulty, seed=args.seed, model=args.model)
               for family in families]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump({"schema_version": 1, "results": results}, stream, indent=2, allow_nan=False)
    print(f"Recorded {len(results)} environment rollouts in {args.output}")


if __name__ == "__main__":
    main()
