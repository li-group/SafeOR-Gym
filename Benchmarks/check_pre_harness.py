"""Run pre-harness checks separately or as a suite and save their evidence."""

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
CHECKS = ("rl", "generalization", "llm", "cuda", "grid", "uc")


def qwen_episode(args, output):
    from algorithms.llm_agents.base import LLMAgent
    from Benchmarks.run_multiseed_evaluation import evaluate_episode
    from environments.seeding import SeedPlan
    from environments.seeded_env import make_seeded_gymnasium_env

    llm_plan = SeedPlan.from_files(family="rtn", agent="llm")
    plan = llm_plan
    difficulty = "xxs"
    schedule = [(trial, 0) for trial in range(args.trials)]
    debug_episode = getattr(args, "debug_episode", None)
    if args.ppo_panel or debug_episode is not None:
        config_path = os.environ.get("SAFEOR_PPO_CONFIG")
        if not config_path:
            raise ValueError("Set SAFEOR_PPO_CONFIG to the saved OmniSafe config.json for PPO-panel replay")
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        env_config = config["env_cfgs"]["env_init_cfgs"]
        plan = SeedPlan.from_state_dict(env_config["seed_config"]["plan_state"])
        difficulty = env_config["difficulty"]
        if plan.family != "rtn" or difficulty != "m":
            raise ValueError("Expected the saved medium RTN PPO run")
        schedule = [(0, episode) for episode in range(30)] if debug_episode is None else [(0, debug_episode)]
    results = []
    for trial, episode in schedule:
        manifest = {}
        decisions = []

        def make_env(family, **kwargs):
            return make_seeded_gymnasium_env(
                family, difficulty=difficulty, split="test", seed_plan=plan, trial_index=trial,
            )

        def make_policy(*, env, run_seed):
            manifest.update(env.seed_manifest)
            seed = llm_plan.resolve(split="test", episode_index=episode,
                                    trial_index=trial)["execution"]["llm_decoding"]
            manifest["llm_decoding_seed"] = seed

            def backend(prompt):
                if args.llm_backend == "vllm":
                    url = "http://127.0.0.1:8000/v1/chat/completions"
                    body = {
                        "model": args.model, "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.2, "seed": seed, "max_tokens": 512,
                        "chat_template_kwargs": {"enable_thinking": False},
                        "response_format": {"type": "json_object"},
                    }
                else:
                    url = "http://127.0.0.1:11434/api/generate"
                    body = {
                        "model": args.model, "prompt": prompt, "stream": False,
                        "format": "json", "think": False,
                        "options": {"seed": seed, "temperature": 0.2},
                    }
                request = Request(
                    url,
                    data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urlopen(request, timeout=120) as response:
                    payload = json.load(response)
                if args.llm_backend == "vllm":
                    answer = payload["choices"][0]["message"]["content"]
                else:
                    answer = payload["response"]
                if debug_episode is not None:
                    decisions[-1].update(prompt=prompt, model_response=answer)
                return answer

            agent = LLMAgent(env.action_space, backend)
            if debug_episode is not None:
                native = env._runtime.current.native
                step = env.step

                def traced_step(action):
                    decision = decisions[-1]
                    decision["action_sent_to_env"] = action.tolist()
                    native._decision_trace = decision
                    try:
                        transition = step(action)
                    finally:
                        del native._decision_trace
                    decision.update(reward=transition[1], safety_cost=transition[4]["cost"])
                    return transition

                def traced_act(observation):
                    decisions.append({"step": len(decisions), "observation": observation.tolist()})
                    return agent.act(observation)

                from types import SimpleNamespace
                env.step = traced_step
                return SimpleNamespace(act=traced_act)
            return agent

        result = evaluate_episode(
            "rtn", trial, episode, difficulty=difficulty, policy="custom",
            env_factory=make_env, policy_factory=make_policy,
        )
        results.append({"trial": trial, "episode": episode, "seed_manifest": manifest, "result": result})
        if debug_episode is not None:
            results[-1]["decision_trace"] = decisions
        print(f"Completed RTN episode {episode}, trial {trial}", flush=True)
    metrics = {}
    for name in ("raw_return", "raw_cost", "violation_rate", "feasible_episode"):
        values = [row["result"]["metrics"][name] for row in results]
        metrics[name] = {"mean": statistics.mean(values),
                         "sd": statistics.stdev(values) if len(values) > 1 else None}
    write_json(output, {"model": args.model, "backend": args.llm_backend, "temperature": 0.2,
                        "split": "test", "difficulty": difficulty, "ppo_panel": args.ppo_panel,
                        "seed_plan": plan.to_dict(), "metrics": metrics, "episodes": results})


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def run_command(command, directory, name, *, pytest=False):
    xml = directory / f"{name}.xml"
    if pytest:
        command += ["-q", f"--junitxml={xml}"]
    with (directory / f"{name}.log").open("x", encoding="utf-8") as log:
        result = subprocess.run([sys.executable, *command], cwd=ROOT,
                                stdout=log, stderr=subprocess.STDOUT, check=False)
    data = {"status": "passed" if result.returncode == 0 else "failed",
            "exit_code": result.returncode, "log": f"{name}.log"}
    if xml.exists():
        cases = list(ET.parse(xml).iter("testcase"))
        data.update(tests=len(cases), skipped=sum(c.find("skipped") is not None for c in cases))
        if result.returncode == 0 and (not cases or data["skipped"] == len(cases)):
            data["status"] = "blocked"
    return data


def run_check(name, args, directory):
    if name == "rl":
        expected_steps = 12000
        command = ["-m", "Benchmarks.train_seeded_rl", "--family", "rtn",
                   "--difficulty", "m", "--total-steps", str(expected_steps),
                   "--steps-per-epoch", "120"]
        if args.train:
            command += ["--train", "--log-dir", str(directory / "omnisafe")]
        result = run_command(command, directory, name)
        result["coverage"] = "training only" if args.train else "configuration only"
        if args.train:
            progress = list((directory / "omnisafe").rglob("progress.csv"))
            if len(progress) == 1:
                report = run_command([
                    "-m", "Benchmarks.report_omnisafe", str(progress[0]),
                    "--expected-steps", str(expected_steps),
                    "--no-plot",
                    "--output", str(directory / "training_report"),
                ], directory, "report")
                result["training_report"] = report
                if report["status"] == "failed":
                    result["status"] = "failed"
            else:
                result.update(status="failed", report_error=f"Expected one progress CSV, found {len(progress)}")
        if result["status"] == "passed":
            result["status"] = "partial"
            result["remaining"] = "Checkpoint selection and trained-policy evaluation."
        return result
    if name == "generalization":
        results = {}
        for split in ("validation", "test"):
            results[split] = run_command([
                "-m", "Benchmarks.run_seed_plan_evaluation", "--family", "rtn",
                "--difficulty", "m", "--split", split, "--test-dependency-stubs",
                "--output", str(directory / f"{split}.json"),
            ], directory, split)
        return {"status": "partial" if all(r["status"] == "passed" for r in results.values())
                else "failed", "scenario_smoke": results,
                "remaining": "Frozen learned policy, temporal continuation and configuration transfer."}
    if name == "llm" and args.local_llm:
        command = ["-m", "Benchmarks.check_pre_harness", "_qwen",
                            "--output", str(directory / "qwen.json"),
                            "--model", args.model, "--trials", str(args.trials),
                            "--llm-backend", args.llm_backend]
        if args.ppo_panel:
            command.append("--ppo-panel")
        if args.debug_episode is not None:
            command.extend(["--debug-episode", str(args.debug_episode)])
        return run_command(command, directory, name)

    selectors = {
        "llm": ["tests/agents/test_forecasting_tool_agents.py"],
        "cuda": ["tests/tensor_backend", "-k", "cuda"],
        "grid": ["tests/dynamics/test_grid_bounds.py",
                 "tests/tensor_backend/test_batched_energy.py::test_grid_storage_batched_matches_scalar_traces"],
        "uc": ["tests/dynamics/test_uc_binary_commitment.py",
               "tests/tensor_backend/test_batched_energy.py::test_unit_commitment_zero_min_times_native_cpu_empty_history_raises_index_error",
               "-k", "not gurobi"],
    }
    result = run_command(["-m", "pytest", *selectors[name]], directory, name, pytest=True)
    remaining = {
        "llm": "Live provider rollout. Use --local-llm for the action-policy smoke test.",
        "grid": "Parity check can reproduce the documented incorrect native flow ratio.",
        "uc": "The native zero-duration check expects the documented IndexError.",
    }
    if name in remaining and result["status"] == "passed":
        result.update(status="partial", remaining=remaining[name])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=(*CHECKS, "all", "_qwen"))
    parser.add_argument("--output", type=Path, required=True, help="fresh output directory")
    parser.add_argument("--train", action="store_true", help="run real OmniSafe training")
    parser.add_argument("--local-llm", action="store_true", help="run local model episodes")
    parser.add_argument("--llm-backend", choices=("ollama", "vllm"), default="ollama")
    parser.add_argument("--model")
    parser.add_argument("--trials", type=int, default=2)
    panel = parser.add_mutually_exclusive_group()
    panel.add_argument("--ppo-panel", action="store_true", help="evaluate Qwen on the 30 medium RTN PPO test episodes")
    panel.add_argument("--debug-episode", type=int, choices=range(30), metavar="INDEX",
                       help="trace one medium RTN test episode from the PPO panel")
    args = parser.parse_args()
    if (args.ppo_panel or args.debug_episode is not None) and not (
        args.check == "_qwen" or args.check == "llm" and args.local_llm
    ):
        parser.error("panel and debug options require the live LLM check")
    if args.model is None:
        args.model = "Qwen/Qwen3.5-9B" if args.llm_backend == "vllm" else "qwen3:4b"
    if args.trials < 1:
        parser.error("--trials must be positive")
    output = args.output.resolve()
    if args.check == "_qwen":
        qwen_episode(args, output)
        return 0
    output.mkdir(parents=True, exist_ok=False)
    results = {}
    for name in CHECKS if args.check == "all" else (args.check,):
        print(f"Running {name}", flush=True)
        results[name] = run_check(name, args, output)
        print(f"{name}: {results[name]['status']}", flush=True)
    write_json(output / "summary.json", results)
    if any(r["status"] == "failed" for r in results.values()):
        return 1
    return 2 if any(r["status"] != "passed" for r in results.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
