"""Sweep CPU/CUDA batch throughput and capture separate GPU timelines."""

import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from Benchmarks.benchmark_batched_cuda import (
    _broadcast, _check_replay_parity, _runtime, _summary, _time_batched,
    _time_cuda_actions,
)
from Benchmarks.batched_native_diagnostics import (
    DEFAULT_REFERENCE, RecordedForecastService, _native, _reference_trace,
)
from Benchmarks.overestimate_diagnostics import ConstantDemandOverestimator
from environments.batched_native import make_batched_from_native
from environments.gymnasium_api import make_gymnasium_env


FAMILIES = ("asu", "rtn", "unit_commitment")


def generated_reference(family, difficulty):
    service = ConstantDemandOverestimator(family, demand_bias=0)
    env = make_gymnasium_env(family, difficulty=difficulty, seed=7,
                             forecast_tool="overestimate", forecast_service=service)
    try:
        config = json.loads(Path(env.legacy_env.config_file).read_text(encoding="utf-8"))
        observation, _ = env.reset(seed=7)
        space = env.action_space
        rng = np.random.default_rng(7)
        frames = []
        horizon = int(env.legacy_env.T)
        for t in range(horizon):
            request = env.forecast_request()
            public = service.forecast("overestimate", request)
            action = rng.uniform(space.low, space.high).astype(space.dtype)
            next_obs, reward, term, trunc, info = env.step(action)
            frames.append({
                "t": t, "observation": observation.tolist(), "action": action.tolist(),
                "forecast": [public.to_dict()], "native_forecasts": [],
                "reward": float(reward), "cost": float(info["cost"]),
                "next_observation": next_obs.tolist(),
            })
            observation = next_obs
            if term or trunc:
                break
        # Reset and terminal view may issue forecasts outside the timed frames.
        frames[0]["native_forecasts"] = [result.to_dict() for _, result in service.issued]
        return {"family": family, "config": config, "frames": frames,
                "horizon": horizon, "forecast_horizon": request.horizon}
    finally:
        env.close()


def profile_rollout(env, actions, output, steps):
    env.reset()
    torch.cuda.synchronize(env.device)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
    ) as profiler:
        for action in actions[:steps]:
            with torch.profiler.record_function("safeor_env_step"):
                env.step(action)
        torch.cuda.synchronize(env.device)
    profiler.export_chrome_trace(str(output.with_suffix(".trace.json")))
    output.with_suffix(".profile.txt").write_text(
        profiler.key_averages().table(sort_by="self_cuda_time_total", row_limit=30),
        encoding="utf-8",
    )


def measure(reference, count, args, profile_path):
    family = reference["family"]
    native_actions = [np.asarray(row["action"], dtype=np.float32) for row in reference["frames"]]
    with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
        config = Path(tmp) / "config.json"
        config.write_text(json.dumps(reference["config"]), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            native, wrapper, _ = world = _native(family, config, 7, RecordedForecastService(reference))
        stack.callback(wrapper.close)
        trace = _reference_trace(reference)
        devices = ["cpu"] if args.cpu_only else ["cpu", "cuda"]
        envs = {}
        for device in devices:
            env = make_batched_from_native(native, family=family, num_envs=count,
                                           device=device, forecast_trace=trace)
            stack.callback(env.close)
            envs[device] = env
        actions = [_broadcast(a, count).copy() for a in native_actions]
        cpu_actions = [torch.from_numpy(a) for a in actions]
        by_device = {"cpu": cpu_actions}
        parity = {
            device: _check_replay_parity(reference, world, env, native_actions,
                                         count=count, label=device, atol=args.atol)
            for device, env in envs.items()
        }
        samples = {device: [] for device in devices}
        transfers = []
        for repeat in range(args.repeats + 1):
            order = devices if repeat % 2 == 0 else list(reversed(devices))
            for device in order:
                envs[device].reset()
                if device == "cuda":
                    by_device[device], transfer = _time_cuda_actions(actions, device)
                    if repeat:
                        transfers.append(transfer)
                elapsed = _time_batched(envs[device], by_device[device], device)
                if repeat:
                    samples[device].append(elapsed)
        transitions = count * len(actions)
        timing = {device: _summary(values, transitions) for device, values in samples.items()}
        row = {"parity": parity, "timing": timing, "steps": len(actions),
               "observation_shape": list(wrapper.observation_space.shape),
               "action_shape": list(wrapper.action_space.shape)}
        if "cuda" in envs:
            timing["cuda_with_action_transfer"] = _summary(
                [a + b for a, b in zip(samples["cuda"], transfers)], transitions)
            row["speedup"] = {
                device: timing["cpu"]["median_seconds"] / timing[device]["median_seconds"]
                for device in ("cuda", "cuda_with_action_transfer")
            }
            if count in args.profile_sizes:
                try:
                    profile_rollout(envs["cuda"], by_device["cuda"], profile_path, args.profile_steps)
                    row["profile_status"] = "passed"
                except Exception as error:
                    row["profile_status"] = "failed"
                    row["profile_error"] = str(error)
        return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--instance", choices=("recorded", "m", "l", "xl", "xxl"), required=True)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE,
                        help="saved rollout report for --instance recorded")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[512, 1024, 2048])
    parser.add_argument("--profile-sizes", type=int, nargs="+", default=[512, 2048])
    parser.add_argument("--profile-steps", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--test-dependency-stubs", action="store_true")
    args = parser.parse_args()
    if min(*args.batch_sizes, args.repeats, args.profile_steps) < 1 or len(set(args.batch_sizes)) != len(args.batch_sizes):
        parser.error("batch sizes must be unique and all counts must be positive")
    if not args.cpu_only and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if args.test_dependency_stubs:
        from diagnostic_scenarios import _activate_test_dependency_stubs
        _activate_test_dependency_stubs()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.instance == "recorded":
        reference = next(row for row in json.loads(args.reference.read_text(encoding="utf-8"))["reports"]
                         if row["family"] == args.family)
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            reference = generated_reference(args.family, args.instance)
    with (args.output / "reference.json").open("x", encoding="utf-8") as file:
        json.dump(reference, file, allow_nan=False)
    summary = {"family": args.family, "instance": args.instance, "runtime": _runtime(None if args.cpu_only else "cuda"),
               "repeats": args.repeats, "parity_atol": args.atol, "profile_steps": args.profile_steps,
               "timing_scope": "Synchronized batched simulator stepping, with setup, reset and profiling excluded.",
               "batches": []}
    failed = False
    for count in args.batch_sizes:
        try:
            row = measure(reference, count, args, args.output / f"batch-{count}")
            row["status"] = "passed"
        except Exception as error:
            row = {"status": "failed", "error": f"{type(error).__name__}: {error}"}
        row["batch_size"] = count
        summary["batches"].append(row)
        failed |= row["status"] == "failed" or row.get("profile_status") == "failed"
        print(f"{args.family} {args.instance} batch={count}: {row['status']} {row.get('speedup', row.get('error', ''))}",
              flush=True)
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
