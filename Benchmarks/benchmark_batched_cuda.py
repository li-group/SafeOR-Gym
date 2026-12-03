"""Compare scalar CPU and batched CPU/CUDA replay throughput.

The runner replays identical saved scenarios, forecasts, and optimizer actions.
Environment construction, reset, output parity checks, and action host-to-device
copies are kept outside synchronized environment-step timings and reported
separately. It reuses the reference and parity helpers from
``Benchmarks.batched_native_diagnostics``.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import platform
from pathlib import Path
import statistics
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch

from environments.batched_native import make_batched_from_native
from environments.gymnasium_api import FAMILIES
from Benchmarks.batched_native_diagnostics import (
    DEFAULT_REFERENCE,
    RecordedForecastService,
    _native,
    _reference_trace,
    _synchronize,
    assert_equivalent,
    run_parity,
)


DEFAULT_BATCH_SIZES = (1, 16, 64, 256, 512)


def _digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _host(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    if isinstance(value, dict):
        return {key: _host(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_host(item) for item in value)
    return value


def _broadcast(value: Any, count: int) -> np.ndarray:
    array = np.asarray(value)
    return np.broadcast_to(array, (count, *array.shape))


def _reset_worlds(worlds, *, seed: int = 7) -> float:
    start = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        for _, wrapper, _ in worlds:
            wrapper.reset(seed=seed)
    return time.perf_counter() - start


def _reset_episode(worlds, batched_cpu, batched_cuda, *, cuda_device: str, seed: int = 7) -> float:
    start = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        for _, wrapper, _ in worlds:
            wrapper.reset(seed=seed)
        batched_cpu.reset()
        if batched_cuda is not None:
            batched_cuda.reset()
    if batched_cuda is not None:
        _synchronize(cuda_device)
    return time.perf_counter() - start


def _check_replay_parity(reference, world, batched, actions, *, count: int, label: str, atol: float) -> dict[str, Any]:
    """Check every lane's public replay outputs with one host export per tensor."""
    _, wrapper, _ = world
    family = reference["family"]
    with contextlib.redirect_stdout(io.StringIO()):
        observation, _ = wrapper.reset(seed=7)
        batch_observation, _ = batched.reset()
        for saved, action in zip(reference["frames"], actions):
            t = saved["t"]
            assert_equivalent(observation, saved["observation"], path=f"{family}.{label}.native_observation[{t}]", atol=atol)
            batch_observation_host = _host(batch_observation)
            assert_equivalent(
                batch_observation_host,
                _broadcast(observation, count),
                path=f"{family}.{label}.observation[{t}]",
                atol=atol,
            )

            native_action = np.asarray(action, dtype=np.float32)
            next_observation, reward, terminated, truncated, info = wrapper.step(native_action)
            batch_actions = torch.as_tensor(_broadcast(native_action, count).copy(), device=batched.device)
            batch_next, batch_reward, batch_term, batch_trunc, batch_info = batched.step(batch_actions)
            _synchronize(batched.device)

            assert_equivalent(reward, saved["reward"], path=f"{family}.{label}.saved_reward[{t}]", atol=atol)
            assert_equivalent(info["cost"], saved["cost"], path=f"{family}.{label}.saved_cost[{t}]", atol=atol)
            assert_equivalent(next_observation, saved["next_observation"], path=f"{family}.{label}.saved_next_observation[{t}]", atol=atol)
            assert_equivalent(_host(batch_next), _broadcast(next_observation, count), path=f"{family}.{label}.next_observation[{t}]", atol=atol)
            assert_equivalent(_host(batch_reward), np.full(count, reward), path=f"{family}.{label}.reward[{t}]", atol=atol)
            assert_equivalent(_host(batch_info["cost"]), np.full(count, info["cost"]), path=f"{family}.{label}.cost[{t}]", atol=atol)
            assert_equivalent(_host(batch_term), np.full(count, terminated), path=f"{family}.{label}.terminated[{t}]", atol=atol)
            assert_equivalent(_host(batch_trunc), np.full(count, truncated), path=f"{family}.{label}.truncated[{t}]", atol=atol)
            observation, batch_observation = next_observation, batch_next

    return {
        "status": "passed",
        "batch_size": count,
        "frames_checked": len(reference["frames"]),
        "checks": ["saved observations/actions", "next observations", "reward", "cost", "terminated", "truncated"],
        "tolerance": {"absolute": atol, "relative": 1e-6},
    }


def _run_native(worlds, actions, count: int) -> None:
    for action in actions:
        for _, wrapper, _ in worlds[:count]:
            wrapper.step(action)


def _run_batched(batched, actions) -> None:
    for action in actions:
        batched.step(action)


def _time_native(worlds, actions, count: int) -> float:
    start = time.perf_counter()
    _run_native(worlds, actions, count)
    return time.perf_counter() - start


def _time_batched(batched, actions, device: str) -> float:
    _synchronize(device)
    start = time.perf_counter()
    _run_batched(batched, actions)
    _synchronize(device)
    return time.perf_counter() - start


def _time_cuda_actions(batch_actions, device: str) -> tuple[list[torch.Tensor], float]:
    _synchronize(device)
    start = time.perf_counter()
    transferred = [torch.from_numpy(action).to(device=device) for action in batch_actions]
    _synchronize(device)
    return transferred, time.perf_counter() - start


def _summary(samples: list[float], transitions: int) -> dict[str, Any]:
    median = statistics.median(samples)
    return {
        "samples_seconds": samples,
        "median_seconds": median,
        "transitions_per_second": transitions / median,
    }


def _parity_summary(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": report["status"],
        "batch_size": report["batch_size"],
        "horizon": report["horizon"],
        "mode": report["mode"],
        "cumulative_reward": report["cumulative_reward"],
        "cumulative_cost": report["cumulative_cost"],
        "checks": ["observations", "actions", "physical state", "reward", "cost", "terminal flags"],
    }


def benchmark_family(
    reference: dict[str, Any],
    *,
    batch_sizes: tuple[int, ...],
    repeats: int,
    warmup_repeats: int,
    atol: float,
    cuda_device: str = "cuda",
    include_cuda: bool = True,
) -> dict[str, Any]:
    family = reference["family"]
    max_count = max(batch_sizes)
    frames = reference["frames"]
    native_actions = [np.asarray(frame["action"], dtype=np.float32) for frame in frames]
    scenario_action_digest = _digest({
        "config": reference["config"],
        "forecast": [[entry["window"] for entry in frame["forecast"]] for frame in frames],
        "actions": [action.tolist() for action in native_actions],
    })

    with tempfile.TemporaryDirectory(prefix=f"safeor-cuda-benchmark-{family}-") as tmp:
        config_path = Path(tmp) / "config.json"
        setup_start = time.perf_counter()
        config_path.write_text(json.dumps(reference["config"]), encoding="utf-8")
        config_write_seconds = time.perf_counter() - setup_start

        native_setup_start = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            worlds = [
                _native(family, config_path, 7, RecordedForecastService(reference))
                for _ in range(max_count)
            ]
        native_world_setup_seconds = time.perf_counter() - native_setup_start

        rows = []
        detailed_count = min(4, max_count)

        for count in batch_sizes:
            _reset_worlds(worlds[:count])
            trace_setup_start = time.perf_counter()
            trace = _reference_trace(reference)
            forecast_trace_setup_seconds = time.perf_counter() - trace_setup_start

            cpu_setup_start = time.perf_counter()
            batch_cpu = make_batched_from_native(
                worlds[0][0], family=family, num_envs=count, device="cpu", forecast_trace=trace,
            )
            cpu_batch_setup_seconds = time.perf_counter() - cpu_setup_start

            batch_cuda = None
            cuda_batch_setup_seconds = None
            if include_cuda:
                cuda_setup_start = time.perf_counter()
                batch_cuda = make_batched_from_native(
                    worlds[0][0], family=family, num_envs=count, device=cuda_device, forecast_trace=trace,
                )
                _synchronize(cuda_device)
                cuda_batch_setup_seconds = time.perf_counter() - cuda_setup_start

            action_setup_start = time.perf_counter()
            batch_actions = [_broadcast(action, count).copy() for action in native_actions]
            cpu_actions = [torch.from_numpy(action) for action in batch_actions]
            action_preparation_seconds = time.perf_counter() - action_setup_start

            try:
                parity_start = time.perf_counter()
                parity = {
                    "cpu": _check_replay_parity(reference, worlds[0], batch_cpu, native_actions, count=count, label="cpu", atol=atol),
                }
                parity["cpu"]["elapsed_seconds"] = time.perf_counter() - parity_start
                if batch_cuda is not None:
                    parity_start = time.perf_counter()
                    parity["cuda"] = _check_replay_parity(reference, worlds[0], batch_cuda, native_actions, count=count, label="cuda", atol=atol)
                    parity["cuda"]["elapsed_seconds"] = time.perf_counter() - parity_start

                _reset_episode(worlds[:count], batch_cpu, batch_cuda, cuda_device=cuda_device)
                for _ in range(warmup_repeats):
                    _run_native(worlds, native_actions, count)
                    _run_batched(batch_cpu, cpu_actions)
                    if batch_cuda is not None:
                        gpu_actions, _ = _time_cuda_actions(batch_actions, cuda_device)
                        _time_batched(batch_cuda, gpu_actions, cuda_device)
                    _reset_episode(worlds[:count], batch_cpu, batch_cuda, cuda_device=cuda_device)

                native_samples, cpu_samples, cuda_samples, transfer_samples, reset_samples = [], [], [], [], []
                for repeat in range(repeats):
                    reset_samples.append(_reset_episode(worlds[:count], batch_cpu, batch_cuda, cuda_device=cuda_device))
                    order = ["native", "cpu"] + (["cuda"] if batch_cuda is not None else [])
                    shift = repeat % len(order)
                    order = order[shift:] + order[:shift]
                    for mode in order:
                        if mode == "native":
                            native_samples.append(_time_native(worlds, native_actions, count))
                        elif mode == "cpu":
                            cpu_samples.append(_time_batched(batch_cpu, cpu_actions, "cpu"))
                        else:
                            gpu_actions, transfer_seconds = _time_cuda_actions(batch_actions, cuda_device)
                            transfer_samples.append(transfer_seconds)
                            cuda_samples.append(_time_batched(batch_cuda, gpu_actions, cuda_device))

                transitions = count * len(native_actions)
                native_stats = _summary(native_samples, transitions)
                cpu_stats = _summary(cpu_samples, transitions)
                row = {
                    "batch_size": count,
                    "transitions_per_episode": transitions,
                    "setup_seconds": {
                        "shared_native_worlds": native_world_setup_seconds,
                        "cpu_batched_environment": cpu_batch_setup_seconds,
                        "cuda_batched_environment": cuda_batch_setup_seconds,
                        "configuration_write": config_write_seconds,
                        "forecast_trace_materialization": forecast_trace_setup_seconds,
                        "action_batch_preparation": action_preparation_seconds,
                    },
                    "reset_seconds": {
                        "samples": reset_samples,
                        "median": statistics.median(reset_samples),
                    },
                    "parity": parity,
                    "throughput": {
                        "native_cpu": native_stats,
                        "batched_cpu_step_only": cpu_stats,
                    },
                }
                if batch_cuda is not None:
                    cuda_stats = _summary(cuda_samples, transitions)
                    transfer_stats = _summary(transfer_samples, transitions)
                    end_to_end_samples = [step + transfer for step, transfer in zip(cuda_samples, transfer_samples)]
                    end_to_end_stats = _summary(end_to_end_samples, transitions)
                    row["throughput"]["batched_cuda_step_only"] = cuda_stats
                    row["throughput"]["cuda_action_host_to_device_transfer"] = transfer_stats
                    row["throughput"]["batched_cuda_step_plus_action_transfer"] = end_to_end_stats
                    row["speedup"] = {
                        "cuda_vs_batched_cpu_step_only": cpu_stats["median_seconds"] / cuda_stats["median_seconds"],
                        "cuda_step_plus_transfer_vs_batched_cpu": cpu_stats["median_seconds"] / end_to_end_stats["median_seconds"],
                        "cuda_step_only_vs_native_cpu": native_stats["median_seconds"] / cuda_stats["median_seconds"],
                    }
                rows.append(row)
                print(f"{family}: batch={count}, CPU batch={cpu_stats['transitions_per_second']:.1f} transitions/s" + (
                    f", CUDA={row['throughput']['batched_cuda_step_only']['transitions_per_second']:.1f} transitions/s"
                    if batch_cuda is not None else ""
                ))
            finally:
                batch_cpu.close()
                if batch_cuda is not None:
                    batch_cuda.close()

        parity_start = time.perf_counter()
        detailed_parity = {
            "batch_size": detailed_count,
            "cpu": _parity_summary(run_parity(reference, num_envs=detailed_count, device="cpu", optimize=False, atol=atol)),
        }
        if include_cuda:
            detailed_parity["cuda"] = _parity_summary(
                run_parity(reference, num_envs=detailed_count, device=cuda_device, optimize=False, atol=atol)
            )
        detailed_parity["elapsed_seconds"] = time.perf_counter() - parity_start

        for _, wrapper, _ in worlds:
            wrapper.close()

    return {
        "family": family,
        "status": "passed",
        "scenario_action_sha256": scenario_action_digest,
        "action_source": "identical saved optimizer actions broadcast across lanes",
        "scenario_source": "identical saved configuration and forecast windows; native worlds reset with seed 7",
        "detailed_state_parity": detailed_parity,
        "batches": rows,
        "timing_scope": {
            "step_only": "Synchronized environment stepping; excludes construction, reset, parity, action preparation, and action host-to-device copies. Python loop and API overhead remain included.",
            "transfer": "Per-episode copies of every saved batched action from host NumPy memory to the selected CUDA device, synchronized before and after; excludes environment stepping.",
            "step_plus_transfer": "Paired per-repeat CUDA step and action-copy times summed before taking the median.",
            "native_cpu": "Sequential stepping of the same number of independent native CPU worlds, each using the same saved action at each frame.",
        },
    }


def _runtime(cuda_device: str | None) -> dict[str, Any]:
    runtime = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "host": platform.node(),
        "torch": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "torch_cpu_threads": torch.get_num_threads(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": cuda_device,
    }
    if cuda_device is not None and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(cuda_device)
        runtime["cuda_name"] = props.name
        runtime["cuda_total_memory_bytes"] = props.total_memory
        runtime["cuda_capability"] = [props.major, props.minor]
    return runtime


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--family", choices=("all", *FAMILIES), default="all")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=list(DEFAULT_BATCH_SIZES))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup-repeats", type=int, default=1)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cuda-device", default="cuda")
    parser.add_argument("--cpu-only", action="store_true", help="Run CPU paths only, for local smoke checks without CUDA.")
    parser.add_argument("--test-dependency-stubs", action="store_true", help="Enable the repository's local test-only optional-dependency stubs.")
    args = parser.parse_args()

    if args.output.exists():
        parser.error("output exists; choose a fresh path to preserve earlier results")
    if not args.batch_sizes or any(size < 1 for size in args.batch_sizes) or len(set(args.batch_sizes)) != len(args.batch_sizes):
        parser.error("batch sizes must be unique positive integers")
    if args.repeats < 1 or args.warmup_repeats < 0 or not np.isfinite(args.atol) or args.atol < 0:
        parser.error("repeats must be positive, warmup repeats and atol non-negative")
    if not args.cpu_only and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; run on a CUDA host or use --cpu-only for a local CPU smoke check")
    if not args.cpu_only:
        try:
            torch.cuda.get_device_properties(args.cuda_device)
        except (AssertionError, RuntimeError, ValueError) as error:
            parser.error(f"CUDA device {args.cuda_device!r} is unavailable: {error}")
    if args.test_dependency_stubs:
        from diagnostic_scenarios import _activate_test_dependency_stubs
        _activate_test_dependency_stubs()

    raw = json.loads(args.reference.read_text(encoding="utf-8"))
    if not isinstance(raw.get("reports"), list):
        parser.error("reference JSON must contain a reports array")
    selected = [report for report in raw["reports"] if args.family == "all" or report.get("family") == args.family]
    if not selected:
        parser.error("no matching scenario reports found in the reference")

    reports = []
    for reference in selected:
        try:
            report = benchmark_family(
                reference,
                batch_sizes=tuple(args.batch_sizes),
                repeats=args.repeats,
                warmup_repeats=args.warmup_repeats,
                atol=args.atol,
                cuda_device=args.cuda_device,
                include_cuda=not args.cpu_only,
            )
        except Exception as error:
            report = {
                "family": reference.get("family", "unknown"),
                "status": "failed",
                "error_type": type(error).__name__,
                "error": str(error),
            }
            print(f"{report['family']}: failed: {type(error).__name__}: {error}", file=sys.stderr)
        reports.append(report)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "runner": "Benchmarks.benchmark_batched_cuda",
        "reference": str(args.reference),
        "reference_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
        "runtime": _runtime(None if args.cpu_only else args.cuda_device),
        "settings": {
            "family": args.family,
            "batch_sizes": args.batch_sizes,
            "repeats": args.repeats,
            "warmup_repeats": args.warmup_repeats,
            "atol": args.atol,
            "cpu_only": args.cpu_only,
        },
        "reports": reports,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
    print(f"Wrote {args.output}")
    if any(report["status"] != "passed" for report in reports):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
