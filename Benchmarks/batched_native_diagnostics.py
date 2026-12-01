"""Recorded and live-optimizer parity checks for separate batched worlds.

Solver time is measured separately from environment stepping. CPU policy views
are an explicit bridge for existing optimizers, not part of the Torch hot path.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import torch

from environments.batched_native import make_batched_from_native
from environments.forecast_tools import ForecastResult, ForecastService, PersistenceForecaster
from environments.gymnasium_api import FAMILIES, SafeORGymnasiumEnv, _load
from Benchmarks.overestimate_diagnostics import ConstantDemandOverestimator, _jsonable, _make_agent, _state

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCE = Path("output/test_results/batched_reference.json")


def _queue(value):
    result = {}
    for due, arrivals in value.items():
        totals = {}
        for resource, amount in arrivals:
            totals[str(resource)] = totals.get(str(resource), 0.0) + float(amount)
        totals = {resource: amount for resource, amount in totals.items() if amount != 0.0}
        # Native observation construction creates empty future queue entries;
        # dense tensors need not retain these representation-only placeholders.
        if totals:
            result[str(due)] = totals
    return result


def assert_equivalent(actual, expected, *, path="value", atol=1e-5):
    """Compare operational values, allowing only declared numerical tolerance."""
    actual, expected = _jsonable(actual), _jsonable(expected)
    if path.endswith("delayed_production_queue"):
        actual, expected = _queue(actual), _queue(expected)
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise AssertionError(f"{path}: mapping keys differ: {set(actual) if isinstance(actual, dict) else type(actual)} versus {set(expected)}")
        for key in expected:
            assert_equivalent(actual[key], expected[key], path=f"{path}.{key}", atol=atol)
    elif isinstance(expected, (list, tuple)):
        try:
            actual_array, expected_array = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
        except (ValueError, TypeError):
            if len(actual) != len(expected):
                raise AssertionError(f"{path}: sequence length differs")
            for index, (left, right) in enumerate(zip(actual, expected)):
                assert_equivalent(left, right, path=f"{path}[{index}]", atol=atol)
        else:
            np.testing.assert_allclose(actual_array, expected_array, rtol=1e-6, atol=atol, err_msg=path)
    elif isinstance(expected, (int, float, bool)):
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=atol, err_msg=path)
    elif actual != expected:
        raise AssertionError(f"{path}: {actual!r} differs from {expected!r}")


class RecordedForecastService(ForecastService):
    """Evaluator replay of already-issued windows; no model fitting in timing."""

    def __init__(self, reference):
        super().__init__({"overestimate": PersistenceForecaster()})
        self._windows = {}
        for frame in reference["frames"]:
            for result in frame["native_forecasts"]:
                key = (result["issue_time"], tuple(result["channel_names"]), len(result["window"]))
                self._windows[key] = np.asarray(result["window"], dtype=float)

    def forecast(self, model_name, request):
        key = (request.issue_time, tuple(request.channel_names or ()), request.horizon)
        if key not in self._windows:
            raise ValueError(f"recorded native forecast missing for {key}")
        return ForecastResult(window=self._windows[key], model_name=model_name,
                              issue_time=request.issue_time, channel_names=request.channel_names,
                              runtime_seconds=0.0)


def _native(family, config_file, seed, service=None):
    directory, class_name, env_id, _ = FAMILIES[family]
    native = getattr(_load(directory), class_name)(env_id, config_file=str(config_file), device="cpu")
    service = service or ConstantDemandOverestimator(family, 1.0)
    wrapper = SafeORGymnasiumEnv(native, family=family, forecast_tool="overestimate", forecast_service=service)
    observation, _ = wrapper.reset(seed=seed)
    return native, wrapper, observation


def _reference_trace(reference, channel_names=None):
    channel_names = tuple(channel_names or reference["frames"][0]["forecast"][0]["channel_names"])
    windows = np.zeros((reference["horizon"] + 1, reference["forecast_horizon"], len(channel_names)), dtype=np.float32)
    for frame in reference["frames"]:
        forecast = frame["forecast"][0]
        names = forecast["channel_names"]
        values = np.asarray(forecast["window"], dtype=np.float32)
        columns = [names.index(name) for name in channel_names]
        windows[frame["t"]] = values[:, columns]
    return windows


def _synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def _single(value, index=0):
    return value[index].detach().cpu().numpy()


def run_parity(reference, *, num_envs=4, device="cpu", optimize=True, atol=1e-5):
    family = reference["family"]
    with tempfile.TemporaryDirectory(prefix=f"safeor-batched-{family}-") as tmp:
        config_path = Path(tmp) / "config.json"
        config_path.write_text(json.dumps(reference["config"]), encoding="utf-8")
        native, wrapper, observation = _native(family, config_path, 7)
        batched = make_batched_from_native(native, family=family, num_envs=num_envs, device=device, forecast_trace=_reference_trace(reference))
        batch_observation, _ = batched.reset()
        records = []
        solver_seconds = native_step_seconds = batched_step_seconds = 0.0
        try:
            for saved in reference["frames"]:
                t = saved["t"]
                assert_equivalent(observation, saved["observation"], path=f"{family}.saved_observation[{t}]", atol=atol)
                for lane in range(num_envs):
                    assert_equivalent(_single(batch_observation, lane), observation, path=f"{family}.observation[{lane},{t}]", atol=atol)
                actions = []
                if optimize:
                    start = time.perf_counter()
                    native_action = np.asarray(_make_agent(family, wrapper, "gurobi").act(observation), dtype=np.float32)
                    for lane in range(num_envs):
                        view = batched.policy_view(lane)
                        public = SimpleNamespace(legacy_env=view, action_space=view.action_space, observation_space=view.observation_space)
                        action = np.asarray(_make_agent(family, public, "gurobi").act(_single(batch_observation, lane)), dtype=np.float32)
                        assert_equivalent(action, native_action, path=f"{family}.optimized_action[{lane},{t}]", atol=atol)
                        actions.append(action)
                    solver_seconds += time.perf_counter() - start
                    assert_equivalent(native_action, saved["action"], path=f"{family}.saved_action[{t}]", atol=atol)
                else:
                    native_action = np.asarray(saved["action"], dtype=np.float32)
                    actions = [native_action] * num_envs
                before = _state(native)
                for lane in range(num_envs):
                    view_state = _state(batched.policy_view(lane))
                    # Compare every field retained by the original trace;
                    # kernels may export additional diagnostics as well.
                    assert_equivalent({key: view_state[key] for key in before}, before, path=f"{family}.state[{lane},{t}]", atol=atol)
                start = time.perf_counter()
                next_observation, reward, term, trunc, info = wrapper.step(native_action)
                native_step_seconds += time.perf_counter() - start
                action_tensor = torch.as_tensor(np.stack(actions), device=device)
                _synchronize(device)
                start = time.perf_counter()
                batch_next, batch_reward, batch_term, batch_trunc, batch_info = batched.step(action_tensor)
                _synchronize(device)
                batched_step_seconds += time.perf_counter() - start
                assert_equivalent(reward, saved["reward"], path=f"{family}.saved_reward[{t}]", atol=atol)
                assert_equivalent(info["cost"], saved["cost"], path=f"{family}.saved_cost[{t}]", atol=atol)
                assert_equivalent(next_observation, saved["next_observation"], path=f"{family}.saved_next_observation[{t}]", atol=atol)
                after = _state(native)
                for lane in range(num_envs):
                    assert_equivalent(_single(batch_next, lane), next_observation, path=f"{family}.next_observation[{lane},{t}]", atol=atol)
                    assert_equivalent(float(batch_reward[lane].cpu()), reward, path=f"{family}.reward[{lane},{t}]", atol=atol)
                    assert_equivalent(float(batch_info["cost"][lane].cpu()), info["cost"], path=f"{family}.cost[{lane},{t}]", atol=atol)
                    assert bool(batch_term[lane].cpu()) == term and bool(batch_trunc[lane].cpu()) == trunc
                    view_state = _state(batched.policy_view(lane))
                    assert_equivalent({key: view_state[key] for key in after}, after, path=f"{family}.next_state[{lane},{t}]", atol=atol)
                records.append({
                    "t": t, "native_action": native_action.tolist(), "batched_actions": np.asarray(actions).tolist(),
                    "native_reward": reward, "batched_reward": _jsonable(batch_reward),
                    "native_cost": info["cost"], "batched_cost": _jsonable(batch_info["cost"]),
                    "native_next_observation": next_observation.tolist(), "batched_next_observation": _jsonable(batch_next),
                    "batched_physical_state": _jsonable(batched.physical_tensors()),
                })
                observation, batch_observation = next_observation, batch_next
            return {
                "family": family, "status": "passed", "batch_size": num_envs, "device": str(device),
                "horizon": batched.horizon, "mode": "live_optimization" if optimize else "saved_optimization_action_replay",
                "absolute_tolerance": atol, "relative_tolerance": 1e-6,
                "frames": records, "cumulative_reward": _jsonable(batched.cumulative_reward),
                "cumulative_cost": _jsonable(batched.cumulative_cost),
                "solver_and_policy_export_seconds": solver_seconds,
                "native_single_lane_step_seconds": native_step_seconds,
                "batched_step_seconds": batched_step_seconds,
                "timing_note": "Setup, action transfers, comparisons, policy exports and solver time are outside step timing. This is not a statistically rigorous throughput benchmark.",
            }
        finally:
            wrapper.close()
            batched.close()


def benchmark_steps(reference, *, batch_sizes=(1, 32), repeats=3, device="cpu"):
    family, results = reference["family"], []
    with tempfile.TemporaryDirectory(prefix=f"safeor-throughput-{family}-") as tmp:
        path = Path(tmp) / "config.json"
        path.write_text(json.dumps(reference["config"]), encoding="utf-8")
        for count in batch_sizes:
            # The baseline steps count separate native worlds, not just one.
            with contextlib.redirect_stdout(io.StringIO()):
                baselines = [_native(family, path, 7, RecordedForecastService(reference)) for _ in range(count)]
            batched = make_batched_from_native(baselines[0][0], family=family, num_envs=count, device=device, forecast_trace=_reference_trace(reference))
            native_actions = [np.asarray(frame["action"], dtype=np.float32) for frame in reference["frames"]]
            tensor_actions = [torch.as_tensor(np.broadcast_to(action, (count, len(action))).copy(), device=device) for action in native_actions]
            cpu_samples, tensor_samples = [], []
            try:
                # One untimed warmup for each engine, then repeated episodes.
                for repeat in range(repeats + 1):
                    with contextlib.redirect_stdout(io.StringIO()):
                        for _, wrapper, _ in baselines:
                            wrapper.reset(seed=7)
                        batched.reset()
                        start = time.perf_counter()
                        for action in native_actions:
                            for _, wrapper, _ in baselines:
                                wrapper.step(action)
                        cpu_elapsed = time.perf_counter() - start
                        _synchronize(device)
                        start = time.perf_counter()
                        for action in tensor_actions:
                            batched.step(action)
                        _synchronize(device)
                        tensor_elapsed = time.perf_counter() - start
                    if repeat:
                        cpu_samples.append(cpu_elapsed)
                        tensor_samples.append(tensor_elapsed)
                transitions = count * len(native_actions)
                cpu_time, tensor_time = statistics.median(cpu_samples), statistics.median(tensor_samples)
                results.append({
                    "batch_size": count, "transitions_per_repeat": transitions,
                    "native_seconds": cpu_samples, "batched_seconds": tensor_samples,
                    "native_median_seconds": cpu_time, "batched_median_seconds": tensor_time,
                    "native_transitions_per_second": transitions / cpu_time,
                    "batched_transitions_per_second": transitions / tensor_time,
                    "speedup": cpu_time / tensor_time,
                    "timing_scope": "Physical transition plus observation/forecast refresh; excludes setup, resets, model fitting/backtesting, solver and transfers. Both engines replay identical already-issued forecast windows. Native retains its public adapter/encoding overhead.",
                })
            finally:
                for _, wrapper, _ in baselines:
                    wrapper.close()
                batched.close()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--family", choices=("all", *FAMILIES), default="all")
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--replay-only", action="store_true")
    parser.add_argument("--benchmark-batches", type=int, nargs="*", default=[])
    parser.add_argument("--benchmark-repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--test-dependency-stubs", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists; choose a fresh path to preserve old results")
    if args.num_envs < 1 or args.benchmark_repeats < 1 or any(value < 1 for value in args.benchmark_batches):
        parser.error("batch sizes and repeat count must be positive")
    if args.test_dependency_stubs:
        from diagnostic_scenarios import _activate_test_dependency_stubs
        _activate_test_dependency_stubs()
    references = json.loads(args.reference.read_text(encoding="utf-8"))["reports"]
    reports = []
    for reference in references:
        if args.family != "all" and reference["family"] != args.family:
            continue
        try:
            report = run_parity(reference, num_envs=args.num_envs, device=args.device, optimize=not args.replay_only)
            if args.benchmark_batches:
                report["throughput"] = benchmark_steps(reference, batch_sizes=args.benchmark_batches, repeats=args.benchmark_repeats, device=args.device)
        except Exception as error:
            report = {"family": reference["family"], "status": "failed", "error_type": type(error).__name__, "error": str(error)}
        reports.append(report)
        print(reference["family"], report["status"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump({"schema_version": 1, "reference": str(args.reference),
                   "runtime": {"python": sys.version.split()[0], "torch": torch.__version__,
                               "cuda_available": torch.cuda.is_available(), "device": args.device,
                               "torch_cpu_threads": torch.get_num_threads()},
                   "reports": reports}, stream, indent=2, allow_nan=False)
    if not reports or any(report["status"] != "passed" for report in reports):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
