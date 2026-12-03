"""Long, hand-checkable optimization rollouts with constant demand forecasts."""

from __future__ import annotations

import argparse
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from typing import Any

import numpy as np

from environments.forecast_tools import ForecastRequest, ForecastService, PersistenceForecaster
from environments.gymnasium_api import FAMILIES, SafeORGymnasiumEnv, _load

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    "network": ("rtn", "stn", "supply_chain"),
    "process": ("asu", "gasu", "blending"),
    "energy": ("gtep", "grid_storage", "unit_commitment"),
}


def _jsonable(value: Any) -> Any:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _is_demand(family: str, name: str) -> bool:
    name = name.lower()
    if family in {"rtn", "stn", "unit_commitment"}:
        return "price" not in name and "utility" not in name
    if family in {"gtep", "grid_storage", "supply_chain"}:
        return True
    return "demand" in name


class ConstantDemandOverestimator(ForecastService):
    """Causal persistence with bias on future demand only.

    The independent test harness requires constant episode profiles. No future
    truth is passed into a model. Prices and source availability are unchanged.
    """

    def __init__(self, family: str, demand_bias: float = 1.0):
        super().__init__({"overestimate": PersistenceForecaster()})
        self.family = family
        self.demand_bias = float(demand_bias)
        if not np.isfinite(self.demand_bias) or self.demand_bias < 0:
            raise ValueError("demand_bias must be finite and non-negative")
        self.issued = []

    def forecast(self, model_name: str, request: ForecastRequest):
        result = super().forecast(model_name, request)
        window = result.window.copy()
        direction = -1.0 if self.family in {"rtn", "stn"} else 1.0
        for column, name in enumerate(request.channel_names or ()):
            if _is_demand(self.family, name):
                window[1:, column] += direction * self.demand_bias
        result = replace(result, window=window, backtest_mae=None)
        self.issued.append((request, result))
        return result


def load_group_cases(group: str, *, horizon: int = 12, forecast_horizon: int = 4) -> list[dict]:
    if group not in GROUPS:
        raise ValueError(f"unknown group {group!r}")
    path = ROOT / "tests" / "fixtures" / "long_horizon_forecasts" / f"{group}.py"
    name = f"_safeor_long_forecast_{group}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load diagnostic configurations from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.build_cases(horizon=horizon, forecast_horizon=forecast_horizon)


def _make_agent(family: str, env: SafeORGymnasiumEnv, solver: Any):
    if family in {"rtn", "stn", "supply_chain"}:
        from algorithms.optimization_agents.network_forecast_bridge import make_network_forecast_optimization_agent
        return make_network_forecast_optimization_agent(family, env.legacy_env, solver=solver)
    if family in {"asu", "gasu"}:
        from algorithms.optimization_agents.process_forecast_bridge import make_process_forecast_optimization_agent
        return make_process_forecast_optimization_agent(family, env, solver=solver)
    if family == "blending":
        from algorithms.optimization_agents.blending_agent import BlendingRollingOptimizationAgent
        return BlendingRollingOptimizationAgent(env, solver_name=solver)
    from algorithms.optimization_agents.gtep_agent import GTEPOptimizationAgent
    from algorithms.optimization_agents.grid_storage_agent import GridStorageOptimizationAgent
    from algorithms.optimization_agents.unit_commitment_agent import UnitCommitmentOptimizationAgent
    if family == "grid_storage" and isinstance(solver, str) and solver.lower().startswith("gurobi"):
        from algorithms.optimization_agents.energy_common import resolve_solver
        solver = resolve_solver(solver)
        # These small convex-QP diagnostics use simplex to avoid barrier's
        # tiny interior-point charging artifacts in the exact-demand control.
        solver.options["Method"] = 0
    return {"gtep": GTEPOptimizationAgent,
            "grid_storage": GridStorageOptimizationAgent,
            "unit_commitment": UnitCommitmentOptimizationAgent}[family](env, solver=solver)


def _state(native: Any) -> dict:
    result = {}
    state = getattr(native, "state", None)
    if state is not None:
        result["native_state"] = _jsonable(state)
    inventory = getattr(native, "inventory", None)
    if inventory is not None:
        resources = getattr(native, "resources", None)
        result["inventory"] = (
            {str(name): float(value) for name, value in zip(resources, inventory)}
            if resources is not None else _jsonable(inventory)
        )
    for field in ("E", "soc", "delayed_production_queue", "demand_today"):
        if hasattr(native, field):
            result[field] = _jsonable(getattr(native, field))
    return result


def _solver_report(agent: Any, family: str, native: Any, issue_time: int) -> dict:
    result = getattr(agent, "last_forecast_result", None)
    if result is not None and callable(getattr(result, "to_report", None)):
        report = _jsonable(result.to_report())
        report.update(uses_forecasts=True, uses_actual_future_timeseries=False)
        return report
    wrapped = getattr(agent, "last_result", None)
    raw = getattr(wrapped, "raw_result", None)
    report = _jsonable(raw) if isinstance(raw, dict) else {"plan": _jsonable(raw)}
    from algorithms.optimization_agents.causal_snapshot import make_blending_snapshot, make_causal_energy_snapshot
    snapshot = make_blending_snapshot(native) if family == "blending" else make_causal_energy_snapshot(family, native)
    report.update(uses_forecasts=True, uses_actual_future_timeseries=False,
                  snapshot={"family": family, "time_index": issue_time,
                            "horizon": snapshot.horizon, "data": _jsonable(vars(snapshot.model_env))})
    return report


def _audit_constant_profiles(native: Any, family: str, horizon: int) -> dict:
    """Privileged evaluator only: validate full profiles before any action.

    A detached namespace with the final clock reuses the native series layout;
    it never changes the simulator clock or reaches a policy/model callback.
    """
    from environments.tool_forecasting import public_forecast_request
    evaluator = SimpleNamespace(**vars(native))
    evaluator.t = horizon if family == "grid_storage" else horizon - 1
    evaluator.current_hour = evaluator.current_day = horizon - 1
    full = public_forecast_request(evaluator, family)
    if len(full.history) != horizon:
        raise AssertionError("the profile audit did not cover the entire episode")
    np.testing.assert_allclose(full.history, np.broadcast_to(full.history[0], full.history.shape), rtol=0, atol=1e-7)
    return {"channel_names": list(full.channel_names or ()), "constant_values": full.history[0].tolist()}


def run_case(case: dict, solver: Any = "gurobi", *, demand_bias: float = 1.0) -> dict:
    family = case["family"]
    directory, class_name, env_id, _ = FAMILIES[family]
    service = ConstantDemandOverestimator(family, demand_bias)
    with tempfile.TemporaryDirectory(prefix=f"safeor-overestimate-{family}-") as tmp:
        config_path = Path(tmp) / "config.json"
        config_path.write_text(json.dumps(case["config"]), encoding="utf-8")
        native = getattr(_load(directory), class_name)(env_id, config_file=str(config_path), device="cpu")
        env = SafeORGymnasiumEnv(native, family=family, forecast_tool="overestimate", forecast_service=service)
        try:
            observation, _ = env.reset(seed=int(case.get("seed", 7)))
            first_request = env.forecast_request()
            if first_request.horizon < 2:
                raise ValueError("long forecast diagnostics require at least two visible periods")
            frames = []
            horizon = int(getattr(native, "T", getattr(native, "time_periods", 0)))
            if horizon < 1:
                raise ValueError("the diagnostic environment has no finite horizon")
            profile_audit = _audit_constant_profiles(native, family, horizon)
            agent = _make_agent(family, env, solver)
            done = False
            while not done:
                context = env.forecast_request()
                np.testing.assert_allclose(context.history, np.broadcast_to(context.history[0], context.history.shape), rtol=0, atol=1e-7)
                issued = [(request, result) for request, result in service.issued if request.issue_time == context.issue_time]
                public_forecast = service.forecast("overestimate", context)
                for request, result in issued:
                    np.testing.assert_array_equal(result.window[0], request.history[-1])
                    valid = min(request.horizon, horizon - context.issue_time)
                    for column, name in enumerate(request.channel_names or ()):
                        delta = (demand_bias * (-1 if family in {"rtn", "stn"} else 1)) if _is_demand(family, name) else 0
                        np.testing.assert_allclose(result.window[1:valid, column], request.history[-1, column] + delta, rtol=0, atol=1e-7)
                before = _state(native)
                action = np.asarray(agent.act(observation), dtype=env.action_space.dtype)
                if not env.action_space.contains(action):
                    raise AssertionError("the optimization agent returned an out-of-space action")
                solver_report = _solver_report(agent, family, native, context.issue_time)
                next_observation, reward, terminated, truncated, info = env.step(action)
                frames.append({
                    "t": context.issue_time, "observation": observation.tolist(),
                    "state": before, "action": action.tolist(),
                    "forecast": [public_forecast.to_dict()],
                    "native_forecasts": [result.to_dict() for _request, result in issued],
                    "solver_report": solver_report, "reward": reward, "cost": info["cost"],
                    "next_observation": next_observation.tolist(), "next_state": _state(native),
                    "terminated": terminated, "truncated": truncated,
                })
                observation = next_observation
                done = terminated or truncated
                if len(frames) > horizon:
                    raise AssertionError("episode failed to terminate within its horizon")
            if len(frames) != horizon:
                raise AssertionError(f"episode stopped after {len(frames)} of {horizon} periods")
            return {"family": family, "description": case["description"],
                    "horizon": horizon, "forecast_horizon": first_request.horizon,
                    "demand_bias": demand_bias, "expected": case.get("expected", {}),
                    "constant_external_profiles": profile_audit,
                    "config": case["config"], "frames": frames,
                    "cumulative_reward": sum(frame["reward"] for frame in frames),
                    "cumulative_cost": sum(frame["cost"] for frame in frames),
                    "final_observation": observation.tolist()}
        finally:
            env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("all", *FAMILIES), default="all")
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--forecast-horizon", type=int, default=4)
    parser.add_argument("--solver", default="gurobi")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--test-dependency-stubs", action="store_true")
    args = parser.parse_args()
    if args.horizon < 5 or not 2 <= args.forecast_horizon <= args.horizon:
        parser.error("require horizon >= 5 and 2 <= forecast horizon <= full horizon")
    if args.output.exists():
        parser.error("output exists; choose a new path to preserve older results")
    if args.test_dependency_stubs:
        from diagnostic_scenarios import _activate_test_dependency_stubs
        _activate_test_dependency_stubs()
    groups = [group for group, families in GROUPS.items() if args.family == "all" or args.family in families]
    if "network" in groups and args.forecast_horizon != 4:
        parser.error("the hand-derived network scenarios require a four-period forecast window")
    cases = [case for group in groups for case in load_group_cases(group, horizon=args.horizon, forecast_horizon=args.forecast_horizon)]
    selected = [case for case in cases if args.family == "all" or case["family"] == args.family]
    reports = [run_case(case, args.solver) for case in selected]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump({"schema_version": 1, "forecaster": "causal persistence with future-demand bias +1 physical unit", "reports": reports}, stream, indent=2, allow_nan=False)
    print(f"Recorded {len(reports)} optimized long-horizon rollouts in {args.output}")


if __name__ == "__main__":
    main()
