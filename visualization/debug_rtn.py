"""Explicit, CPU-only random-agent runner for debugging RTN observations."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from typing import Any, Iterator

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np

from algorithms.random_agents.rtn_agent import RTNRandomAgent
from environments.gymnasium_api import (
    SafeORGymnasiumEnv,
    _load,
    make_gymnasium_env,
)
from visualization.network import plot_rtn


DEFAULT_SEED = 17
DEFAULT_AGENT_SEED = 42


def _as_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _native_env(env: Any) -> Any:
    return getattr(env, "legacy_env", env)


def _make_env(*, seed: int, config_file: str | Path | None) -> SafeORGymnasiumEnv:
    if config_file is None:
        return make_gymnasium_env(
            "rtn",
            difficulty="xxs",
            seed=seed,
            forecast_mode="deterministic",
            device="cpu",
        )

    config_path = Path(config_file).expanduser().resolve(strict=True)
    if not config_path.is_file():
        raise ValueError(f"RTN config file is not a file: {config_path}")
    env_module = _load("Resource Task Network")
    native = env_module.RTNEnv(
        "rtn-v0",
        config_file=str(config_path),
        device="cpu",
    )
    return SafeORGymnasiumEnv(native, family="rtn")


def _decode_observation(observation: Any, native: Any, period: int) -> dict[str, Any]:
    """Decode a copied flat RTN observation without reading simulator truth."""

    values = np.array(_as_numpy(observation), dtype=np.float64, copy=True).reshape(-1)
    resources = list(native.resources)
    pending_resources = list(native.pending_resources)
    products = list(native.products)
    utilities = list(native.exogenous_series_layout.get("utility_prices", ()))
    horizon = int(native.T)
    forecast_horizon = int(native.forecast_horizon)
    max_tau = int(native.max_tau)

    inventory_size = len(resources)
    pending_size = max_tau * len(pending_resources)
    demand_size = horizon * len(products)
    utility_size = forecast_horizon * len(utilities)
    expected_size = inventory_size + pending_size + demand_size + utility_size
    if values.size != expected_size:
        raise ValueError(
            f"RTN observation has {values.size} entries; expected {expected_size} "
            "from the native inventory, pending, demand, and utility blocks"
        )

    inventory_stop = inventory_size
    pending_stop = inventory_stop + pending_size
    demand_stop = pending_stop + demand_size

    inventory_values = values[:inventory_stop]
    pending_values = values[inventory_stop:pending_stop].reshape(
        max_tau, len(pending_resources)
    )
    demand_values = values[pending_stop:demand_stop].reshape(horizon, len(products))
    utility_values = values[demand_stop:].reshape(forecast_horizon, len(utilities))

    visible_horizon = min(forecast_horizon, max(0, horizon - int(period)))
    visible_demand_window = {
        str(product): [float(value) for value in demand_values[:visible_horizon, index]]
        for index, product in enumerate(products)
    }
    visible_utility_window = {
        str(utility): [float(value) for value in utility_values[:visible_horizon, index]]
        for index, utility in enumerate(utilities)
    }

    current_forecast = {
        product: window[0]
        for product, window in visible_demand_window.items()
        if window
    }
    current_demand = dict(current_forecast)
    pending_by_delivery = {
        f"{resource} @ t+{offset + 1}": float(pending_values[offset, index])
        for offset in range(max_tau)
        for index, resource in enumerate(pending_resources)
    }

    return {
        "t": int(period),
        "inventory": {
            str(resource): float(inventory_values[index])
            for index, resource in enumerate(resources)
        },
        "pending": pending_by_delivery,
        # The renderer sums values in this map, so keep only the current scalar.
        "forecast": current_forecast,
        "demand": current_demand,
        # Preserve the full policy-visible windows without changing renderer semantics.
        "visible_demand_window": visible_demand_window,
        "visible_utility_window": visible_utility_window,
    }


def _audit_current_demand(native: Any, period: int, decoded: dict[str, Any]) -> dict[str, Any]:
    """Check the current exact forecast against truth in a privileged audit field."""

    if period >= int(native.T):
        return {
            "classification": "privileged_current_demand_audit",
            "t": int(period),
            "actual_demand": None,
            "first_forecast_matches_actual": None,
        }

    actual_values = np.array(
        native.exogenous_data.at(period)["demand"], dtype=np.float64, copy=True
    ).reshape(-1)
    actual = {
        str(product): float(actual_values[index])
        for index, product in enumerate(native.products)
    }
    visible = decoded["forecast"]
    for product, realized in actual.items():
        if product not in visible or not np.isclose(
            visible[product], realized, rtol=1e-6, atol=1e-6
        ):
            raise AssertionError(
                f"RTN t={period} current forecast for {product!r} "
                f"({visible.get(product)!r}) does not match the current realization "
                f"({realized!r})"
            )
    return {
        "classification": "privileged_current_demand_audit",
        "t": int(period),
        "actual_demand": actual,
        "first_forecast_matches_actual": True,
    }


def _plot_state(decoded: dict[str, Any]) -> dict[str, Any]:
    """Build the renderer's scalar-per-period view of a visible state."""

    state = {
        "t": decoded["t"],
        "inventory": dict(decoded["inventory"]),
        "pending": dict(decoded["pending"]),
        "forecast": dict(decoded["forecast"]),
        "visible_demand_window": {
            key: list(values)
            for key, values in decoded["visible_demand_window"].items()
        },
        "visible_utility_window": {
            key: list(values)
            for key, values in decoded["visible_utility_window"].items()
        },
    }
    if decoded["demand"]:
        state["demand"] = dict(decoded["demand"])
    return state


def _physical_snapshot(
    native: Any,
    period: int,
    agent_visible_pending: dict[str, float],
) -> dict[str, Any]:
    queue = getattr(native, "delayed_production_queue", {})
    pending_queue = {}
    due_now_by_resource: dict[str, float] = {}
    for delivery_time, entries in queue.items():
        try:
            is_due_now = int(delivery_time) == int(period)
        except (TypeError, ValueError):
            is_due_now = False
        normalized = []
        for entry in entries:
            if isinstance(entry, dict):
                resource = entry.get("resource", entry.get("name", "unknown"))
                amount = entry.get("amount", entry.get("quantity", 0.0))
            else:
                resource, amount = entry[:2]
            resource_name = str(resource)
            amount_value = float(amount)
            normalized.append({"resource": resource_name, "amount": amount_value})
            if is_due_now:
                due_now_by_resource[resource_name] = (
                    due_now_by_resource.get(resource_name, 0.0) + amount_value
                )
        if normalized:
            pending_queue[str(delivery_time)] = normalized
    due_now_omitted = (
        int(period) < int(native.T)
        and any(amount > 1e-8 for amount in due_now_by_resource.values())
    )
    return {
        "classification": "privileged_offline_physical_state",
        "t": int(period),
        "inventory": {
            str(resource): float(native.inventory[index])
            for index, resource in enumerate(native.resources)
        },
        "pending_queue_by_delivery_time": pending_queue,
        "queue_layout_diagnostic": {
            "due_now_by_resource": due_now_by_resource,
            "agent_visible_pending_by_delivery": dict(agent_visible_pending),
            "agent_pending_layout_starts_at": "t+1",
            "due_now_omitted_from_agent_pending_layout": due_now_omitted,
            "explanation": (
                "The pending_outputs slots in the agent observation start at t+1; "
                "arrivals due at current t must already be included in inventory "
                "and removed from the physical queue."
            ),
        },
    }


def _auditor_pending_state(
    physical_state: dict[str, Any], pending_resources: list[str]
) -> dict[str, float]:
    """Project every queued delivery into a privileged plotting-only trace."""

    period = int(physical_state["t"])
    pending = {f"{resource} @ due_now": 0.0 for resource in pending_resources}
    for delivery_time, entries in physical_state[
        "pending_queue_by_delivery_time"
    ].items():
        offset = int(delivery_time) - period
        slot = "due_now" if offset == 0 else f"t+{offset}"
        for entry in entries:
            key = f"{entry['resource']} @ {slot}"
            pending[key] = pending.get(key, 0.0) + float(entry["amount"])
    return pending


def _auditor_plot_state(
    visible_state: dict[str, Any],
    physical_state: dict[str, Any],
    pending_resources: list[str],
) -> dict[str, Any]:
    state = dict(visible_state)
    state["pending"] = _auditor_pending_state(physical_state, pending_resources)
    return state


@contextmanager
def _capture_sanitized_action(native: Any) -> Iterator[dict[str, Any]]:
    """Capture the sanitizer's real result during step, without calling it twice."""

    captured: dict[str, Any] = {}
    original = native.sanitize_action
    had_instance_override = "sanitize_action" in native.__dict__
    previous_instance_value = native.__dict__.get("sanitize_action")

    def recording_sanitizer(raw_action: Any) -> Any:
        captured["sanitizer_input"] = np.array(
            _as_numpy(raw_action), copy=True
        ).reshape(-1)
        sanitized = original(raw_action)
        captured["sanitized_native_action"] = np.array(
            _as_numpy(sanitized), copy=True
        ).reshape(-1)
        return sanitized

    native.sanitize_action = recording_sanitizer
    try:
        yield captured
    finally:
        if had_instance_override:
            native.sanitize_action = previous_instance_value
        else:
            del native.sanitize_action


def _planned_outputs(output_dir: Path, periods: int) -> dict[str, Any]:
    step_images = [output_dir / f"step_{index:03d}.png" for index in range(periods + 1)]
    return {
        "step_images": step_images,
        "summary_image": output_dir / "summary.png",
        "auditor_summary": output_dir / "auditor_summary.png",
        "trace": output_dir / "trace.json",
        "console_log": output_dir / "console.txt",
        "config": output_dir / "config.json",
    }


def _check_output_paths(paths: dict[str, Any], *, overwrite: bool) -> None:
    files = [
        *paths["step_images"],
        paths["summary_image"],
        paths["auditor_summary"],
        paths["trace"],
        paths["console_log"],
        paths["config"],
    ]
    directories = [path for path in files if path.exists() and path.is_dir()]
    if directories:
        raise IsADirectoryError(
            "output artifact path is a directory: "
            + ", ".join(str(path) for path in directories)
        )
    symlinks = [path for path in files if path.is_symlink()]
    if symlinks:
        raise FileExistsError(
            "refusing to write through artifact symlink: "
            + ", ".join(str(path) for path in symlinks)
        )
    existing = [path for path in files if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "output artifacts already exist; pass --overwrite to replace them: "
            + ", ".join(str(path) for path in existing)
        )


def _save_plot(path: Path, trace: dict[str, Any], native: Any, title: str) -> None:
    figure, axes = plot_rtn(trace, env=native, title=title)
    axes["performance"].set_xlabel("Transition end t+1 (reward r_t, cost c_t)")
    axes["inventory"].set_xlabel("State time t")
    axes["flow"].set_xlabel("State time t")
    axes["demand"].set_xlabel("Decision time t (D_t)")
    try:
        figure.savefig(path, dpi=130, bbox_inches="tight")
    finally:
        plt.close(figure)


def _json_text(value: Any) -> str:
    return json.dumps(_json_safe(value), indent=2, sort_keys=True, allow_nan=False)


def run_debug_rtn(
    *,
    output_dir: str | Path,
    config_file: str | Path | None = None,
    seed: int = DEFAULT_SEED,
    agent_seed: int = DEFAULT_AGENT_SEED,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run and save one explicit RTN random-agent episode."""

    destination = Path(output_dir).expanduser().resolve()
    if destination.exists() and not destination.is_dir():
        raise NotADirectoryError(f"output path is not a directory: {destination}")
    destination.mkdir(parents=True, exist_ok=True)

    env = _make_env(seed=seed, config_file=config_file)
    native = _native_env(env)
    try:
        periods = int(native.T)
        outputs = _planned_outputs(destination, periods)
        _check_output_paths(outputs, overwrite=overwrite)
        config_source = Path(native.config_file).expanduser().resolve(strict=True)
        config_text = config_source.read_text(encoding="utf-8")

        agent = RTNRandomAgent(env, seed=agent_seed)
        transcript: list[str] = []

        def emit(title: str, value: Any) -> None:
            message = title + "\n" + _json_text(value)
            print(message, flush=True)
            transcript.append(message)

        emit(
            "RTN DEBUG RUN",
            {
                "demand_convention": (
                    "RTN demand is signed; negative values represent withdrawals."
                ),
                "reward_and_cost": (
                    "reward is the raw operating reward; safety cost is reported "
                    "separately, with reward_minus_cost also shown per transition."
                ),
            },
        )

        observation, _reset_info = env.reset(seed=seed)
        observations = [np.array(_as_numpy(observation), copy=True).reshape(-1)]
        decoded = _decode_observation(observation, native, 0)
        current_audit = _audit_current_demand(native, 0, decoded)
        states = [_plot_state(decoded)]
        rewards: list[float] = []
        costs: list[float] = []
        steps: list[dict[str, Any]] = []
        privileged_physical_states = [
            _physical_snapshot(native, 0, decoded["pending"])
        ]

        emit(
            "INITIAL STATE — (s_0 before a_0; exact D_0 is demand-window slot 0)",
            {
                "observation": observations[0],
                "decoded_visible_state_and_forecast": decoded,
                "privileged_current_demand_audit": current_audit,
                "privileged_physical_state": privileged_physical_states[0],
            },
        )
        _save_plot(
            outputs["step_images"][0],
            {"states": states, "rewards": rewards, "costs": costs},
            native,
            "RTN random debug — initial state (t=0)",
        )

        for period in range(periods):
            # Keep the policy input as the observation returned by reset/step.
            raw_action = agent.act(observation)
            raw_action_copy = np.array(_as_numpy(raw_action), copy=True).reshape(-1)
            task_names = [str(name) for name in native.task_names]

            with _capture_sanitized_action(native) as captured:
                transition = env.step(raw_action)
            if len(transition) != 5:
                raise ValueError("formal RTN env.step(action) must return five values")
            next_observation, reward, terminated, truncated, info = transition
            reward_value = float(_as_numpy(reward).item())
            cost_value = float(info["cost"])
            reward_minus_cost = reward_value - cost_value
            terminated_value = bool(terminated)
            truncated_value = bool(truncated)
            done = terminated_value or truncated_value

            next_observation_copy = np.array(
                _as_numpy(next_observation), copy=True
            ).reshape(-1)
            next_decoded = _decode_observation(next_observation, native, period + 1)
            next_audit = _audit_current_demand(native, period + 1, next_decoded)
            next_state = _plot_state(next_decoded)
            observations.append(next_observation_copy)
            states.append(next_state)
            rewards.append(reward_value)
            costs.append(cost_value)

            sanitizer_input = captured.get("sanitizer_input")
            sanitized_action = captured.get("sanitized_native_action")
            raw_by_task = {
                name: float(raw_action_copy[index])
                for index, name in enumerate(task_names)
            }
            sanitized_by_task = (
                {
                    name: float(sanitized_action[index])
                    for index, name in enumerate(task_names)
                }
                if sanitized_action is not None
                else None
            )
            privileged_after = _physical_snapshot(
                native, period + 1, next_decoded["pending"]
            )
            privileged_physical_states.append(privileged_after)
            step_record = {
                "t": period,
                "raw_action": raw_action_copy,
                "raw_action_by_task": raw_by_task,
                "sanitizer_input": sanitizer_input,
                "actual_sanitized_native_action": sanitized_action,
                "actual_sanitized_action_by_task": sanitized_by_task,
                "reward": reward_value,
                "cost": cost_value,
                "reward_minus_cost": reward_minus_cost,
                "next_observation": next_observation_copy,
                "terminated": terminated_value,
                "truncated": truncated_value,
                "done": done,
                "privileged_current_demand_audit": current_audit,
                "next_privileged_current_demand_audit": next_audit,
                "privileged_physical_state_after": privileged_after,
            }
            steps.append(step_record)

            emit(
                f"TRANSITION — s_{period}, a_{period} -> r_{period}, c_{period}, s_{period + 1}",
                {
                    "observation": observations[-2],
                    "decoded_visible_state_and_forecast": decoded,
                    "raw_action": raw_action_copy,
                    "raw_action_by_task": raw_by_task,
                    "sanitizer_input_after_environment_clipping": sanitizer_input,
                    "actual_sanitized_native_action_by_task": sanitized_by_task,
                    "reward": reward_value,
                    "cost": cost_value,
                    "reward_minus_cost": reward_minus_cost,
                    "next_observation": next_observation_copy,
                    "next_decoded_visible_state_and_forecast": next_decoded,
                    "terminated": terminated_value,
                    "truncated": truncated_value,
                    "done": done,
                    "privileged_physical_state_after": privileged_after,
                    "queue_layout_diagnostic": privileged_after[
                        "queue_layout_diagnostic"
                    ],
                },
            )
            if privileged_after["queue_layout_diagnostic"][
                "due_now_omitted_from_agent_pending_layout"
            ]:
                emit(
                    "WARNING — due-now RTN queue entries are outside the agent pending layout",
                    privileged_after["queue_layout_diagnostic"],
                )
            _save_plot(
                outputs["step_images"][period + 1],
                {"states": states, "rewards": rewards, "costs": costs},
                native,
                f"RTN random debug — state after step {period + 1} (t={period + 1})",
            )

            observation = next_observation
            decoded = next_decoded
            current_audit = next_audit
            if done:
                break

        renderer_trace = {"states": states, "rewards": rewards, "costs": costs}
        _save_plot(
            outputs["summary_image"],
            renderer_trace,
            native,
            "RTN random debug — agent-visible summary",
        )
        privileged_queue_states = [
            _auditor_plot_state(state, physical, list(native.pending_resources))
            for state, physical in zip(states, privileged_physical_states)
        ]
        _save_plot(
            outputs["auditor_summary"],
            {
                "states": privileged_queue_states,
                "rewards": rewards,
                "costs": costs,
            },
            native,
            "Privileged simulator queue (not agent observation)",
        )

        trace = {
            "metadata": {
                "family": "rtn",
                "configuration_source": str(config_source),
                "reset_seed": int(seed),
                "agent_seed": int(agent_seed),
                "device": "cpu",
                "forecast_mode": getattr(native, "forecast_mode", None)
                or (getattr(native, "forecast_settings", {}) or {}).get("mode"),
                "forecast_horizon": int(native.forecast_horizon),
                "episode_horizon": periods,
            },
            "observations": observations,
            # This renderer-compatible state contains only decoded observations.
            "states": states,
            "privileged_queue_auditor_states": privileged_queue_states,
            "steps": steps,
            "rewards": rewards,
            "costs": costs,
            "privileged_physical_states": privileged_physical_states,
        }
        outputs["config"].write_text(config_text, encoding="utf-8")
        outputs["trace"].write_text(_json_text(trace) + "\n", encoding="utf-8")
        outputs["console_log"].write_text("\n\n".join(transcript) + "\n", encoding="utf-8")

        return {
            "output_dir": str(destination),
            "steps_completed": len(steps),
            "artifacts": {
                "step_images": [str(path) for path in outputs["step_images"][: len(states)]],
                "summary_image": str(outputs["summary_image"]),
                "auditor_summary": str(outputs["auditor_summary"]),
                "trace": str(outputs["trace"]),
                "console_log": str(outputs["console_log"]),
                "config": str(outputs["config"]),
            },
        }
    finally:
        env.close()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run an explicit CPU RTN random-agent episode and save debug artifacts."
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory for plots, trace, log, and config copy",
    )
    parser.add_argument("--config-file", help="Optional native RTN JSON config (loaded directly)")
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Environment reset/instance seed (default: 17)",
    )
    parser.add_argument(
        "--agent-seed",
        type=int,
        default=DEFAULT_AGENT_SEED,
        help="Random policy seed (default: 42)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing artifacts with matching names",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    arguments = parser.parse_args(argv)
    try:
        result = run_debug_rtn(
            output_dir=arguments.output_dir,
            config_file=arguments.config_file,
            seed=arguments.seed,
            agent_seed=arguments.agent_seed,
            overwrite=arguments.overwrite,
        )
    except (
        FileExistsError,
        FileNotFoundError,
        IsADirectoryError,
        NotADirectoryError,
        ValueError,
    ) as error:
        parser.exit(2, f"{parser.prog}: error: {error}\n")
    print("\nARTIFACTS\n" + _json_text(result["artifacts"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
