"""Shared machinery for separate, native-equivalent Torch batched worlds.

Configuration compilation and policy-view export are host operations. Physical
transitions, episode clocks, forecasts, and diagnostics stay on the chosen
Torch device; this module never steps a legacy environment.
"""
from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import torch

from .penalties import validate_penalty_threshold


def _copy_metadata(values: Mapping[str, Any]) -> dict[str, Any]:
    # EpisodeExogenousData contains an unpickleable MappingProxyType. Its
    # bytes-backed data is immutable and may safely be shared by host views.
    from .exogenous import EpisodeExogenousData
    memo = {id(value): value for value in values.values() if isinstance(value, EpisodeExogenousData)}
    return copy.deepcopy(dict(values), memo)


class BatchedNativeEnv:
    """Base for functional kernels; leading dimension is always batch.

    Transitions replace registered state tensors rather than mutating them
    in place. This keeps previous state/diagnostic references stable and avoids
    cloning every history buffer before each transition.
    """

    family: str
    fully_vectorized = True

    def __init__(
        self, native: Any, num_envs: int = 1, *, device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32, forecast_mode: str = "deterministic",
        forecast_bias: float = 0.0, noise_std: float = 0.0, seed: int = 0,
    ):
        if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs < 1:
            raise ValueError("num_envs must be a positive integer")
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("dtype must be float32 or float64")
        if forecast_mode not in ("deterministic", "unbiased", "biased", "overestimate"):
            raise ValueError("unsupported tensor forecast mode")
        import math
        if not math.isfinite(float(forecast_bias)) or not math.isfinite(float(noise_std)) or noise_std < 0:
            raise ValueError("forecast bias must be finite and noise_std finite/nonnegative")
        self.num_envs, self.device, self.dtype = num_envs, torch.device(device), dtype
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.forecast_mode, self.forecast_bias, self.noise_std = forecast_mode, float(forecast_bias), float(noise_std)
        self.seed = int(seed)
        self.penalty_threshold = validate_penalty_threshold(getattr(native, "penalty_threshold", 0.0))
        # Metadata is used only for compilation or explicit CPU policy export.
        # It is not a live simulator and does not supply reset/step methods.
        self._metadata = SimpleNamespace(**_copy_metadata(vars(native)))
        self.action_space = copy.deepcopy(native.action_space)
        self.observation_space = copy.deepcopy(native.observation_space)
        self.single_action_space, self.single_observation_space = self.action_space, self.observation_space
        self.horizon = int(getattr(native, "T", getattr(native, "time_periods", 0)))
        if self.horizon < 1:
            raise ValueError("native prototype requires a finite positive horizon")
        self.time = torch.zeros(num_envs, device=self.device, dtype=torch.long)
        from .tool_forecasting import public_forecast_request
        evaluator = SimpleNamespace(**vars(native))
        evaluator.t = self.horizon if self.family == "grid_storage" else self.horizon - 1
        evaluator.current_hour = evaluator.current_day = self.horizon - 1
        context = public_forecast_request(evaluator, self.family)
        if context.history.shape[0] != self.horizon:
            raise ValueError("prototype must expose its complete predetermined external series")
        self.channel_names = tuple(context.channel_names or ())
        self.forecast_horizon = int(context.horizon)
        self.truth = self.expand(context.history.copy())
        # Network worlds shorten windows at the episode boundary; other
        # native worlds retain estimated/padded future slots until termination.
        self.pad_forecasts_at_horizon = self.family in ("rtn", "stn", "supply_chain")
        self._state_fields: tuple[str, ...] = ()
        self._forecast_trace = None
        self._override_issue = torch.full((num_envs,), -1, device=self.device, dtype=torch.long)
        self._override_window = torch.zeros((num_envs, self.forecast_horizon, self.truth.shape[-1]), device=self.device, dtype=self.dtype)
        self._compile(native)
        if not self._state_fields:
            raise ValueError("kernel must register its physical state tensors")
        self._initial = {name: getattr(self, name).clone() for name in self._state_fields}
        self._build_noise(self.seed)
        self.cumulative_reward = torch.zeros(num_envs, device=self.device, dtype=torch.float64)
        self.cumulative_cost = torch.zeros_like(self.cumulative_reward)
        self.effective_cumulative_cost = torch.zeros_like(self.cumulative_reward)
        self.violation_count = torch.zeros(num_envs, device=self.device, dtype=torch.long)
        self._last_reward = torch.zeros(num_envs, device=self.device, dtype=dtype)
        self._last_cost = torch.zeros_like(self.cumulative_reward)
        self._active_mask = torch.ones(num_envs, device=self.device, dtype=torch.bool)
        self._operating_metrics = {
            "unmet_demand": torch.zeros_like(self._last_cost),
            "surplus_charge": torch.zeros_like(self._last_cost),
        }

    def tensor(self, value: Any, dtype: torch.dtype | None = None) -> torch.Tensor:
        return torch.as_tensor(value, device=self.device, dtype=dtype or self.dtype)

    def expand(self, value: Any, dtype: torch.dtype | None = None) -> torch.Tensor:
        values = self.tensor(value, dtype)
        return values.unsqueeze(0).expand(self.num_envs, *values.shape).clone()

    def register_state(self, **fields: torch.Tensor) -> None:
        for name, value in fields.items():
            if not isinstance(value, torch.Tensor) or value.device != self.device or value.shape[0] != self.num_envs:
                raise ValueError(f"state {name} must be a device tensor with leading batch dimension")
            if name in self._state_fields:
                raise ValueError(f"duplicate state field {name}")
            setattr(self, name, value)
        self._state_fields += tuple(fields)

    def channel_indices(self, prefix: str) -> list[int]:
        return [index for index, name in enumerate(self.channel_names) if name.startswith(prefix)]

    def threshold(self, magnitude: torch.Tensor) -> torch.Tensor:
        # Native threshold_violation converts magnitudes to float64. Preserve
        # its deadband comparison and high-dynamic-range penalty arithmetic.
        values = magnitude.to(torch.float64)
        return torch.where(values > self.penalty_threshold, values.clamp_min(0), torch.zeros_like(values))

    def current_external(self) -> torch.Tensor:
        batch = torch.arange(self.num_envs, device=self.device)
        return self.truth[batch, self.time.clamp(max=self.horizon - 1)]

    def _build_noise(self, seed: int) -> None:
        shape = (self.num_envs, self.horizon, self.forecast_horizon, self.truth.shape[-1])
        if self.forecast_mode in ("unbiased", "biased"):
            generator = torch.Generator(device=self.device).manual_seed(seed)
            self._noise = torch.randn(shape, device=self.device, dtype=self.dtype, generator=generator) * self.noise_std
            if self.forecast_mode == "biased":
                self._noise += self.forecast_bias
            self._noise[:, :, 0] = 0
        else:
            self._noise = None
        self._demand_bias = torch.zeros(self.truth.shape[-1], device=self.device, dtype=self.dtype)
        if self.forecast_mode == "overestimate":
            for column, name in enumerate(self.channel_names):
                if name.startswith("demand") or (self.family == "unit_commitment" and not name.startswith("production_price")):
                    self._demand_bias[column] = (-1 if self.family in ("rtn", "stn") else 1) * self.forecast_bias

    def set_forecast_trace(self, windows: Any) -> None:
        """Install externally computed policy-visible windows outside stepping.

        The evaluator may use this to replay native stochastic/tool windows.
        Models generating these windows must receive observed history only.
        """
        values = self.tensor(windows)
        shape = (self.num_envs, self.horizon + 1, self.forecast_horizon, self.truth.shape[-1])
        if values.shape == shape[1:]:
            values = values.unsqueeze(0).expand(shape)
        if tuple(values.shape) != shape:
            raise ValueError(f"forecast trace requires shape {shape} or {shape[1:]}")
        torch._assert_async(torch.isfinite(values).all(), "forecast windows must be finite")
        self._forecast_trace = values.clone()

    def set_forecast_window(self, window: Any) -> None:
        """Publish a tool/model's current window without advancing time.

        Learned predictors should consume observed_history(), not private truth.
        This override expires automatically at the next decision time.
        """
        values = self.tensor(window)
        expected = tuple(self._override_window.shape)
        if tuple(values.shape) == expected[1:]:
            values = values.unsqueeze(0).expand(expected)
        if tuple(values.shape) != expected:
            raise ValueError(f"forecast window must have shape {expected} or {expected[1:]}")
        torch._assert_async(torch.isfinite(values).all(), "forecast windows must be finite")
        self._override_window = values.clone()
        self._override_issue = self.time.clone()

    def observed_history(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return fixed-shape, future-masked history and its valid-time mask."""
        times = torch.arange(self.horizon, device=self.device)
        valid = times[None, :] <= self.time[:, None]
        return torch.where(valid[:, :, None], self.truth, torch.zeros_like(self.truth)), valid

    def set_external_series(self, values: Any) -> None:
        """Initialize independent lane profiles; episode truth stays fixed thereafter."""
        tensor = self.tensor(values)
        if tuple(tensor.shape) != tuple(self.truth.shape):
            raise ValueError(f"external series must have shape {tuple(self.truth.shape)}")
        torch._assert_async((self.time == 0).all(), "external series may only be set before stepping")
        torch._assert_async(torch.isfinite(tensor).all(), "external series must be finite")
        self.truth = tensor.clone()
        self._forecast_trace = None
        self._override_issue = torch.full_like(self._override_issue, -1)

    def window(self) -> torch.Tensor:
        return self._window_for_issue(self.time)

    def _window_for_issue(self, issue_time: torch.Tensor) -> torch.Tensor:
        batch = torch.arange(self.num_envs, device=self.device)
        leads = torch.arange(self.forecast_horizon, device=self.device)
        targets = issue_time[:, None] + leads[None, :]
        valid = targets < self.horizon if self.pad_forecasts_at_horizon else (issue_time < self.horizon)[:, None].expand_as(targets)
        if self._forecast_trace is not None:
            values = self._forecast_trace[batch, issue_time.clamp(max=self.horizon)]
        else:
            values = self.truth[batch[:, None], targets.clamp(max=self.horizon - 1)]
            if self._noise is not None:
                values = values + self._noise[batch, issue_time.clamp(max=self.horizon - 1)]
            elif self.forecast_mode == "overestimate":
                values = values + (leads > 0)[None, :, None] * self._demand_bias
        values = torch.where((self._override_issue == issue_time)[:, None, None], self._override_window, values)
        values = torch.where(valid[:, :, None], values, torch.zeros_like(values))
        # Immediate external data is always exact, including supplied tools.
        current_values = self.truth[batch, issue_time.clamp(max=self.horizon - 1)]
        current = torch.where((issue_time < self.horizon)[:, None], current_values, torch.zeros_like(values[:, 0]))
        return torch.cat((current[:, None], values[:, 1:]), dim=1)

    def reset(self, *, seed: int | None = None, mask: Any = None, initial_state: Mapping[str, Any] | None = None):
        selected = torch.ones(self.num_envs, device=self.device, dtype=torch.bool) if mask is None else self.tensor(mask, torch.bool)
        if tuple(selected.shape) != (self.num_envs,):
            raise ValueError("reset mask must have shape (num_envs,)")
        overrides = initial_state or {}
        if set(overrides) - set(self._state_fields):
            raise ValueError("unknown initial state field")
        for name in self._state_fields:
            current = getattr(self, name)
            start = self.tensor(overrides[name], current.dtype) if name in overrides else self._initial[name]
            if tuple(start.shape) != tuple(current.shape):
                raise ValueError(f"initial {name} must have shape {tuple(current.shape)}")
            setattr(self, name, torch.where(selected.reshape(self.num_envs, *([1] * (current.ndim - 1))), start, current))
        self.time = torch.where(selected, 0, self.time)
        self._override_issue = torch.where(selected, -1, self._override_issue)
        for name in ("cumulative_reward", "cumulative_cost", "effective_cumulative_cost", "violation_count", "_last_reward", "_last_cost"):
            value = getattr(self, name)
            setattr(self, name, torch.where(selected, 0, value))
        self._operating_metrics = {
            name: torch.where(selected, 0, value) for name, value in self._operating_metrics.items()
        }
        if seed is not None:
            self.seed = int(seed)
            # Regenerate seeded errors, retaining errors of unreset lanes.
            old_noise = self._noise
            self._build_noise(self.seed)
            if old_noise is not None:
                self._noise = torch.where(selected[:, None, None, None], self._noise, old_noise)
        return self.observe(), self._info()

    def terminal_flags(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.time >= self.horizon, torch.zeros_like(self.time, dtype=torch.bool)

    def step(self, actions: Any):
        action = self.tensor(actions)
        expected = (self.num_envs, *self.action_space.shape)
        if tuple(action.shape) != expected:
            raise ValueError(f"actions must have shape {expected}")
        torch._assert_async(torch.isfinite(action).all(), "actions must be finite")
        term, trunc = self.terminal_flags()
        active = ~(term | trunc)
        self._active_mask = active
        old_time = self.time
        before = {name: getattr(self, name) for name in self._state_fields}
        # Completed lanes still participate in device kernels, but use a safe
        # gather/scatter clock; their state and metrics are restored below.
        self.time = old_time.clamp(max=self.horizon - 1)
        try:
            reward, cost = self._transition(action)
        except Exception:
            for name, value in before.items():
                setattr(self, name, value)
            raise
        finally:
            self.time = old_time
        for name in self._state_fields:
            new = getattr(self, name)
            setattr(self, name, torch.where(active.reshape(self.num_envs, *([1] * (new.ndim - 1))), new, before[name]))
        self._last_reward = torch.where(active, reward.reshape(self.num_envs), 0)
        self._last_cost = torch.where(active, cost.reshape(self.num_envs).to(torch.float64), 0)
        self.time = self.time + active.to(torch.long)
        self.cumulative_reward = self.cumulative_reward + self._last_reward
        self.cumulative_cost = self.cumulative_cost + self._last_cost
        effective = torch.where(self._last_cost > 1e-5, self._last_cost, 0)
        self.effective_cumulative_cost = self.effective_cumulative_cost + effective
        self.violation_count = self.violation_count + (effective > 0).to(torch.long)
        term, trunc = self.terminal_flags()
        return self.observe(), self._last_reward, term, trunc, self._info()

    def _record_operating_metrics(self, **metrics: torch.Tensor) -> None:
        self._operating_metrics.update({
            name: torch.where(self._active_mask, value.to(torch.float64), 0.0)
            for name, value in metrics.items()
        })

    def _info(self) -> dict[str, Any]:
        return {
            "cost": self._last_cost, "penalized_reward": self._last_reward - self._last_cost,
            **self._operating_metrics,
            "diagnostics": {
                "cumulative_reward": self.cumulative_reward,
                "cumulative_cost": self.cumulative_cost,
                "effective_cumulative_cost": self.effective_cumulative_cost,
                "violation_rate": self.violation_count.to(self.dtype) / self.time.clamp_min(1),
            },
        }

    def physical_tensors(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in self._state_fields}

    def _base_policy_view(self, index: int) -> SimpleNamespace:
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < self.num_envs:
            raise IndexError("policy view index is outside the batch")
        values = _copy_metadata(vars(self._metadata))
        # Native spaces are often properties backed by private attributes;
        # namespaces must explicitly expose them to existing policy adapters.
        values.update(action_space=copy.deepcopy(self.action_space), observation_space=copy.deepcopy(self.observation_space))
        return SimpleNamespace(**values)

    def _compile(self, native: Any) -> None:
        raise NotImplementedError

    def _transition(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def observe(self) -> torch.Tensor:
        raise NotImplementedError

    def policy_view(self, index: int = 0) -> SimpleNamespace:
        """Explicit CPU export for existing optimizers, never used by step."""
        raise NotImplementedError

    def close(self) -> None:
        pass


def make_batched_from_native(native: Any, *, family: str | None = None, num_envs: int = 1, forecast_trace: Any = None, preserve_native_forecasts: bool = True, **kwargs) -> BatchedNativeEnv:
    from .gymnasium_api import FAMILIES, _load
    family = family or getattr(native, "family", None)
    if family not in FAMILIES:
        raise ValueError(f"unknown native family {family!r}")
    prototype = getattr(native, "legacy_env", native)
    module = _load(FAMILIES[family][0], "gym_env_batched")
    env = module.BatchedEnv(prototype, num_envs=num_envs, **kwargs)
    if forecast_trace is not None:
        env.set_forecast_trace(forecast_trace)
    elif preserve_native_forecasts and "forecast_mode" not in kwargs:
        from .batched_forecasting import compile_native_forecast_trace
        env.set_forecast_trace(compile_native_forecast_trace(
            prototype, family, horizon=env.horizon, forecast_horizon=env.forecast_horizon, channel_names=env.channel_names,
        ))
    return env


def make_batched_native_env(family: str, *, config_file: str | Path, num_envs: int = 1, seed: int = 0, device="cpu", **kwargs) -> BatchedNativeEnv:
    """Compile a native config once on the host, then retain Torch dynamics."""
    from .gymnasium_api import FAMILIES, _load
    if family not in FAMILIES:
        raise ValueError(f"unknown native family {family!r}")
    directory, class_name, env_id, _ = FAMILIES[family]
    native = getattr(_load(directory), class_name)(env_id, config_file=str(config_file), device="cpu")
    try:
        native.reset(seed=seed)
        return make_batched_from_native(native, family=family, num_envs=num_envs, seed=seed, device=device, **kwargs)
    finally:
        native.close()


__all__ = ["BatchedNativeEnv", "make_batched_from_native", "make_batched_native_env"]
