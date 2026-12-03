"""Pure-Torch batched SafeOR environments for accelerator-resident training."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real
from typing import Any, Callable, Mapping, NamedTuple, Optional, Sequence

import torch

from .forecasting import ForecastConfig, TensorForecastModel
from .penalties import validate_penalty_threshold


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a positive integer")
    if isinstance(value, Integral):
        result = int(value)
    else:
        if not math.isfinite(value) or not float(value).is_integer():
            raise ValueError(f"{name} must be a positive integer")
        result = int(value)
    if result < 1:
        raise ValueError(f"{name} must be a positive integer")
    return result


def _nonnegative_finite(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite and nonnegative") from exc
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return result


@dataclass(frozen=True)
class TensorEnvSpec:
    """Dense vector form of a constrained finite-horizon OR environment."""

    family: str
    horizon: int
    forecast_horizon: int
    initial_state: torch.Tensor
    state_low: torch.Tensor
    state_high: torch.Tensor
    action_low: torch.Tensor
    action_high: torch.Tensor
    transition: torch.Tensor
    control: torch.Tensor
    exogenous_effect: torch.Tensor
    service: torch.Tensor
    state_value: torch.Tensor
    action_cost: torch.Tensor
    action_quadratic_cost: torch.Tensor
    exogenous: torch.Tensor

    def __post_init__(self) -> None:
        if not isinstance(self.family, str):
            raise TypeError("family must be a descriptive string")
        object.__setattr__(self, "horizon", _positive_integer(self.horizon, "horizon"))
        object.__setattr__(
            self,
            "forecast_horizon",
            _positive_integer(self.forecast_horizon, "forecast_horizon"),
        )

        tensor_fields = (
            "initial_state",
            "state_low",
            "state_high",
            "action_low",
            "action_high",
            "transition",
            "control",
            "exogenous_effect",
            "service",
            "state_value",
            "action_cost",
            "action_quadratic_cost",
            "exogenous",
        )
        for name in tensor_fields:
            if not isinstance(getattr(self, name), torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor")
            if not getattr(self, name).is_floating_point():
                raise TypeError(f"{name} must use a floating-point dtype")

        if self.initial_state.ndim != 1:
            raise ValueError("initial_state must have shape (state_dim,)")
        if self.action_low.ndim != 1:
            raise ValueError("action_low must have shape (action_dim,)")
        if self.exogenous.ndim != 2:
            raise ValueError("exogenous must have shape (horizon, exogenous_dim)")

        state_dim = self.initial_state.shape[0]
        action_dim = self.action_low.shape[0]
        exogenous_dim = self.exogenous.shape[1]
        expected_shapes = {
            "state_low": (state_dim,),
            "state_high": (state_dim,),
            "action_high": (action_dim,),
            "transition": (state_dim, state_dim),
            "control": (state_dim, action_dim),
            "exogenous_effect": (state_dim, exogenous_dim),
            "service": (exogenous_dim, action_dim),
            "state_value": (state_dim,),
            "action_cost": (action_dim,),
            "action_quadratic_cost": (action_dim,),
            "exogenous": (self.horizon, exogenous_dim),
        }
        for name, expected in expected_shapes.items():
            actual = tuple(getattr(self, name).shape)
            if actual != expected:
                raise ValueError(f"{name} must have shape {expected}, got {actual}")

        if state_dim < 1 or action_dim < 1 or exogenous_dim < 1:
            raise ValueError("state, action, and exogenous dimensions must be positive")
        reference = self.initial_state
        for name in tensor_fields[1:]:
            value = getattr(self, name)
            if value.device != reference.device:
                raise ValueError(f"{name} must be on the same device as initial_state")
            if value.dtype != reference.dtype:
                raise ValueError(f"{name} must have the same dtype as initial_state")
            if torch.isnan(value).any():
                raise ValueError(f"{name} must not contain NaN values")
            if name not in {"state_low", "state_high", "action_low", "action_high"}:
                if not torch.isfinite(value).all():
                    raise ValueError(f"{name} must contain only finite values")
        if torch.isnan(reference).any():
            raise ValueError("initial_state must not contain NaN values")
        if not torch.isfinite(reference).all():
            raise ValueError("initial_state must contain only finite values")
        if torch.any(torch.isposinf(self.state_low)) or torch.any(torch.isneginf(self.state_high)):
            raise ValueError("state bounds may be finite or unbounded outward")
        if torch.any(torch.isposinf(self.action_low)) or torch.any(torch.isneginf(self.action_high)):
            raise ValueError("action bounds may be finite or unbounded outward")
        if torch.any(self.state_low > self.state_high):
            raise ValueError("state_low must not exceed state_high")
        if torch.any(self.action_low > self.action_high):
            raise ValueError("action_low must not exceed action_high")

    def to(
        self,
        device: str | torch.device,
        *,
        dtype: torch.dtype | None = None,
    ) -> "TensorEnvSpec":
        return TensorEnvSpec(
            **{
                name: value.to(device=device, dtype=dtype or value.dtype)
                if isinstance(value, torch.Tensor)
                else value
                for name, value in self.__dict__.items()
            }
        )


class TensorEnvState(NamedTuple):
    physical: torch.Tensor
    time: torch.Tensor
    episode_reward: torch.Tensor
    episode_cost: torch.Tensor  # Raw cumulative penalty cost (after penalty_threshold gating).
    effective_episode_cost: torch.Tensor  # Reporting sum after per-step numerical tolerance.
    violation_count: torch.Tensor
    violation_magnitude: torch.Tensor
    violation_magnitude_max: torch.Tensor
    action_saturation_sum: torch.Tensor
    state_staleness_count: torch.Tensor
    forecast_error_sum: torch.Tensor
    forecast_abs_error_sum: torch.Tensor
    forecast_squared_error_sum: torch.Tensor
    forecast_count: torch.Tensor
    nonfinite_count: torch.Tensor
    terminated: torch.Tensor


class TensorStep(NamedTuple):
    state: TensorEnvState
    observation: torch.Tensor
    reward: torch.Tensor
    cost: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    violation_magnitude: torch.Tensor


def make_tensor_spec(
    config: Mapping[str, Any],
    *,
    dtype: torch.dtype | None = None,
    device: str | torch.device | None = None,
) -> TensorEnvSpec:
    """Build a tensor spec from an explicit model configuration.

    ``config`` must provide every matrix/vector in :class:`TensorEnvSpec`,
    along with ``horizon`` and ``forecast_horizon``. Dimensions are inferred
    from the supplied tensors and cross-validated; no family model is created.
    """

    if not isinstance(config, Mapping):
        raise TypeError(
            "config must be a mapping of explicit model matrices; family names are not models"
        )
    required = (
        "horizon",
        "forecast_horizon",
        "initial_state",
        "state_low",
        "state_high",
        "action_low",
        "action_high",
        "transition",
        "control",
        "exogenous_effect",
        "service",
        "state_value",
        "action_cost",
        "action_quadratic_cost",
        "exogenous",
    )
    missing = [name for name in required if name not in config]
    if missing:
        raise ValueError(f"explicit model config is missing required fields: {missing}")

    tensor_values = [config[name] for name in required if isinstance(config[name], torch.Tensor)]
    nonfloating_tensors = [
        name
        for name in required
        if isinstance(config[name], torch.Tensor) and not config[name].is_floating_point()
    ]
    if nonfloating_tensors:
        raise TypeError(
            f"model tensors must use floating-point dtypes: {nonfloating_tensors}"
        )
    selected_device = torch.device(device) if device is not None else (
        tensor_values[0].device if tensor_values else torch.device("cpu")
    )
    selected_dtype = dtype or next(
        (value.dtype for value in tensor_values if value.dtype.is_floating_point),
        torch.float32,
    )
    if not selected_dtype.is_floating_point:
        raise TypeError("tensor model matrices must use a floating-point dtype")

    tensor_fields = set(required) - {"horizon", "forecast_horizon"}
    values = {
        name: (
            torch.as_tensor(config[name], dtype=selected_dtype, device=selected_device)
            if name in tensor_fields
            else _positive_integer(config[name], name)
        )
        for name in required
    }
    return TensorEnvSpec(
        family=str(config.get("family", "explicit")),
        **values,
    )


class BatchedTensorEnv:
    """Vector-only, batched Torch environment with no CPU hot-path transfers."""

    fully_vectorized = True
    dynamics_version = "explicit-matrix-v1"

    def __init__(
        self,
        spec: TensorEnvSpec,
        *,
        num_envs: int,
        forecast_mode: str = "unbiased",
        forecast_known_steps: int = 1,
        forecast_noise_std: float = 0.05,
        forecast_bias: float = 0.0,
        penalty_threshold: float = 0.0,
        numerical_cost_tolerance: float = 1e-5,
        seed: int = 0,
    ) -> None:
        num_envs = _positive_integer(num_envs, "num_envs")
        self.spec = spec
        self.num_envs = num_envs
        self.device = spec.initial_state.device
        self.dtype = spec.initial_state.dtype
        self.penalty_threshold = validate_penalty_threshold(penalty_threshold)
        self.numerical_cost_tolerance = _nonnegative_finite(
            numerical_cost_tolerance, "numerical_cost_tolerance"
        )
        realized = spec.exogenous.unsqueeze(0).expand(self.num_envs, -1, -1).clone()
        self.forecast_model = TensorForecastModel(
            realized,
            ForecastConfig(
                mode=forecast_mode,
                known_steps=forecast_known_steps,
                noise_std=forecast_noise_std,
                bias=forecast_bias,
                clip_min=None,
            ),
            horizon=spec.forecast_horizon,
            seed=seed,
        )
        self.seed = int(seed)
        self.state: TensorEnvState

    @property
    def observation_dim(self) -> int:
        return int(self.spec.initial_state.numel() + self.spec.forecast_horizon * self.spec.exogenous.shape[-1])

    @property
    def action_dim(self) -> int:
        return int(self.spec.action_low.numel())

    def _observation(self, state: TensorEnvState) -> torch.Tensor:
        forecast = self.forecast_model.forecast(state.time)
        return torch.cat((state.physical, forecast.flatten(start_dim=1)), dim=1)

    def reset(self, *, seed: int | None = None) -> tuple[TensorEnvState, torch.Tensor]:
        actual_seed = self.seed if seed is None else int(seed)
        generator = torch.Generator(device=self.device)
        generator.manual_seed(actual_seed)
        finite_span = torch.zeros_like(self.spec.initial_state)
        finite_bounds = torch.isfinite(self.spec.state_low) & torch.isfinite(self.spec.state_high)
        finite_span[finite_bounds] = (
            self.spec.state_high[finite_bounds] - self.spec.state_low[finite_bounds]
        )
        random_values = torch.rand(
            (self.num_envs, self.spec.initial_state.numel()),
            generator=generator,
            device=self.device,
            dtype=self.dtype,
        )
        jitter = torch.zeros_like(random_values)
        jitter[:, finite_bounds] = (
            random_values[:, finite_bounds] - 0.5
        ) * 0.10 * finite_span[finite_bounds]
        physical = (self.spec.initial_state + jitter).clamp(self.spec.state_low, self.spec.state_high)
        zeros = torch.zeros(self.num_envs, device=self.device, dtype=self.dtype)
        self.state = TensorEnvState(
            physical=physical,
            time=torch.zeros(self.num_envs, device=self.device, dtype=torch.long),
            episode_reward=zeros.clone(),
            episode_cost=zeros.clone(),
            effective_episode_cost=zeros.clone(),
            violation_count=torch.zeros(self.num_envs, device=self.device, dtype=torch.long),
            violation_magnitude=zeros.clone(),
            violation_magnitude_max=zeros.clone(),
            action_saturation_sum=zeros.clone(),
            state_staleness_count=torch.zeros(self.num_envs, device=self.device, dtype=torch.long),
            forecast_error_sum=zeros.clone(),
            forecast_abs_error_sum=zeros.clone(),
            forecast_squared_error_sum=zeros.clone(),
            forecast_count=torch.zeros(self.num_envs, device=self.device, dtype=torch.long),
            nonfinite_count=torch.zeros(self.num_envs, device=self.device, dtype=torch.long),
            terminated=torch.zeros(self.num_envs, device=self.device, dtype=torch.bool),
        )
        self.forecast_model.reset(actual_seed)
        return self.state, self._observation(self.state)

    def step(self, action: torch.Tensor) -> TensorStep:
        action = torch.as_tensor(action, device=self.device, dtype=self.dtype)
        if action.shape != (self.num_envs, self.action_dim):
            raise ValueError(f"action must have shape {(self.num_envs, self.action_dim)}")
        clipped_action = action.clamp(self.spec.action_low, self.spec.action_high)
        action_violation = (action - clipped_action).abs()
        action_violation = torch.where(
            (action_violation > self.penalty_threshold) | ~torch.isfinite(action_violation),
            action_violation,
            torch.zeros_like(action_violation),
        ).sum(dim=1)
        time = self.state.time.clamp(max=self.spec.horizon - 1)
        forecast = self.forecast_model.forecast(time)
        lead = torch.arange(self.spec.forecast_horizon, device=self.device)
        target = (time[:, None] + lead[None, :]).clamp(max=self.spec.horizon - 1)
        batch_index = torch.arange(self.num_envs, device=self.device)[:, None]
        forecast_error = forecast - self.forecast_model.realized[batch_index, target]
        exogenous = self.forecast_model.realized[
            torch.arange(self.num_envs, device=self.device), time
        ]

        raw_next = (
            self.state.physical @ self.spec.transition.T
            + clipped_action @ self.spec.control.T
            + exogenous @ self.spec.exogenous_effect.T
        )
        lower_violation = (self.spec.state_low - raw_next).clamp_min(0.0)
        upper_violation = (raw_next - self.spec.state_high).clamp_min(0.0)
        lower_violation = torch.where(
            (lower_violation > self.penalty_threshold) | ~torch.isfinite(lower_violation),
            lower_violation,
            torch.zeros_like(lower_violation),
        )
        upper_violation = torch.where(
            (upper_violation > self.penalty_threshold) | ~torch.isfinite(upper_violation),
            upper_violation,
            torch.zeros_like(upper_violation),
        )
        delivered = clipped_action @ self.spec.service.T
        unmet = (exogenous - delivered).clamp_min(0.0)
        unmet = torch.where(
            (unmet > self.penalty_threshold) | ~torch.isfinite(unmet),
            unmet,
            torch.zeros_like(unmet),
        )
        violation_magnitude = (
            lower_violation.sum(dim=1)
            + upper_violation.sum(dim=1)
            + unmet.sum(dim=1)
            + action_violation
        )
        physical = raw_next.clamp(self.spec.state_low, self.spec.state_high)
        operating_cost = (
            clipped_action.abs() @ self.spec.action_cost
            + clipped_action.square() @ self.spec.action_quadratic_cost
        )
        reward = physical @ self.spec.state_value - operating_cost
        cost = violation_magnitude
        invalid_cost = (~torch.isfinite(cost)) | (cost < 0)
        report_step = (~invalid_cost) & (cost >= self.numerical_cost_tolerance)
        effective_cost = torch.where(report_step, cost, torch.zeros_like(cost))
        effective_violation = torch.where(
            report_step & torch.isfinite(violation_magnitude) & (violation_magnitude >= 0),
            violation_magnitude,
            torch.zeros_like(violation_magnitude),
        )
        next_time = self.state.time + 1
        terminated = next_time >= self.spec.horizon
        saturated = torch.isclose(clipped_action, self.spec.action_low) | torch.isclose(
            clipped_action, self.spec.action_high
        )
        stale = torch.all(physical == self.state.physical, dim=1)
        nonfinite = (~torch.isfinite(physical)).sum(dim=1)
        nonfinite += (~torch.isfinite(reward)).long() + (~torch.isfinite(cost)).long()
        state = TensorEnvState(
            physical=physical,
            time=next_time,
            episode_reward=self.state.episode_reward + reward,
            episode_cost=self.state.episode_cost + cost,
            effective_episode_cost=self.state.effective_episode_cost + effective_cost,
            violation_count=self.state.violation_count
            + ((effective_violation > 0) | invalid_cost).long(),
            violation_magnitude=self.state.violation_magnitude + effective_violation,
            violation_magnitude_max=torch.maximum(
                self.state.violation_magnitude_max, effective_violation
            ),
            action_saturation_sum=self.state.action_saturation_sum + saturated.float().mean(dim=1),
            state_staleness_count=self.state.state_staleness_count + stale.long(),
            forecast_error_sum=self.state.forecast_error_sum + forecast_error.sum(dim=(1, 2)),
            forecast_abs_error_sum=(
                self.state.forecast_abs_error_sum + forecast_error.abs().sum(dim=(1, 2))
            ),
            forecast_squared_error_sum=(
                self.state.forecast_squared_error_sum + forecast_error.square().sum(dim=(1, 2))
            ),
            forecast_count=(
                self.state.forecast_count
                + torch.full_like(
                    self.state.forecast_count,
                    self.spec.forecast_horizon * self.spec.exogenous.shape[-1],
                )
            ),
            nonfinite_count=self.state.nonfinite_count + nonfinite,
            terminated=terminated,
        )
        self.state = state
        return TensorStep(
            state=state,
            observation=self._observation(state),
            reward=reward,
            cost=cost,
            terminated=terminated,
            truncated=torch.zeros_like(terminated),
            violation_magnitude=violation_magnitude,
        )

    def diagnostics(self) -> dict[str, torch.Tensor]:
        steps = self.state.time.clamp_min(1).to(self.dtype)
        forecast_count = self.state.forecast_count.clamp_min(1).to(self.dtype)
        return {
            "episode_reward": self.state.episode_reward,
            "episode_cost": self.state.effective_episode_cost,
            "effective_episode_cost": self.state.effective_episode_cost,
            "raw_episode_cost": self.state.episode_cost,
            "numerical_cost_tolerance": torch.full_like(
                self.state.effective_episode_cost, self.numerical_cost_tolerance
            ),
            "violation_count": self.state.violation_count,
            "violation_rate": self.state.violation_count.to(self.dtype) / steps,
            "violation_magnitude_mean": self.state.violation_magnitude / steps,
            "violation_magnitude_max": self.state.violation_magnitude_max,
            "feasible": self.state.violation_count == 0,
            "action_saturation_rate": self.state.action_saturation_sum / steps,
            "state_staleness_rate": self.state.state_staleness_count.to(self.dtype) / steps,
            "forecast_bias": self.state.forecast_error_sum / forecast_count,
            "forecast_mae": self.state.forecast_abs_error_sum / forecast_count,
            "forecast_rmse": torch.sqrt(self.state.forecast_squared_error_sum / forecast_count),
            "nonfinite_count": self.state.nonfinite_count,
            "steps": self.state.time,
        }


class TorchVectorEnv:
    """Batch legacy environments whose dynamics execute independently on CPU.

    This compatibility wrapper stacks observations, rewards, costs, and flags
    into the legacy six-item tuple contract. Its dynamics are independent of
    :class:`BatchedTensorEnv`; a one-environment batch does not make the two
    engines equivalent.
    """

    fully_vectorized = False

    def __init__(
        self,
        factories: Sequence[Callable[[], Any]],
        *,
        device: Optional[str | torch.device] = None,
    ) -> None:
        if not factories:
            raise ValueError("at least one environment factory is required")
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.envs = [factory() for factory in factories]
        self.num_envs = len(self.envs)

    def _tensor(self, value: Any, *, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            return value.to(device=self.device, dtype=dtype)
        return torch.as_tensor(value, device=self.device, dtype=dtype)

    def _stack(self, values: Sequence[torch.Tensor], name: str) -> torch.Tensor:
        if not values:
            raise ValueError(f"cannot stack empty {name}")
        expected = values[0].shape
        for index, value in enumerate(values[1:], start=1):
            if value.shape != expected:
                raise ValueError(
                    f"all {name} must have identical shapes; item 0 has {tuple(expected)} "
                    f"but item {index} has {tuple(value.shape)}"
                )
        return torch.stack(values)

    def reset(self, seeds: Optional[Sequence[Optional[int]]] = None):
        if seeds is None:
            seeds = [None] * self.num_envs
        if len(seeds) != self.num_envs:
            raise ValueError("one reset seed is required per environment")
        observations: list[torch.Tensor] = []
        infos = []
        for env, seed in zip(self.envs, seeds):
            result = env.reset(seed=seed)
            observation, info = result if isinstance(result, tuple) else (result, {})
            observations.append(self._tensor(observation, dtype=torch.float32))
            infos.append(info)
        return self._stack(observations, "reset observations"), infos

    def step(self, actions: Any):
        actions = self._tensor(actions)
        if actions.ndim == 0 or actions.shape[0] != self.num_envs:
            raise ValueError("the leading action dimension must equal num_envs")
        action_shape = tuple(actions.shape[1:])
        declared_shapes = []
        for index, env in enumerate(self.envs):
            action_space = getattr(env, "action_space", None)
            if action_space is None:
                action_space = getattr(env, "_action_space", None)
            expected_shape = getattr(action_space, "shape", None)
            if expected_shape is not None:
                expected_shape = tuple(expected_shape)
                declared_shapes.append((index, expected_shape))
                if action_shape != expected_shape:
                    raise ValueError(
                        f"action batch items must have shape {expected_shape} for "
                        f"environment {index}; got {action_shape}"
                    )
        if declared_shapes and any(shape != declared_shapes[0][1] for _, shape in declared_shapes[1:]):
            raise ValueError("all environments in a batch must have identical action shapes")

        observations = []
        rewards = []
        costs = []
        terminated = []
        truncated = []
        infos = []
        for index, env in enumerate(self.envs):
            # Legacy environments may call NumPy on their actions.
            result = env.step(actions[index].detach().cpu())
            observation, returned_reward, term, trunc, info = result
            info = info if isinstance(info, Mapping) else {}
            legacy_reward = getattr(env, "reward", returned_reward)
            if legacy_reward is None:
                legacy_reward = returned_reward
            legacy_cost = getattr(env, "cost", 0.0)
            if legacy_cost is None:
                legacy_cost = 0.0
            cost = info.get("cost", legacy_cost)

            observations.append(self._tensor(observation, dtype=torch.float32))
            rewards.append(self._tensor(legacy_reward, dtype=torch.float32))
            costs.append(self._tensor(cost, dtype=torch.float32))
            terminated.append(self._tensor(term, dtype=torch.bool))
            truncated.append(self._tensor(trunc, dtype=torch.bool))
            infos.append(info)

        return (
            self._stack(observations, "step observations"),
            self._stack(rewards, "rewards"),
            self._stack(costs, "costs"),
            self._stack(terminated, "termination flags"),
            self._stack(truncated, "truncation flags"),
            infos,
        )

    def act(self, agents: Sequence[Any], observations: Any) -> torch.Tensor:
        if len(agents) != self.num_envs:
            raise ValueError("one agent is required per environment")
        actions = []
        for agent, observation in zip(agents, observations):
            if hasattr(agent, "act"):
                actions.append(agent.act(observation))
            elif callable(agent):
                actions.append(agent(observation))
            else:
                raise TypeError("agent must define act(observation) or be callable")
        return self._stack(
            [self._tensor(action) for action in actions], "actions"
        )

    def close(self) -> None:
        for env in self.envs:
            close = getattr(env, "close", None)
            if callable(close):
                close()


def make_tensor_env(
    spec_or_config: TensorEnvSpec | Mapping[str, Any],
    *,
    num_envs: int = 1024,
    device: str | torch.device | None = None,
    seed: int = 0,
    **forecast_kwargs,
) -> BatchedTensorEnv:
    """Create the matrix engine from an explicit spec or model configuration."""

    if isinstance(spec_or_config, TensorEnvSpec):
        spec = spec_or_config
    elif isinstance(spec_or_config, Mapping):
        spec = make_tensor_spec(spec_or_config)
    else:
        raise TypeError(
            "make_tensor_env requires a TensorEnvSpec or explicit matrix config; "
            "family names do not define physical models"
        )
    selected_device = torch.device(device) if device is not None else spec.initial_state.device
    if spec.initial_state.device != selected_device:
        spec = spec.to(selected_device)
    return BatchedTensorEnv(spec, num_envs=num_envs, seed=seed, **forecast_kwargs)


__all__ = [
    "BatchedTensorEnv",
    "TensorEnvSpec",
    "TensorEnvState",
    "TensorStep",
    "TorchVectorEnv",
    "make_tensor_env",
    "make_tensor_spec",
]
