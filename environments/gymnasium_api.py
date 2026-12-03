"""Formal Gymnasium API for every SafeOR-Gym environment."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import copy
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Optional

import gymnasium as gym
import numpy as np

from .config_generators.energy import (
    generate_gtep_config,
    generate_grid_storage_config,
    generate_unit_commitment_config,
)
from .config_generators.network import (
    generate_rtn_config,
    generate_stn_config,
    generate_supply_chain_config,
)
from .diagnostics import EpisodeDiagnostics
from .forecast_tools import ForecastRequest, ForecastService
from .penalties import validate_penalty_threshold
from .tool_forecasting import (
    available_model_names,
    current_issue_time,
    install_tool_forecasts,
    mask_terminal_forecasts,
    public_forecast_request,
    refresh_tool_forecasts,
    restore_native_forecasts,
)


PACKAGE_ROOT = Path(__file__).resolve().parent
ENV_ROOT = PACKAGE_ROOT / "envs"

FAMILIES = {
    "asu": ("Production Scheduling in Air Separation Unit (ASUEnv)", "ASUEnv", "ASU1", "generate_asu_config"),
    "gtep": ("Generation and Transmission Expansion Planning(GTEPEnv)", "Generator_transmission_expansion_env", "Capacity-Expansion", generate_gtep_config),
    "grid_storage": ("Grid Integrated Energy Storage (GridStorageEnv)", "BatteryOperationEnv", "Battery-v0", generate_grid_storage_config),
    "gasu": ("Integrated scheduling and maintenance (SchedMaintEnv)", "GASU", "GASU-v0", "generate_gasu_config"),
    "supply_chain": ("Multi-Echelon Supply Chain (InvMgmtEnv)", "InvMgmtEnv", "SupplyChain-v0", generate_supply_chain_config),
    "blending": ("Multiperiod Blending Problem(BlendingEnv)", "BlendEnv", "Blending-simple", "generate_blending_config"),
    "rtn": ("Resource Task Network", "RTNEnv", "rtn-v0", generate_rtn_config),
    "stn": ("State Task Network", "STNEnv", "stn-v0", generate_stn_config),
    "unit_commitment": ("UnitCommitment", "UnitCommitmentMasterEnv", "UC-v0", generate_unit_commitment_config),
}

GYMNASIUM_IDS = {
    "SafeOR/ASU-v0": "asu",
    "SafeOR/GTEP-v0": "gtep",
    "SafeOR/GridStorage-v0": "grid_storage",
    "SafeOR/GASU-v0": "gasu",
    "SafeOR/SupplyChain-v0": "supply_chain",
    "SafeOR/Blending-v0": "blending",
    "SafeOR/RTN-v0": "rtn",
    "SafeOR/STN-v0": "stn",
    "SafeOR/UnitCommitment-v0": "unit_commitment",
}


@contextmanager
def _environment_path(directory: str):
    path = ENV_ROOT / directory
    old_utils = sys.modules.pop("utils", None)
    sys.path.insert(0, str(path))
    try:
        yield path
    finally:
        if str(path) in sys.path:
            sys.path.remove(str(path))
        sys.modules.pop("utils", None)
        if old_utils is not None:
            sys.modules["utils"] = old_utils


def _load(directory: str, module_name: str = "gym_env") -> Any:
    safe_name = "safeor_formal_" + "_".join(directory.replace("(", "_").replace(")", "_").split())
    safe_name += "_" + module_name
    with _environment_path(directory) as path:
        spec = importlib.util.spec_from_file_location(safe_name, path / f"{module_name}.py")
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {module_name} from {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[safe_name] = module
        spec.loader.exec_module(module)
        return module


def _as_numpy(value: Any, *, dtype: Any | None = None) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def _as_bool(value: Any) -> bool:
    return bool(_as_numpy(value).item())


def _forecast_diagnostics(env: Any) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Read the visible forecast and matching realized targets when available."""

    if hasattr(env, "D_forecast") and hasattr(env, "deterministic_demand"):
        forecast = np.asarray(env.D_forecast, dtype=float)
        start = int(getattr(env, "t", 0))
        actual = getattr(env, "actual_truth", env.deterministic_demand)
        realization = np.asarray(actual[start : start + len(forecast)], dtype=float)
        values = list(forecast[: len(realization)].reshape(-1))
        targets = list(realization.reshape(-1))
        if hasattr(env, "production_price_forecast"):
            prices = np.asarray(env.production_price_forecast, dtype=float)
            price_truth = np.asarray(env.production_price_profile, dtype=float)[start : start + len(prices)]
            values.extend(prices[: len(price_truth)].reshape(-1))
            targets.extend(price_truth.reshape(-1))
        return np.asarray(values), np.asarray(targets)
    if hasattr(env, "demand_forecast") and hasattr(env, "Buses"):
        forecast = np.asarray(env.demand_forecast, dtype=float)
        start = int(getattr(env, "t", 0))
        truth = np.asarray(
            [
                [env.demand.get((bus, start + lead), 0.0) for lead in range(forecast.shape[1])]
                for bus in env.Buses
            ],
            dtype=float,
        )
        return forecast, truth
    state = getattr(env, "state", {})
    if isinstance(state, dict) and "Dem" in state and hasattr(env, "regions"):
        horizon = int(getattr(env, "window_len", 1))
        start = int(getattr(env, "t", 0))
        forecast = np.asarray(
            [[state["Dem"][region, lead] for lead in range(horizon)] for region in env.regions],
            dtype=float,
        )
        truth = np.asarray(
            [
                [env.demand[region].get(str(start + lead + 1), 0.0) for lead in range(horizon)]
                for region in env.regions
            ],
            dtype=float,
        )
        return forecast, truth
    if isinstance(state, dict) and "demand_window" in state and hasattr(env, "demand"):
        forecasts, realizations = [], []
        start = int(getattr(env, "t", 0))
        for key, window in state["demand_window"].items():
            if key not in env.demand:
                continue
            values = np.asarray(window, dtype=float).reshape(-1)
            truth = np.asarray(env.demand[key], dtype=float).reshape(-1)[start : start + len(values)]
            forecasts.extend(values[: len(truth)])
            realizations.extend(truth)
        if forecasts:
            return np.asarray(forecasts), np.asarray(realizations)
    if hasattr(env, "_forecast_cache") and hasattr(env, "products") and hasattr(env, "demand"):
        start = int(getattr(env, "t", 0))
        if start not in env._forecast_cache and hasattr(env, "_compute_padded_future_demand"):
            env._compute_padded_future_demand()
        cache = env._forecast_cache.get(start, {})
        forecast, realization = [], []
        for product in env.products:
            values = np.asarray(cache.get(product, []), dtype=float)
            truth = np.asarray(env.demand.get(product, []), dtype=float)[start : start + len(values)]
            forecast.extend(values[: len(truth)])
            realization.extend(truth)
        if hasattr(env, "_compute_padded_future_utility_prices"):
            env._compute_padded_future_utility_prices()
            price_cache = env._utility_forecast_cache.get(start, {})
            price_truth = env.exogenous_data.oracle_snapshot()["utility_prices"]
            utilities = env.exogenous_series_layout["utility_prices"]
            for column, utility in enumerate(utilities):
                values = np.asarray(price_cache.get(utility, []), dtype=float)
                truth = price_truth[start : start + len(values), column]
                forecast.extend(values[: len(truth)])
                realization.extend(truth)
        if forecast:
            return np.asarray(forecast), np.asarray(realization)
    benchmark = getattr(env, "benchmark_config", {})
    if benchmark and isinstance(state, dict):
        start = int(getattr(env, "current_hour", getattr(env, "current_day", getattr(env, "t", 0))))
        forecast, realization = [], []
        if "electricity_prices" in state and "price_profile" in benchmark:
            values = np.asarray(state["electricity_prices"], dtype=float).reshape(-1)
            profile = getattr(env, "_benchmark_prices", benchmark["price_profile"])
            truth = np.asarray(profile, dtype=float)[start : start + len(values)]
            forecast.extend(values[: len(truth)])
            realization.extend(truth)
        if "electricity_price" in state and "price_profile" in benchmark:
            values = np.asarray(state["electricity_price"], dtype=float).reshape(-1)
            profile = getattr(env, "_episode_price_profile", benchmark["price_profile"])
            truth = np.asarray(profile, dtype=float)[start : start + len(values)]
            forecast.extend(values[: len(truth)])
            realization.extend(truth)
        if "demand" in state and "demand_profile" in benchmark:
            values = np.asarray(state["demand"], dtype=float).reshape(-1)
            raw_profile = getattr(env, "_benchmark_demand", getattr(env, "_episode_demand_profile", benchmark["demand_profile"]))
            if isinstance(raw_profile, dict):
                profile = np.asarray([raw_profile[key] for key in sorted(raw_profile)], dtype=float)
            else:
                profile = np.asarray(raw_profile, dtype=float)
            if profile.ndim == 1:
                truth = profile[start : start + len(values)]
            else:
                horizon = np.asarray(state["demand"]).shape[-1]
                truth = profile[:, start : start + horizon].reshape(-1)
            forecast.extend(values[: len(truth)])
            realization.extend(truth)
        if forecast:
            return np.asarray(forecast), np.asarray(realization)
    if isinstance(state, dict) and "sources_avail" in state and hasattr(env, "tau0"):
        start = int(getattr(env, "t", 0))
        forecast, realization = [], []
        for source in env.sources:
            values = [state["sources_avail"][source][str(index)] for index in range(env.window_len)]
            truth = [env._availability_value("source", source, start + index) if hasattr(env, "_availability_value") else env.tau0[source].get(str(start + index), 0.0) for index in range(env.window_len)]
            forecast.extend(values)
            realization.extend(truth)
        for demand in env.demands:
            values = [state["demands_avail"][demand][str(index)] for index in range(env.window_len)]
            truth = [env._availability_value("demand", demand, start + index) if hasattr(env, "_availability_value") else env.delta0[demand].get(str(start + index), 0.0) for index in range(env.window_len)]
            forecast.extend(values)
            realization.extend(truth)
        return np.asarray(forecast), np.asarray(realization)
    return None, None


class SafeORGymnasiumEnv(gym.Env[np.ndarray, np.ndarray]):
    """Normalize a legacy SafeOR environment to Gymnasium's five-return API.

    Economic reward is returned without subtracting safety cost. Constraint
    cost and all cumulative diagnostics are exposed through ``info``.
    """

    metadata = {"render_modes": ["human"], "render_fps": 1}

    def __init__(
        self,
        legacy_env: gym.Env,
        *,
        family: str,
        render_mode: Optional[str] = None,
        cost_limit: float = 0.0,
        numerical_cost_tolerance: float = 1e-5,
        owned_tempdir: tempfile.TemporaryDirectory | None = None,
        forecast_tool: str | None = None,
        forecast_service: ForecastService | None = None,
    ) -> None:
        if forecast_tool is not None and forecast_service is None:
            raise ValueError("forecast_service is required when forecast_tool is selected")
        self.legacy_env = legacy_env
        self.family = family
        self.render_mode = render_mode
        self.penalty_threshold = validate_penalty_threshold(
            getattr(legacy_env, "penalty_threshold", 0.0)
        )
        self.action_space = legacy_env.action_space
        # This native-only probe establishes shape without calling a selected
        # user forecaster or mutating its learned state before public reset.
        probe_observation, _ = legacy_env.reset(seed=0)
        self.forecast_tool = forecast_tool
        self.forecast_service = forecast_service
        self._tool_forecast_adapters = []
        self._has_reset = False
        self._episode_done = False
        observation_shape = _as_numpy(probe_observation).shape
        # Several legacy environments declared bounds that exclude their own
        # time index or signed demand encoding. The formal interface uses a
        # truthful unbounded vector space; physical bound violations remain
        # explicit safety diagnostics instead of being hidden by clipping.
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=observation_shape,
            dtype=np.float32,
        )
        self._diagnostics = EpisodeDiagnostics(
            cost_limit=cost_limit,
            numerical_cost_tolerance=numerical_cost_tolerance,
        )
        self._pending_forecast = None
        self._pending_realization = None
        self._owned_tempdir = owned_tempdir

    @property
    def unwrapped(self):
        return self

    def forecast_request(self) -> ForecastRequest:
        """Return family-aware causal history for a provider to choose a model.

        The context is independent of a fixed ``forecast_tool`` and includes
        every realized demand/price channel available at the current issue.
        It never includes the full episode arrays or a forecast result.
        """

        if self._episode_done:
            raise RuntimeError(
                "forecast_request() is unavailable after episode termination; reset the environment first"
            )
        if not self._has_reset:
            raise RuntimeError("forecast_request() is available after the first public reset")
        return public_forecast_request(self.legacy_env, self.family)

    def _policy_legacy_info(self, legacy_info: Any, *, terminal: bool) -> dict[str, Any]:
        info = dict(legacy_info or {})
        if self.forecast_tool is None and self.forecast_service is None:
            return info
        # Native info can contain a pre-refresh state snapshot. Rebuild it from
        # the state that is actually returned to the policy.
        info.pop("dict_state", None)
        for key in tuple(info):
            lowered = str(key).lower()
            if any(
                token in lowered
                for token in (
                    "forecast_realization",
                    "forecast_target",
                    "actual_truth",
                    "oracle_snapshot",
                    "evaluator_metric",
                )
            ):
                info.pop(key, None)
        if terminal:
            info.pop("forecast", None)
        state = getattr(self.legacy_env, "state", None)
        if isinstance(state, dict):
            info["dict_state"] = copy.deepcopy(state)
        return info

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.action_space.seed(seed)
        restore_native_forecasts(self.legacy_env)
        self._episode_done = False
        observation, legacy_info = self.legacy_env.reset(seed=seed, options=options)
        if self.forecast_tool is not None:
            self._tool_forecast_adapters = install_tool_forecasts(
                self.legacy_env,
                self.forecast_tool,
                self.forecast_service,
                allowed_issue_time=current_issue_time(self.legacy_env, self.family),
                reset_context=True,
            )
            if not self._tool_forecast_adapters:
                raise ValueError(
                    f"{self.family} has no compatible native forecast models"
                )
            observation = refresh_tool_forecasts(self.legacy_env, self.family)
        observation = _as_numpy(observation, dtype=np.float32)
        self._has_reset = True
        self._diagnostics.reset(observation)
        info = self._policy_legacy_info(legacy_info, terminal=False)
        info.update(
            {
                "family": self.family,
                "cost": 0.0,
                "penalty_threshold": self.penalty_threshold,
                "diagnostics": self._diagnostics.snapshot(),
            }
        )
        forecast, realization = _forecast_diagnostics(self.legacy_env)
        self._pending_forecast = None if forecast is None else np.asarray(forecast).copy()
        self._pending_realization = None if realization is None else np.asarray(realization).copy()
        info.pop("forecast_realization", None)
        info["forecast_metrics_available"] = False
        if forecast is not None:
            info["forecast"] = np.asarray(forecast).copy()
        return observation, info

    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=self.action_space.dtype)
        if action.shape != self.action_space.shape or not np.all(np.isfinite(action)):
            raise ValueError(f"action must be finite with shape {self.action_space.shape}")
        action = np.clip(action, self.action_space.low, self.action_space.high)
        # Native reset/step methods may eagerly forecast every future issue
        # time. Tool adapters are deliberately absent during those methods.
        restore_native_forecasts(self.legacy_env)
        observation, _penalized, terminated, truncated, legacy_info = self.legacy_env.step(action)
        terminated_bool = _as_bool(terminated)
        truncated_bool = _as_bool(truncated)
        terminal = terminated_bool or truncated_bool
        if terminal:
            self._episode_done = True
        if self.forecast_tool is not None:
            if terminal:
                observation = mask_terminal_forecasts(self.legacy_env, self.family)
                self._tool_forecast_adapters = []
            else:
                self._tool_forecast_adapters = install_tool_forecasts(
                    self.legacy_env,
                    self.forecast_tool,
                    self.forecast_service,
                    allowed_issue_time=current_issue_time(self.legacy_env, self.family),
                    reset_context=True,
                )
                if not self._tool_forecast_adapters:
                    raise ValueError(
                        f"{self.family} has no compatible native forecast models"
                    )
                observation = refresh_tool_forecasts(self.legacy_env, self.family)
        elif terminal and self.forecast_service is not None:
            observation = mask_terminal_forecasts(self.legacy_env, self.family)
        observation = _as_numpy(observation, dtype=np.float32)
        reward = float(getattr(self.legacy_env, "reward", _as_numpy(_penalized).item()))
        cost = float(getattr(self.legacy_env, "cost", 0.0))
        forecast, realization = _forecast_diagnostics(self.legacy_env)
        diagnostics = self._diagnostics.update(
            reward=reward,
            cost=cost,
            observation=observation,
            action=action,
            action_low=self.action_space.low,
            action_high=self.action_space.high,
            forecast=self._pending_forecast,
            realization=self._pending_realization,
        )
        # Full-window errors involve unrevealed targets, sometimes even targets
        # beyond the episode. Keep them in the privileged evaluator, never in
        # the policy-facing info (including early-truncation info).
        diagnostics = dict(diagnostics)
        for key in ("forecast_bias", "forecast_mae", "forecast_rmse"):
            diagnostics[key] = 0.0
        if terminated_bool or truncated_bool:
            self._pending_forecast = None
            self._pending_realization = None
        else:
            self._pending_forecast = None if forecast is None else np.asarray(forecast).copy()
            self._pending_realization = None if realization is None else np.asarray(realization).copy()
        info = self._policy_legacy_info(
            legacy_info, terminal=terminated_bool or truncated_bool
        )
        info.pop("forecast_realization", None)
        info.update(
            {
                "family": self.family,
                "cost": cost,
                "penalty_threshold": self.penalty_threshold,
                "penalized_reward": reward - cost,
                "diagnostics": diagnostics,
                "forecast_metrics_available": False,
            }
        )
        if forecast is not None and not (terminated_bool or truncated_bool):
            info["forecast"] = np.asarray(forecast).copy()
        return observation, reward, terminated_bool, truncated_bool, info

    def render(self):
        return self.legacy_env.render()

    def privileged_evaluation_diagnostics(self) -> dict[str, Any]:
        """Offline evaluator metrics, not part of an ordinary policy's input.

        This method can use hidden future targets. Evaluation runners must not
        forward its output or the simulator object to submitted policies.
        Python attribute privacy is not a sandbox for untrusted policy code.
        """
        return {**self._diagnostics.snapshot(), "privileged": True}

    def close(self):
        self.legacy_env.close()
        if self._owned_tempdir is not None:
            self._owned_tempdir.cleanup()
            self._owned_tempdir = None


def _process_generator(directory: str, name: str):
    return getattr(_load(directory, "benchmark"), name)


def make_gymnasium_env(
    family: str,
    *,
    difficulty: str = "s",
    seed: int = 0,
    forecast_mode: str = "unbiased",
    forecast_noise_std: float = 0.05,
    forecast_bias: float = 0.0,
    render_mode: str | None = None,
    cost_limit: float = 0.0,
    penalty_threshold: float | None = None,
    numerical_cost_tolerance: float = 1e-5,
    forecast_tool: str | None = None,
    forecast_service: ForecastService | None = None,
    **kwargs: Any,
) -> SafeORGymnasiumEnv:
    """Construct a generated, consistently forecasted formal environment."""

    family = family.lower()
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}; choose one of {tuple(FAMILIES)}")
    if forecast_tool is not None:
        if forecast_service is None:
            forecast_service = ForecastService()
        available = available_model_names(forecast_service)
        if forecast_tool not in available:
            raise ValueError(
                f"unknown forecast tool model {forecast_tool!r}; "
                f"available models are {available}"
            )
    if penalty_threshold is not None:
        penalty_threshold = validate_penalty_threshold(penalty_threshold)
    numerical_cost_tolerance = EpisodeDiagnostics(
        numerical_cost_tolerance=numerical_cost_tolerance
    ).numerical_cost_tolerance
    directory, class_name, env_id, generator = FAMILIES[family]
    if isinstance(generator, str):
        generator = _process_generator(directory, generator)
        config = generator(
            difficulty,
            seed=seed,
            forecast_mode=forecast_mode,
            noise_std=forecast_noise_std,
            bias=forecast_bias,
        )
    else:
        config = generator(
            difficulty,
            seed=seed,
            forecast_mode=forecast_mode,
            forecast_noise_std=forecast_noise_std,
            forecast_bias=forecast_bias,
        )

    owned = tempfile.TemporaryDirectory(prefix=f"safeor-{family}-")
    path = Path(owned.name) / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    cls = getattr(_load(directory), class_name)
    constructor_kwargs = {"device": "cpu", **kwargs}
    if penalty_threshold is not None:
        constructor_kwargs["penalty_threshold"] = penalty_threshold
    legacy = cls(env_id, config_file=str(path), **constructor_kwargs)
    return SafeORGymnasiumEnv(
        legacy,
        family=family,
        render_mode=render_mode,
        cost_limit=cost_limit,
        numerical_cost_tolerance=numerical_cost_tolerance,
        owned_tempdir=owned,
        forecast_tool=forecast_tool,
        forecast_service=forecast_service,
    )


def _registered_make(*, family: str, **kwargs: Any):
    return make_gymnasium_env(family, **kwargs)


def register_gymnasium_environments() -> None:
    for env_id, family in GYMNASIUM_IDS.items():
        if env_id not in gym.registry:
            gym.register(
                id=env_id,
                entry_point="environments.gymnasium_api:_registered_make",
                kwargs={"family": family},
                max_episode_steps=None,
            )


__all__ = [
    "FAMILIES",
    "GYMNASIUM_IDS",
    "SafeORGymnasiumEnv",
    "make_gymnasium_env",
    "register_gymnasium_environments",
]
