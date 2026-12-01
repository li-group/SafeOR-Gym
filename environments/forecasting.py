"""Seeded deterministic and noisy forecasts shared by all environments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch

from .exogenous import EpisodeExogenousData, episode_rng


FORECAST_MODES = ("deterministic", "unbiased", "biased")
FORECAST_VARIANT_MODES = {"deterministic": "deterministic", "stochastic": "unbiased"}


@dataclass(frozen=True)
class ForecastConfig:
    """Configuration for observations derived from a realized time series.

    ``known_steps`` counts leading values that remain exact. For SafeOR-Gym's
    intended information pattern this is normally one: the next period is
    known and later values are forecasts. ``bias`` and ``noise_std`` may be
    scalars or broadcastable arrays in the same units as the time series.
    Clipping is optional because clipping symmetric zero-mean errors at a
    physical lower bound introduces bias near that bound.
    """

    mode: str = "deterministic"
    known_steps: int = 1
    bias: float = 0.0
    noise_std: float = 0.0
    clip_min: Optional[float] = None

    def __post_init__(self) -> None:
        if self.mode not in FORECAST_MODES:
            raise ValueError(f"forecast mode must be one of {FORECAST_MODES}")
        if self.known_steps < 0:
            raise ValueError("known_steps must be non-negative")
        if self.noise_std < 0:
            raise ValueError("noise_std must be non-negative")


class ForecastModel:
    """Generate reproducible rolling forecasts without changing realizations."""

    def __init__(self, config: ForecastConfig, seed: Optional[int] = None) -> None:
        self.config = config
        self.seed = seed
        self._root_seed: int | None = None
        self._error_cache: dict[tuple[int, int, tuple[int, ...], str], np.ndarray] = {}
        self.reset(seed)

    def reset(self, seed: Optional[int] = None) -> None:
        """Start a fresh forecast-error stream and clear issue-time errors."""

        actual_seed = self.seed if seed is None else seed
        if isinstance(actual_seed, np.random.Generator):
            self._root_seed = int(
                actual_seed.integers(0, np.iinfo(np.int64).max, dtype=np.int64)
            )
        else:
            self._root_seed = None if actual_seed is None else int(actual_seed)
        self._error_cache.clear()

    def forecast(
        self,
        realized: Sequence[float],
        *,
        start: int,
        horizon: int,
    ) -> np.ndarray:
        """Return ``realized[start:start+horizon]`` with eligible errors added."""

        if start < 0 or horizon < 0:
            raise ValueError("start and horizon must be non-negative")
        values = np.asarray(realized, dtype=float)
        if values.ndim == 0:
            values = values.reshape(1)
        window = values[start : start + horizon].copy()
        if window.shape[0] < horizon:
            if window.shape[0] == 0:
                raise IndexError("forecast start is beyond the realized series")
            padding = np.repeat(window[-1:], horizon - window.shape[0], axis=0)
            window = np.concatenate((window, padding), axis=0)

        # The current/next target is always revealed exactly, including when a
        # caller configures known_steps=0. More leading values may also be
        # exact when configured.
        uncertain_start = min(max(1, self.config.known_steps), horizon)
        if self.config.mode != "deterministic" and uncertain_start < horizon:
            uncertain = window[uncertain_start:]
            feature_shape = tuple(window.shape[1:])
            noise_values = []
            for lead in range(uncertain_start, horizon):
                key = (int(start), lead, feature_shape, window.dtype.str)
                if key not in self._error_cache:
                    lead_rng = episode_rng(
                        self._root_seed,
                        f"forecast:issue_time={int(start)}:lead={lead}",
                    )
                    self._error_cache[key] = np.asarray(
                        lead_rng.normal(
                            0.0, self.config.noise_std, size=feature_shape
                        ),
                        dtype=window.dtype,
                    )
                noise_values.append(self._error_cache[key])
            noise = np.stack(noise_values, axis=0)
            if self.config.mode == "biased":
                noise = noise + self.config.bias
            window[uncertain_start:] = uncertain + noise

        if (
            self.config.mode != "deterministic"
            and self.config.clip_min is not None
            and uncertain_start < horizon
        ):
            window[uncertain_start:] = np.maximum(
                window[uncertain_start:], self.config.clip_min
            )
        return window


class TensorForecastModel:
    """Batched rolling forecasts generated and retained on a Torch device.

    ``realized`` has shape ``(batch, time, features)``. Errors are sampled once
    per episode for each issue-time/lead-time pair, making repeated reads of a
    forecast window stable while successive issue times receive new forecasts.
    """

    def __init__(
        self,
        realized: torch.Tensor,
        config: ForecastConfig,
        *,
        horizon: int,
        seed: int = 0,
    ) -> None:
        values = torch.as_tensor(realized)
        if values.ndim == 1:
            values = values[None, :, None]
        elif values.ndim == 2:
            values = values[:, :, None]
        if values.ndim != 3:
            raise ValueError("realized must have shape (batch, time, features)")
        if horizon < 1:
            raise ValueError("horizon must be positive")
        if not values.is_floating_point():
            values = values.float()
        self.realized = values
        self.config = config
        self.horizon = int(horizon)
        self.seed = int(seed)
        self._build_errors(self.seed)

    @property
    def device(self) -> torch.device:
        return self.realized.device

    def _build_errors(self, seed: int) -> None:
        batch, time, features = self.realized.shape
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        shape = (batch, time, self.horizon, features)
        if self.config.mode == "deterministic":
            errors = torch.zeros(shape, device=self.device, dtype=self.realized.dtype)
        else:
            errors = torch.randn(
                shape,
                generator=generator,
                device=self.device,
                dtype=self.realized.dtype,
            ) * float(self.config.noise_std)
            if self.config.mode == "biased":
                errors = errors + float(self.config.bias)
        errors[:, :, : min(max(1, self.config.known_steps), self.horizon)] = 0.0
        self.errors = errors

    def reset(self, seed: int | None = None) -> None:
        self._build_errors(self.seed if seed is None else int(seed))

    def forecast(self, issue_time: int | torch.Tensor) -> torch.Tensor:
        batch, time, features = self.realized.shape
        issue = torch.as_tensor(issue_time, device=self.device, dtype=torch.long)
        if issue.ndim == 0:
            issue = issue.expand(batch)
        if issue.shape != (batch,):
            raise ValueError(f"issue_time must be scalar or shape ({batch},)")
        issue = issue.clamp(0, time - 1)
        lead = torch.arange(self.horizon, device=self.device)
        target = (issue[:, None] + lead[None, :]).clamp(max=time - 1)
        batch_index = torch.arange(batch, device=self.device)[:, None]
        truth = self.realized[batch_index, target]
        error = self.errors[batch_index[:, :1], issue[:, None], lead[None, :]]
        forecast = truth + error
        clip_start = min(max(1, self.config.known_steps), self.horizon)
        if (
            self.config.mode != "deterministic"
            and self.config.clip_min is not None
            and clip_start < self.horizon
        ):
            forecast = forecast.clone()
            forecast[:, clip_start:, :] = forecast[:, clip_start:, :].clamp_min(
                float(self.config.clip_min)
            )
        return forecast


__all__ = [
    "FORECAST_MODES",
    "FORECAST_VARIANT_MODES",
    "EpisodeExogenousData",
    "ForecastConfig",
    "ForecastModel",
    "TensorForecastModel",
    "episode_rng",
]
