"""Immutable value types and the minimal forecasting model protocol."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Any, Protocol, runtime_checkable

import numpy as np


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (Integral, np.integer)
    ):
        raise ValueError(f"{name} must be an integer")
    result = int(value)
    if result < 1:
        raise ValueError(f"{name} must be positive")
    return result


def _integer(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (Integral, np.integer)
    ):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _real_array(values: Any, *, name: str, ndim: int) -> np.ndarray:
    try:
        source = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric array") from exc
    if source.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions")
    if (
        not np.issubdtype(source.dtype, np.number)
        or np.issubdtype(source.dtype, np.complexfloating)
        or np.issubdtype(source.dtype, np.bool_)
    ):
        raise ValueError(f"{name} must contain real numeric values")
    try:
        copied = np.array(source, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain real numeric values") from exc
    if not np.isfinite(copied).all():
        raise ValueError(f"{name} must contain only finite values")
    # An immutable bytes buffer prevents callers from re-enabling write access.
    return np.frombuffer(copied.tobytes(), dtype=np.float64).reshape(copied.shape)


def _integer_vector(values: Any, *, name: str) -> np.ndarray:
    try:
        source = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a one-dimensional integer array") from exc
    if source.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if (
        not np.issubdtype(source.dtype, np.number)
        or np.issubdtype(source.dtype, np.complexfloating)
        or np.issubdtype(source.dtype, np.bool_)
    ):
        raise ValueError(f"{name} must contain integer values")
    limits = np.iinfo(np.int64)
    if np.issubdtype(source.dtype, np.integer):
        if np.issubdtype(source.dtype, np.unsignedinteger):
            if np.any(source > limits.max):
                raise ValueError(f"{name} values must fit in signed 64-bit integers")
        copied = source.astype(np.int64)
    else:
        try:
            numeric = np.asarray(source, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must contain integer values") from exc
        if (
            not np.isfinite(numeric).all()
            or not np.equal(numeric, np.floor(numeric)).all()
            or np.any(numeric < -(2**63))
            or np.any(numeric >= 2**63)
        ):
            raise ValueError(f"{name} must contain finite integer values")
        copied = numeric.astype(np.int64)
    return np.frombuffer(copied.tobytes(), dtype=np.int64)


def _channel_names(
    values: tuple[str, ...] | None, channels: int
) -> tuple[str, ...] | None:
    if values is None:
        return None
    if isinstance(values, str):
        raise ValueError("channel_names must be a tuple of names")
    try:
        names = tuple(values)
    except TypeError as exc:
        raise ValueError("channel_names must be a tuple of names") from exc
    if len(names) != channels or any(
        not isinstance(name, str) or not name for name in names
    ):
        raise ValueError("channel_names must contain one non-empty name per channel")
    if len(set(names)) != len(names):
        raise ValueError("channel_names must be unique")
    return names


@dataclass(frozen=True, slots=True)
class ForecastRequest:
    """An observed, time-major history and the forecast window to produce.

    ``horizon`` includes the exact current observation as its first row. Thus
    models predict ``horizon - 1`` future rows. A request always has at least
    one observed time and one channel. ``history_times``, when supplied, must
    have one integer time per history row, end at ``issue_time``, and contain
    no later time.
    """

    history: Any
    issue_time: int
    horizon: int
    history_times: Any | None = None
    channel_names: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        history = _real_array(self.history, name="history", ndim=2)
        if not history.shape[0] or not history.shape[1]:
            raise ValueError("history must contain at least one time and one channel")
        issue_time = _integer(self.issue_time, "issue_time")
        horizon = _positive_int(self.horizon, "horizon")
        times = None
        if self.history_times is not None:
            times = _integer_vector(self.history_times, name="history_times")
            if len(times) != history.shape[0]:
                raise ValueError("history_times must have one entry per history row")
            if np.any(times > issue_time):
                raise ValueError("history_times cannot exceed issue_time")
            if int(times[-1]) != issue_time:
                raise ValueError("the last history_time must equal issue_time")
            if len(times) > 1 and np.any(times[1:] <= times[:-1]):
                raise ValueError("history_times must be strictly increasing")
        names = _channel_names(self.channel_names, history.shape[1])
        object.__setattr__(self, "history", history)
        object.__setattr__(self, "issue_time", issue_time)
        object.__setattr__(self, "horizon", horizon)
        object.__setattr__(self, "history_times", times)
        object.__setattr__(self, "channel_names", names)


@dataclass(frozen=True, slots=True)
class ForecastResult:
    """An immutable current-plus-future forecast and its causal diagnostics."""

    window: Any
    model_name: str
    issue_time: int
    channel_names: tuple[str, ...] | None
    runtime_seconds: float
    backtest_mae: float | None = None
    status: str = "ok"
    model_used: str | None = None
    fallback_reason: str | None = None

    def __post_init__(self) -> None:
        window = _real_array(self.window, name="window", ndim=2)
        if not window.shape[0] or not window.shape[1]:
            raise ValueError("window must contain at least one time and one channel")
        if not isinstance(self.model_name, str) or not self.model_name:
            raise ValueError("model_name must be a non-empty string")
        issue_time = _integer(self.issue_time, "issue_time")
        names = _channel_names(self.channel_names, window.shape[1])
        runtime = float(self.runtime_seconds)
        if not np.isfinite(runtime) or runtime < 0:
            raise ValueError("runtime_seconds must be finite and non-negative")
        mae = self.backtest_mae
        if mae is not None:
            mae = float(mae)
            if not np.isfinite(mae) or mae < 0:
                raise ValueError("backtest_mae must be finite and non-negative")
        if not isinstance(self.status, str) or self.status not in {"ok", "fallback"}:
            raise ValueError("status must be 'ok' or 'fallback'")
        used = self.model_name if self.model_used is None else self.model_used
        if not isinstance(used, str) or not used:
            raise ValueError("model_used must be a non-empty string")
        reason = self.fallback_reason
        if self.status == "fallback" and (not isinstance(reason, str) or not reason):
            raise ValueError("fallback results require a fallback_reason")
        if self.status == "ok" and reason is not None:
            raise ValueError("fallback_reason is only valid when status is 'fallback'")
        object.__setattr__(self, "window", window)
        object.__setattr__(self, "issue_time", issue_time)
        object.__setattr__(self, "channel_names", names)
        object.__setattr__(self, "runtime_seconds", runtime)
        object.__setattr__(self, "backtest_mae", mae)
        object.__setattr__(self, "model_used", used)

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-friendly values without exposing the stored array."""

        return {
            "window": self.window.tolist(),
            "model_name": self.model_name,
            "model_used": self.model_used,
            "status": self.status,
            "fallback_reason": self.fallback_reason,
            "issue_time": self.issue_time,
            "channel_names": (
                None if self.channel_names is None else list(self.channel_names)
            ),
            "runtime_seconds": self.runtime_seconds,
            "backtest_mae": self.backtest_mae,
        }


@runtime_checkable
class ForecastModel(Protocol):
    """A causal forecaster receiving only an observed prefix."""

    def predict(self, history: np.ndarray, future_horizon: int) -> np.ndarray:
        """Return a finite ``(future_horizon, channels)`` future array."""


@dataclass(frozen=True, slots=True)
class _ModelPrediction:
    values: Any
    model_used: str | None = None
    fallback_reason: str | None = None
