"""Registry and causal request orchestration for shared forecasters."""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

import numpy as np

from .base import ForecastModel, ForecastRequest, ForecastResult, _ModelPrediction
from .models import (
    ARIMAForecaster,
    GaussianForecaster,
    LSTMForecaster,
    PersistenceForecaster,
    SARIMAForecaster,
    SeasonalNaive7Forecaster,
)


_BACKTEST_SAFE_TYPES = (
    ARIMAForecaster,
    GaussianForecaster,
    LSTMForecaster,
    PersistenceForecaster,
    SARIMAForecaster,
    SeasonalNaive7Forecaster,
)


def _default_registry() -> dict[str, ForecastModel]:
    return {
        "gaussian": GaussianForecaster(),
        "persistence": PersistenceForecaster(),
        "seasonal_naive7": SeasonalNaive7Forecaster(),
        "arima": ARIMAForecaster(),
        "sarima": SARIMAForecaster(),
        "lstm": LSTMForecaster(),
    }


class ForecastService:
    """Run a named model using only request history and causal backtests.

    Historical MAE is available only for approved built-in forecasters that
    explicitly opt in with ``causal_backtest = True``. Custom models (even if
    they expose that attribute), external predictors, and explicitly fitted
    LSTMs return ``None``. Backtests use at most the two latest rolling
    origins, each covering up to seven observed targets. Every model call gets
    a copied observed prefix and a requested future length; target values are
    read only by the service after prediction to calculate historical MAE.
    """

    backtest_origin_limit = 2
    backtest_horizon = 7

    def __init__(self, registry: Mapping[str, ForecastModel] | None = None) -> None:
        self._registry: dict[str, ForecastModel] = {}
        for name, model in (_default_registry() if registry is None else registry).items():
            self.register(name, model)

    def available_models(self) -> tuple[str, ...]:
        """Return registered model names in stable sorted order."""

        return tuple(sorted(self._registry))

    def register(self, name: str, model: ForecastModel) -> None:
        """Register or replace a model implementing ``predict(history, H)``."""

        if not isinstance(name, str) or not name.strip():
            raise ValueError("model name must be a non-empty string")
        if not callable(getattr(model, "predict", None)):
            raise TypeError("model must expose predict(history, future_horizon)")
        self._registry[name] = model

    @staticmethod
    def _predict(
        model_name: str,
        model: ForecastModel,
        history: np.ndarray,
        future_horizon: int,
    ) -> _ModelPrediction:
        observed_prefix = np.array(history, dtype=np.float64, copy=True)
        detailed = getattr(model, "predict_with_metadata", None)
        if callable(detailed):
            outcome = detailed(observed_prefix, future_horizon)
            if not isinstance(outcome, _ModelPrediction):
                raise TypeError(
                    "predict_with_metadata must return a forecast-tools model prediction"
                )
        else:
            outcome = _ModelPrediction(model.predict(observed_prefix, future_horizon))

        try:
            original_values = np.asarray(outcome.values, dtype=object)
            raw_forecast = np.asarray(outcome.values)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{model_name} returned non-numeric predictions") from exc
        if any(
            isinstance(value, (bool, np.bool_, complex, np.complexfloating))
            for value in original_values.flat
        ):
            raise ValueError(f"{model_name} must return real numeric predictions")
        if (
            not np.issubdtype(raw_forecast.dtype, np.number)
            or np.issubdtype(raw_forecast.dtype, np.bool_)
            or np.issubdtype(raw_forecast.dtype, np.complexfloating)
        ):
            raise ValueError(f"{model_name} must return real numeric predictions")
        forecast = np.asarray(raw_forecast, dtype=np.float64)
        expected_shape = (future_horizon, history.shape[1])
        if forecast.shape != expected_shape:
            raise ValueError(
                f"{model_name} returned shape {forecast.shape}; expected {expected_shape}"
            )
        if not np.isfinite(forecast).all():
            raise ValueError(f"{model_name} returned non-finite predictions")
        return _ModelPrediction(
            np.array(forecast, copy=True),
            model_used=outcome.model_used or model_name,
            fallback_reason=outcome.fallback_reason,
        )

    def _backtest_mae(
        self, model_name: str, model: ForecastModel, history: np.ndarray
    ) -> float | None:
        if (
            type(model) not in _BACKTEST_SAFE_TYPES
            or getattr(model, "causal_backtest", False) is not True
        ):
            return None
        count = len(history)
        if count < 2:
            return None
        prefix_lengths = (
            max(1, count - 2 * self.backtest_horizon),
            max(1, count - self.backtest_horizon),
        )
        origins = tuple(dict.fromkeys(prefix_lengths))[-self.backtest_origin_limit :]
        absolute_errors: list[np.ndarray] = []
        for prefix_length in origins:
            future_horizon = min(self.backtest_horizon, count - prefix_length)
            if future_horizon <= 0:
                continue
            prefix = history[:prefix_length]
            outcome = self._predict(model_name, model, prefix, future_horizon)
            targets = history[prefix_length : prefix_length + future_horizon]
            absolute_errors.append(np.abs(outcome.values - targets).reshape(-1))
        if not absolute_errors:
            return None
        return float(np.mean(np.concatenate(absolute_errors), dtype=np.float64))

    def forecast(self, model_name: str, request: ForecastRequest) -> ForecastResult:
        """Return an exact-current-plus-future window for one request."""

        if not isinstance(request, ForecastRequest):
            raise TypeError("request must be a ForecastRequest")
        if not isinstance(model_name, str) or model_name not in self._registry:
            available = ", ".join(self.available_models())
            raise ValueError(f"unknown model {model_name!r}; available models: {available}")
        model = self._registry[model_name]
        history = request.history
        future_horizon = request.horizon - 1

        started = time.perf_counter()
        backtest_mae = self._backtest_mae(model_name, model, history)
        # Validation uses unprepared observed prefixes. Preparation happens only
        # after validation so mutable or custom models cannot see fitted state
        # derived from the current request during their historical backtest.
        prepare = getattr(model, "prepare_for", None)
        if future_horizon and callable(prepare):
            prepare(np.array(history, copy=True), future_horizon)
        if future_horizon:
            outcome = self._predict(model_name, model, history, future_horizon)
        else:
            outcome = _ModelPrediction(np.empty((0, history.shape[1])), model_used=model_name)
        window = np.concatenate((history[-1:, :], outcome.values), axis=0)
        runtime = time.perf_counter() - started
        is_fallback = outcome.fallback_reason is not None
        return ForecastResult(
            window=window,
            model_name=model_name,
            issue_time=request.issue_time,
            channel_names=request.channel_names,
            runtime_seconds=runtime,
            backtest_mae=backtest_mae,
            status="fallback" if is_fallback else "ok",
            model_used=outcome.model_used or model_name,
            fallback_reason=outcome.fallback_reason,
        )


__all__ = ["ForecastService"]
