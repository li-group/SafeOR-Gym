"""Causal forecasting baselines and optional learned/statistical models."""

from __future__ import annotations

from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from threading import Lock
import warnings
from typing import Any

import numpy as np

from .base import _ModelPrediction


_SCENARIOS_MODULE_NAME = "_safeor_forecast_public_train_scenarios"
_SCENARIOS_IMPORT_LOCK = Lock()


@lru_cache(maxsize=1)
def _public_train_scenario_api() -> tuple[Any, Any]:
    """Load the pure scenario generator without initializing the AEC package.

    ``environments.multiagent.__init__`` imports PettingZoo and the legacy
    tools module. Loading this standalone data generator avoids those optional
    dependencies and prevents a cycle when the legacy tool becomes an adapter
    over this forecasting package.
    """

    with _SCENARIOS_IMPORT_LOCK:
        module = sys.modules.get(_SCENARIOS_MODULE_NAME)
        if module is None:
            scenario_path = (
                Path(__file__).resolve().parents[1] / "multiagent" / "scenarios.py"
            )
            spec = spec_from_file_location(_SCENARIOS_MODULE_NAME, scenario_path)
            if spec is None or spec.loader is None:
                raise ImportError(f"could not load public scenarios from {scenario_path}")
            module = module_from_spec(spec)
            sys.modules[_SCENARIOS_MODULE_NAME] = module
            try:
                spec.loader.exec_module(module)
            except BaseException:
                sys.modules.pop(_SCENARIOS_MODULE_NAME, None)
                raise
        return module.generate_scenario, module.split_seed


def _validated_input(history: Any, future_horizon: int) -> tuple[np.ndarray, int]:
    values = np.asarray(history)
    if values.ndim != 2 or not values.shape[0] or not values.shape[1]:
        raise ValueError("history must be a non-empty time-major 2D array")
    if not np.issubdtype(values.dtype, np.number) or np.issubdtype(
        values.dtype, np.complexfloating
    ):
        raise ValueError("history must contain real numeric values")
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("history must contain only finite values")
    if isinstance(future_horizon, (bool, np.bool_)) or not isinstance(
        future_horizon, (int, np.integer)
    ):
        raise ValueError("future_horizon must be an integer")
    horizon = int(future_horizon)
    if horizon < 0:
        raise ValueError("future_horizon must be non-negative")
    return values, horizon


def _repeat_last(history: np.ndarray, horizon: int) -> np.ndarray:
    return np.repeat(history[-1:, :], horizon, axis=0)


def _repeat_mean(history: np.ndarray, horizon: int, window: int = 14) -> np.ndarray:
    average = np.mean(history[-window:, :], axis=0, dtype=np.float64)
    return np.repeat(average[None, :], horizon, axis=0)


class GaussianForecaster:
    """Repeat the channel-wise mean of the latest 14 observed rows."""

    causal_backtest = True

    def predict(self, history: np.ndarray, future_horizon: int) -> np.ndarray:
        values, horizon = _validated_input(history, future_horizon)
        return _repeat_mean(values, horizon)


class PersistenceForecaster:
    """Repeat the last observation at every future step."""

    causal_backtest = True

    def predict(self, history: np.ndarray, future_horizon: int) -> np.ndarray:
        values, horizon = _validated_input(history, future_horizon)
        return _repeat_last(values, horizon)


class SeasonalNaive7Forecaster:
    """Repeat the latest seven observed rows as a weekly seasonal forecast.

    With fewer than seven rows, repeat the last observation and return explicit
    fallback metadata through :meth:`predict_with_metadata`.
    """

    causal_backtest = True

    def predict_with_metadata(
        self, history: np.ndarray, future_horizon: int
    ) -> _ModelPrediction:
        values, horizon = _validated_input(history, future_horizon)
        if len(values) < 7:
            return _ModelPrediction(
                _repeat_last(values, horizon),
                model_used="persistence",
                fallback_reason=(
                    "seasonal_naive7 requires at least 7 observations; "
                    f"received {len(values)}. Used persistence."
                ),
            )
        repeats = (horizon + 6) // 7
        forecast = np.tile(values[-7:, :], (repeats, 1))[:horizon]
        return _ModelPrediction(forecast, model_used="seasonal_naive7")

    def predict(self, history: np.ndarray, future_horizon: int) -> np.ndarray:
        return self.predict_with_metadata(history, future_horizon).values


class ARIMAForecaster:
    """Per-channel ARIMA(1,1,0), with a reported mean fallback for short data.

    Fewer than six observations use the 14-row rolling mean. ``statsmodels`` is
    imported only when a sufficiently long history is actually forecast.
    """

    minimum_observations = 6
    causal_backtest = True

    def predict_with_metadata(
        self, history: np.ndarray, future_horizon: int
    ) -> _ModelPrediction:
        values, horizon = _validated_input(history, future_horizon)
        if len(values) < self.minimum_observations:
            return _ModelPrediction(
                _repeat_mean(values, horizon),
                model_used="gaussian",
                fallback_reason=(
                    f"arima requires at least {self.minimum_observations} observations; "
                    f"received {len(values)}. Used the 14-row rolling mean."
                ),
            )

        try:
            from statsmodels.tsa.arima.model import ARIMA
        except ImportError as exc:
            raise ImportError(
                "ARIMA forecasting requires the optional 'statsmodels' dependency"
            ) from exc

        forecast = np.empty((horizon, values.shape[1]), dtype=np.float64)
        try:
            for channel in range(values.shape[1]):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fitted = ARIMA(values[:, channel], order=(1, 1, 0)).fit()
                forecast[:, channel] = np.asarray(
                    fitted.forecast(steps=horizon), dtype=np.float64
                )
        except Exception as exc:
            return _ModelPrediction(
                _repeat_mean(values, horizon),
                model_used="gaussian",
                fallback_reason=(
                    f"arima fitting failed ({type(exc).__name__}: {exc}); "
                    "used the 14-row rolling mean."
                ),
            )
        return _ModelPrediction(forecast, model_used="arima")

    def predict(self, history: np.ndarray, future_horizon: int) -> np.ndarray:
        return self.predict_with_metadata(history, future_horizon).values


class SARIMAForecaster:
    """Per-channel weekly SARIMA with a reported short-history fallback.

    Histories shorter than 14 rows use the 14-row rolling mean. ``statsmodels``
    remains a lazy optional import.
    """

    minimum_observations = 14
    causal_backtest = True

    def predict_with_metadata(
        self, history: np.ndarray, future_horizon: int
    ) -> _ModelPrediction:
        values, horizon = _validated_input(history, future_horizon)
        if len(values) < self.minimum_observations:
            return _ModelPrediction(
                _repeat_mean(values, horizon),
                model_used="gaussian",
                fallback_reason=(
                    f"sarima requires at least {self.minimum_observations} observations; "
                    f"received {len(values)}. Used the 14-row rolling mean."
                ),
            )

        try:
            from statsmodels.tsa.statespace.sarimax import SARIMAX
        except ImportError as exc:
            raise ImportError(
                "SARIMA forecasting requires the optional 'statsmodels' dependency"
            ) from exc

        forecast = np.empty((horizon, values.shape[1]), dtype=np.float64)
        try:
            for channel in range(values.shape[1]):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fitted = SARIMAX(
                        values[:, channel],
                        order=(1, 0, 0),
                        seasonal_order=(1, 0, 0, 7),
                        enforce_stationarity=False,
                        enforce_invertibility=False,
                    ).fit(disp=False)
                forecast[:, channel] = np.asarray(
                    fitted.forecast(steps=horizon), dtype=np.float64
                )
        except Exception as exc:
            return _ModelPrediction(
                _repeat_mean(values, horizon),
                model_used="gaussian",
                fallback_reason=(
                    f"sarima fitting failed ({type(exc).__name__}: {exc}); "
                    "used the 14-row rolling mean."
                ),
            )
        return _ModelPrediction(forecast, model_used="sarima")

    def predict(self, history: np.ndarray, future_horizon: int) -> np.ndarray:
        return self.predict_with_metadata(history, future_horizon).values


def _small_lstm(torch: Any, *, hidden_size: int = 12) -> Any:
    class SmallLSTM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lstm = torch.nn.LSTM(1, hidden_size, batch_first=True)
            self.head = torch.nn.Linear(hidden_size, 9)

        def forward(self, history: Any) -> Any:
            output, _ = self.lstm(history)
            return self.head(output[:, -1])

    return SmallLSTM()


def _fit_lstm(torch: Any, x: Any, y: Any, *, seed: int, epochs: int) -> Any:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = _small_lstm(torch)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        model.train()
        with torch.enable_grad():
            for _ in range(epochs):
                optimizer.zero_grad(set_to_none=True)
                loss = torch.mean((model(x) - y) ** 2)
                loss.backward()
                optimizer.step()
        model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


@lru_cache(maxsize=1)
def pretrained_lstm() -> Any:
    """Return a cached LSTM trained only on generated public TRAIN scenarios.

    Training is lazy and deterministic. It never reads validation or test
    scenarios. The output predicts nine leads; :class:`LSTMForecaster` uses
    all nine leads per autoregressive block to support any requested horizon.
    """

    try:
        import torch
    except ImportError as exc:  # pragma: no cover - torch is a core dependency
        raise ImportError("the built-in LSTM forecast requires 'torch'") from exc

    generate_scenario, split_seed = _public_train_scenario_api()

    contexts: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    regimes = ("trend", "seasonal", "peak", "mixed")
    for index in range(32):
        scenario = generate_scenario(
            split_seed("train", index),
            routes=1,
            horizon=24,
            regime=regimes[index % len(regimes)],
        )
        values = np.asarray(scenario.series[0], dtype=np.float64)
        for end in (32, 40, 48, 56):
            context = values[end - 32 : end]
            scale = max(float(np.std(context)), 0.1)
            contexts.append(((context - np.mean(context)) / scale).reshape(32, 1))
            targets.append((values[end : end + 9] - np.mean(context)) / scale)

    x = torch.as_tensor(np.asarray(contexts), dtype=torch.float32)
    y = torch.as_tensor(np.asarray(targets), dtype=torch.float32)
    return _fit_lstm(torch, x, y, seed=1729, epochs=25)


def _forecast_with_lstm(
    torch: Any, model: Any, history: np.ndarray, horizon: int
) -> np.ndarray:
    lookback = 32
    forecast = np.empty((horizon, history.shape[1]), dtype=np.float64)
    with torch.inference_mode():
        for channel in range(history.shape[1]):
            context = history[-lookback:, channel].astype(np.float64, copy=True)
            step = 0
            while step < horizon:
                recent = context[-lookback:]
                mean = float(np.mean(recent))
                scale = max(float(np.std(recent)), 0.1)
                normalized = (recent - mean) / scale
                tensor = torch.as_tensor(
                    normalized.reshape(1, lookback, 1), dtype=torch.float32
                )
                raw_leads = model(tensor)[0].detach().cpu().numpy()
                if (
                    not np.issubdtype(raw_leads.dtype, np.number)
                    or np.issubdtype(raw_leads.dtype, np.bool_)
                    or np.issubdtype(raw_leads.dtype, np.complexfloating)
                ):
                    raise ValueError("the LSTM predictor must return real numeric leads")
                leads = raw_leads.astype(np.float64, copy=False)
                if leads.shape != (9,) or not np.isfinite(leads).all():
                    raise ValueError("the LSTM predictor must return nine finite leads")
                block = mean + scale * leads
                used = min(len(block), horizon - step)
                forecast[step : step + used, channel] = block[:used]
                context = np.concatenate((context, block[:used]))
                step += used
    return forecast


class LSTMForecaster:
    """Lazy public-TRAIN LSTM with optional externally trained predictors.

    The default predictor is loaded on demand and uses only public TRAIN
    scenarios. A caller may supply a trained object with ``predict(history,
    future_horizon)`` or a callable with that signature. ``fit`` is explicit
    and trains on the caller's supplied historical values only.

    The built-in model needs 32 context rows; shorter contexts return the
    rolling 14-row mean with explicit fallback metadata. Explicitly fitting a
    local model needs at least 41 rows to produce one nine-lead training pair.
    """

    lookback = 32
    training_leads = 9

    @property
    def causal_backtest(self) -> bool:
        """Only the immutable public-TRAIN predictor opts into backtesting."""

        return self.predictor is None and self._fitted_model is None

    def __init__(self, predictor: Any | None = None) -> None:
        self.predictor = predictor
        self._fitted_model: Any | None = None

    def fit(
        self, training_history: np.ndarray, *, epochs: int = 25, seed: int = 0
    ) -> "LSTMForecaster":
        """Train a small direct LSTM using only the supplied observed history."""

        values, _ = _validated_input(training_history, 0)
        if len(values) < self.lookback + self.training_leads:
            raise ValueError(
                "LSTM fitting requires at least 41 observed rows for one 32-to-9 training pair"
            )
        if isinstance(epochs, (bool, np.bool_)) or not isinstance(
            epochs, (int, np.integer)
        ) or int(epochs) < 1:
            raise ValueError("epochs must be a positive integer")
        if self.predictor is not None:
            raise ValueError("cannot fit while an external predictor is configured")
        try:
            import torch
        except ImportError as exc:  # pragma: no cover - torch is a core dependency
            raise ImportError("LSTM fitting requires 'torch'") from exc

        contexts: list[np.ndarray] = []
        targets: list[np.ndarray] = []
        for channel in range(values.shape[1]):
            series = values[:, channel]
            for end in range(self.lookback, len(values) - self.training_leads + 1):
                context = series[end - self.lookback : end]
                center = float(np.mean(context))
                scale = max(float(np.std(context)), 0.1)
                contexts.append(((context - center) / scale).reshape(self.lookback, 1))
                targets.append((series[end : end + self.training_leads] - center) / scale)
        x = torch.as_tensor(np.asarray(contexts), dtype=torch.float32)
        y = torch.as_tensor(np.asarray(targets), dtype=torch.float32)
        self._fitted_model = _fit_lstm(torch, x, y, seed=int(seed), epochs=int(epochs))
        return self

    def prepare_for(self, history: np.ndarray, future_horizon: int) -> None:
        """Load public-TRAIN weights after validation and before forecasting."""

        if (
            future_horizon > 0
            and self.predictor is None
            and self._fitted_model is None
            and len(history) >= self.lookback
        ):
            pretrained_lstm()

    def predict_with_metadata(
        self, history: np.ndarray, future_horizon: int
    ) -> _ModelPrediction:
        values, horizon = _validated_input(history, future_horizon)
        if len(values) < self.lookback:
            return _ModelPrediction(
                _repeat_mean(values, horizon),
                model_used="gaussian",
                fallback_reason=(
                    f"lstm requires at least {self.lookback} context rows; "
                    f"received {len(values)}. Used the 14-row rolling mean."
                ),
            )
        if self.predictor is not None:
            predictor = self.predictor
            method = getattr(predictor, "predict", None)
            if callable(method):
                forecast = method(values.copy(), horizon)
            elif callable(predictor):
                forecast = predictor(values.copy(), horizon)
            else:
                raise TypeError("LSTM predictor must be callable or expose predict()")
            return _ModelPrediction(forecast, model_used="lstm")

        try:
            import torch
        except ImportError as exc:  # pragma: no cover - torch is a core dependency
            raise ImportError("the built-in LSTM forecast requires 'torch'") from exc
        model = self._fitted_model if self._fitted_model is not None else pretrained_lstm()
        return _ModelPrediction(
            _forecast_with_lstm(torch, model, values, horizon), model_used="lstm"
        )

    def predict(self, history: np.ndarray, future_horizon: int) -> np.ndarray:
        return self.predict_with_metadata(history, future_horizon).values


__all__ = [
    "ARIMAForecaster",
    "GaussianForecaster",
    "LSTMForecaster",
    "PersistenceForecaster",
    "SARIMAForecaster",
    "SeasonalNaive7Forecaster",
    "pretrained_lstm",
]
