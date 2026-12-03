"""Shared causal forecasting service contract tests."""

from __future__ import annotations

import numpy as np
import pytest

from environments.forecast_tools import (
    ForecastRequest,
    ForecastService,
    LSTMForecaster,
    PersistenceForecaster,
)


class _PersistenceRecorder:
    causal_backtest = True

    def __init__(self) -> None:
        self.calls: list[tuple[np.ndarray, int]] = []

    def predict(self, history: np.ndarray, future_horizon: int) -> np.ndarray:
        self.calls.append((history.copy(), future_horizon))
        return np.repeat(history[-1:, :], future_horizon, axis=0)


@pytest.mark.parametrize(
    ("model_name", "expected_status", "expected_model"),
    [
        ("gaussian", "ok", "gaussian"),
        ("persistence", "ok", "persistence"),
        ("seasonal_naive7", "fallback", "persistence"),
        ("arima", "fallback", "gaussian"),
        ("sarima", "fallback", "gaussian"),
        ("lstm", "fallback", "gaussian"),
    ],
)
def test_every_default_model_handles_one_observed_row(
    model_name: str, expected_status: str, expected_model: str
) -> None:
    history = np.array([[2.0, 6.0]])
    request = ForecastRequest(
        history=history,
        issue_time=0,
        horizon=4,
        channel_names=("demand", "price"),
    )

    result = ForecastService().forecast(model_name, request)

    assert result.window.shape == (4, 2)
    np.testing.assert_array_equal(result.window[0], history[-1])
    assert np.isfinite(result.window).all()
    assert result.model_name == model_name
    assert result.model_used == expected_model
    assert result.status == expected_status
    assert (result.fallback_reason is not None) == (expected_status == "fallback")
    assert result.backtest_mae is None


def test_request_copies_and_freezes_numeric_inputs() -> None:
    source_history = np.array([[1.0], [2.0]])
    source_times = np.array([10, 11])
    request = ForecastRequest(
        history=source_history,
        issue_time=11,
        horizon=2,
        history_times=source_times,
        channel_names=("demand",),
    )
    source_history[:] = -5.0
    source_times[:] = -5

    np.testing.assert_array_equal(request.history[:, 0], [1.0, 2.0])
    np.testing.assert_array_equal(request.history_times, [10, 11])
    assert not request.history.flags.writeable
    assert not request.history_times.flags.writeable
    with pytest.raises(ValueError):
        request.history.setflags(write=True)
    with pytest.raises(ValueError):
        request.history_times.setflags(write=True)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"history": [1.0, 2.0]},
        {"history": np.empty((0, 1))},
        {"history": np.empty((2, 0))},
        {"history": [[1.0], [np.nan]]},
        {"history": [[1.0], [np.inf]]},
        {"history": [["1.0"]]},
        {"history": np.array([[1.0 + 2.0j]])},
        {"horizon": 0},
        {"horizon": 1.5},
        {"issue_time": 1.0},
    ],
)
def test_request_rejects_invalid_shapes_values_and_times(kwargs: dict) -> None:
    args = {"history": [[1.0]], "issue_time": 0, "horizon": 1}
    args.update(kwargs)
    with pytest.raises(ValueError):
        ForecastRequest(**args)


@pytest.mark.parametrize(
    ("history_times", "issue_time"),
    [
        ([0, 2], 1),  # a history row is later than the issue time
        ([0, 1], 2),  # last row is not at issue time
        ([0], 1),  # wrong number of timestamps
        ([0.5, 1.0], 1),  # timestamps must be integer-valued
        ([1, 1], 1),  # duplicate times are not a valid sequence
        ([2, 1], 1),  # time must move strictly forward
    ],
)
def test_history_times_are_validated(
    history_times: list[float], issue_time: int
) -> None:
    with pytest.raises(ValueError):
        ForecastRequest(
            history=[[1.0], [2.0]],
            issue_time=issue_time,
            horizon=2,
            history_times=history_times,
        )


@pytest.mark.parametrize(
    "channel_names",
    [("only-one",), ("", "price"), ("same", "same")],
)
def test_channel_names_match_channels_and_are_usable(channel_names: tuple[str, ...]) -> None:
    with pytest.raises(ValueError):
        ForecastRequest(
            history=[[1.0, 2.0]],
            issue_time=0,
            horizon=1,
            channel_names=channel_names,
        )


def test_custom_models_do_not_report_backtest_mae_even_with_opt_in_flag() -> None:
    model = _PersistenceRecorder()
    service = ForecastService({"custom": model})
    history = np.arange(20, dtype=np.float64).reshape(-1, 1)

    result = service.forecast(
        "custom", ForecastRequest(history=history, issue_time=19, horizon=3)
    )

    assert [(len(prefix), horizon) for prefix, horizon in model.calls] == [(20, 2)]
    np.testing.assert_array_equal(result.window[:, 0], [19.0, 19.0, 19.0])
    assert result.backtest_mae is None


def test_builtin_persistence_reports_history_only_rolling_mae() -> None:
    history = np.arange(20, dtype=np.float64).reshape(-1, 1)
    result = ForecastService().forecast(
        "persistence", ForecastRequest(history=history, issue_time=19, horizon=3)
    )

    assert result.backtest_mae == pytest.approx(4.0)


def test_horizon_one_returns_only_the_exact_current_row() -> None:
    model = _PersistenceRecorder()
    service = ForecastService({"custom": model})
    history = np.array([[7.0, 9.0]])

    result = service.forecast(
        "custom", ForecastRequest(history=history, issue_time=12, horizon=1)
    )

    np.testing.assert_array_equal(result.window, history)
    assert result.window.shape == (1, 2)
    assert model.calls == []


def test_result_to_dict_is_json_friendly_and_does_not_expose_window() -> None:
    request = ForecastRequest(
        history=[[1.0], [2.0]],
        issue_time=5,
        horizon=2,
        history_times=[4, 5],
        channel_names=("demand",),
    )
    result = ForecastService().forecast("persistence", request)

    payload = result.to_dict()

    assert payload["window"] == [[2.0], [2.0]]
    assert payload["model_name"] == "persistence"
    assert payload["model_used"] == "persistence"
    assert payload["channel_names"] == ["demand"]
    payload["window"][0][0] = -100.0
    assert result.window[0, 0] == 2.0
    assert not result.window.flags.writeable
    with pytest.raises(ValueError):
        result.window.setflags(write=True)


def test_external_trained_predictor_can_be_registered_for_lstm() -> None:
    class Predictor:
        def __init__(self) -> None:
            self.calls = 0

        def predict(self, history: np.ndarray, future_horizon: int) -> np.ndarray:
            self.calls += 1
            return np.repeat(history[-1:, :], future_horizon, axis=0) + 1.0

    service = ForecastService()
    predictor = Predictor()
    service.register("lstm", LSTMForecaster(predictor=predictor))
    history = np.arange(35, dtype=np.float64).reshape(-1, 1)
    request = ForecastRequest(
        history=history, issue_time=34, horizon=5
    )

    result = service.forecast("lstm", request)

    assert result.window.shape == (5, 1)
    np.testing.assert_array_equal(result.window[:, 0], [34.0, 35.0, 35.0, 35.0, 35.0])
    assert result.status == "ok"
    assert predictor.calls == 1
    assert result.backtest_mae is None


def test_registry_has_shared_default_model_names_and_custom_registration() -> None:
    service = ForecastService()
    assert service.available_models() == (
        "arima",
        "gaussian",
        "lstm",
        "persistence",
        "sarima",
        "seasonal_naive7",
    )
    service.register("custom", _PersistenceRecorder())
    assert "custom" in service.available_models()


def test_ten_slot_request_adapts_to_nine_future_rows() -> None:
    history = np.arange(56 * 3, dtype=np.float64).reshape(56, 3)
    result = ForecastService().forecast(
        "persistence",
        ForecastRequest(history=history, issue_time=55, horizon=10),
    )

    assert result.window.shape == (10, 3)
    assert result.window[1:].T.shape == (3, 9)
    np.testing.assert_array_equal(result.window[0], history[-1])


def test_model_output_shape_is_enforced() -> None:
    class InvalidModel:
        def predict(self, history: np.ndarray, future_horizon: int) -> np.ndarray:
            return np.zeros(future_horizon)

    service = ForecastService({"invalid": InvalidModel()})
    request = ForecastRequest(history=[[1.0]], issue_time=0, horizon=3)

    with pytest.raises(ValueError, match=r"expected \(2, 1\)"):
        service.forecast("invalid", request)


@pytest.mark.parametrize(
    "output",
    [
        np.array([[True], [False]]),
        np.array([[True], [1.0]], dtype=object),
        np.array([[1.0 + 2.0j], [3.0 + 0.0j]]),
    ],
)
def test_model_rejects_boolean_and_complex_predictions(output: np.ndarray) -> None:
    class InvalidTypeModel:
        def predict(self, history: np.ndarray, future_horizon: int) -> np.ndarray:
            return output

    service = ForecastService({"invalid": InvalidTypeModel()})
    request = ForecastRequest(history=[[1.0]], issue_time=0, horizon=3)

    with pytest.raises(ValueError, match="real numeric"):
        service.forecast("invalid", request)


def test_prepare_runs_after_builtin_rolling_validation() -> None:
    model = PersistenceForecaster()
    events: list[str] = []
    prepared = False
    original_predict = model.predict

    def predict(history: np.ndarray, future_horizon: int) -> np.ndarray:
        event = "predict_after_prepare" if prepared else "predict_before_prepare"
        events.append(event)
        return original_predict(history, future_horizon)

    def prepare(history: np.ndarray, future_horizon: int) -> None:
        nonlocal prepared
        events.append("prepare")
        prepared = True

    # Instrument the built-in type to verify history validation precedes the
    # mutable preparation hook without making a custom model eligible for MAE.
    model.predict = predict  # type: ignore[method-assign]
    model.prepare_for = prepare  # type: ignore[attr-defined]
    service = ForecastService({"prepared": model})
    history = np.arange(20, dtype=np.float64).reshape(-1, 1)

    result = service.forecast(
        "prepared", ForecastRequest(history=history, issue_time=19, horizon=2)
    )

    assert result.backtest_mae == pytest.approx(4.0)
    assert events == [
        "predict_before_prepare",
        "predict_before_prepare",
        "prepare",
        "predict_after_prepare",
    ]


def test_default_lstm_has_finite_backtest_mae_on_long_history() -> None:
    times = np.arange(56, dtype=np.float64)
    history = (
        4.0 + 0.02 * times + 0.7 * np.sin(2.0 * np.pi * times / 7.0)
    )[:, None]
    result = ForecastService().forecast(
        "lstm", ForecastRequest(history=history, issue_time=55, horizon=10)
    )

    assert result.window.shape == (10, 1)
    np.testing.assert_array_equal(result.window[0], history[-1])
    assert result.model_used == "lstm"
    assert result.backtest_mae is not None
    assert np.isfinite(result.backtest_mae)


def test_explicitly_fitted_lstm_does_not_report_backtest_mae() -> None:
    model = LSTMForecaster()
    model._fitted_model = object()
    service = ForecastService({"fitted": model})
    history = np.arange(56, dtype=np.float64).reshape(-1, 1)

    result = service.forecast(
        "fitted", ForecastRequest(history=history, issue_time=55, horizon=1)
    )

    assert result.backtest_mae is None


def test_lstm_uses_all_nine_leads_before_requesting_another_block() -> None:
    torch = pytest.importorskip("torch")
    from environments.forecast_tools.models import _forecast_with_lstm

    class NineLeadPredictor:
        def __init__(self) -> None:
            self.inputs: list[np.ndarray] = []

        def __call__(self, context: object) -> object:
            self.inputs.append(context.detach().cpu().numpy().copy())
            return torch.arange(1, 10, dtype=context.dtype).reshape(1, 9)

    predictor = NineLeadPredictor()
    history = np.arange(32, dtype=np.float64).reshape(32, 1)

    forecast = _forecast_with_lstm(torch, predictor, history, 10)

    assert forecast.shape == (10, 1)
    assert len(predictor.inputs) == 2
    assert np.ptp(predictor.inputs[1][0, -9:, 0]) > 0.0
