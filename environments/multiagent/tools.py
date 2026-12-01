"""Route-major compatibility adapter over the shared forecasting service."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..forecast_tools import ForecastRequest, ForecastService
from ..forecast_tools.models import pretrained_lstm
from .scenarios import HISTORY

TOOL_NAMES = ("gaussian", "arima", "sarima", "lstm")
LEADS = 9


@dataclass(frozen=True)
class ToolResult:
    forecast: np.ndarray
    backtest_mae: float
    runtime_seconds: float


@lru_cache(maxsize=1)
def _service() -> ForecastService:
    return ForecastService()


def run_tool(name: str, history: np.ndarray) -> ToolResult:
    """Forecast nine future leads from the AEC task's observed route history."""
    if name not in TOOL_NAMES:
        raise ValueError(f"unknown forecast tool {name!r}")
    values = np.asarray(history)
    if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] != HISTORY:
        raise ValueError(f"history must have shape (routes, {HISTORY})")
    result = _service().forecast(
        name,
        ForecastRequest(
            history=values.T,
            issue_time=HISTORY - 1,
            horizon=LEADS + 1,
        ),
    )
    return ToolResult(
        forecast=np.maximum(0.0, result.window[1:].T).astype(np.float32),
        backtest_mae=result.backtest_mae,
        runtime_seconds=result.runtime_seconds,
    )


__all__ = ["LEADS", "TOOL_NAMES", "ToolResult", "pretrained_lstm", "run_tool"]
