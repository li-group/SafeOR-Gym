"""The AEC tool menu delegates to the canonical model implementation."""

import numpy as np

from environments.forecast_tools import ForecastRequest, ForecastService
from environments.multiagent.scenarios import HISTORY
from environments.multiagent.tools import LEADS, run_tool


def test_route_major_adapter_matches_shared_service():
    history = np.arange(2 * HISTORY, dtype=float).reshape(2, HISTORY)
    direct = ForecastService().forecast(
        "gaussian", ForecastRequest(history.T, HISTORY - 1, LEADS + 1)
    )
    adapted = run_tool("gaussian", history)
    np.testing.assert_array_equal(
        adapted.forecast, np.maximum(0, direct.window[1:].T).astype(np.float32)
    )
    assert adapted.backtest_mae == direct.backtest_mae
