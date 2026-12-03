"""Persistent rollout records separate volatile timings from numerical replay."""

from copy import deepcopy

import numpy as np

from Benchmarks.run_forecast_tool_diagnostics import run_family


def _numerical_record(record):
    result = deepcopy(record)
    for frame in result["frames"]:
        for tool in frame["tool_results"]:
            tool["result"].pop("runtime_seconds")
    return result


def test_tool_diagnostic_records_are_replayable_without_future_history():
    first = run_family("rtn", difficulty="xxs", seed=7, model="gaussian")
    second = run_family("rtn", difficulty="xxs", seed=7, model="gaussian")
    assert _numerical_record(first) == _numerical_record(second)
    assert len(first["frames"]) == 3
    assert first["cumulative_reward"] == sum(frame["reward"] for frame in first["frames"])
    assert first["cumulative_cost"] == sum(frame["cost"] for frame in first["frames"])
    for frame in first["frames"]:
        history = np.asarray(frame["observed_history"])
        assert len(history) == frame["issue_time"] + 1
        for tool in frame["tool_results"]:
            result = tool["result"]
            assert result["issue_time"] == frame["issue_time"]
            np.testing.assert_array_equal(result["window"][0], history[-1])
