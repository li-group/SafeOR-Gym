"""Comparison helpers and causal batched input contracts."""
import numpy as np
import pytest
import torch

from Benchmarks.batched_native_diagnostics import assert_equivalent, _reference_trace
from test_batched_native_base import _Toy, _prototype


def test_queue_comparison_ignores_empty_entries_and_aggregates_deliveries():
    assert_equivalent({2: [("p", 1.0), ("p", 2.0)]},
                      {"1": [], "2": [["p", 3.0]], "3": []},
                      path="state.delayed_production_queue")
    with pytest.raises(AssertionError):
        assert_equivalent({2: [("p", 2.0)]}, {2: [("p", 3.0)]},
                          path="state.delayed_production_queue")


def test_dynamic_forecast_override_expires_and_cannot_change_current():
    env = _Toy(_prototype(), num_envs=2)
    env.set_forecast_window([[99.], [5.]])
    torch.testing.assert_close(env.window()[:, 0, 0], torch.tensor([-1., -1.]))
    torch.testing.assert_close(env.window()[:, 1, 0], torch.tensor([5., 5.]))
    env.step(torch.zeros(2, 2))
    torch.testing.assert_close(env.window()[:, 1, 0], torch.tensor([-3., -3.]))


def test_history_has_no_future_realizations_and_external_profiles_are_lane_local():
    env = _Toy(_prototype(), num_envs=2)
    profiles = torch.tensor([[[-1.], [-2.], [-3.]], [[-4.], [-5.], [-6.]]])
    env.set_external_series(profiles)
    history, mask = env.observed_history()
    torch.testing.assert_close(history[:, 1:], torch.zeros(2, 2, 1))
    torch.testing.assert_close(mask, torch.tensor([[True, False, False]]).expand(2, -1))
    env.step(torch.zeros(2, 2))
    torch.testing.assert_close(env.window()[:, 0, 0], torch.tensor([-2., -5.]))
    with pytest.raises(RuntimeError):
        env.set_external_series(profiles)


def test_previous_diagnostics_are_not_mutated_by_later_steps():
    env = _Toy(_prototype())
    _, _, _, _, info = env.step(torch.ones(1, 2))
    old = info["diagnostics"]["cumulative_reward"]
    env.step(torch.ones(1, 2))
    torch.testing.assert_close(old, torch.tensor([2.], dtype=torch.float64))


def test_reference_trace_matches_channels_and_leaves_terminal_zeros():
    reference = {"horizon": 2, "forecast_horizon": 2, "frames": [
        {"t": t, "forecast": [{"channel_names": ["a", "b"], "window": [[t, 2.], [3., 4.]]}]}
        for t in range(2)
    ]}
    trace = _reference_trace(reference, ("b", "a"))
    np.testing.assert_array_equal(trace[0], [[2., 0.], [4., 3.]])
    np.testing.assert_array_equal(trace[2], np.zeros((2, 2)))
