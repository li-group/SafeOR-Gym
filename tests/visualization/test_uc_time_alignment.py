"""Timing checks for unit commitment trajectory plots."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from visualization.energy import plot_unit_commitment


def _uc_state(time, dispatch, commitment, demand_forecast):
    return {
        "t": time,
        "p": {4: dispatch},
        "u_seq": {4: [commitment, commitment]},
        "D_forecast": np.asarray(demand_forecast, dtype=float),
    }


def _line(axis, label):
    return next(line for line in axis.lines if line.get_label() == label)


def test_served_period_aligns_post_action_dispatch_and_multibus_demand():
    states = [
        _uc_state(2, 900.0, 0, [[3.0, 7.0], [40.0, 50.0]]),
        _uc_state(5, 11.0, 1, [[4.0, 9.0], [60.0, 70.0]]),
        _uc_state(9, 23.0, 0, [[8.0, 12.0], [90.0, 100.0]]),
    ]
    trace = {"states": states, "actions": [{"power": [1.0]}, {"power": [2.0]}]}

    figure, axis = plot_unit_commitment(trace=trace, timing="served_period")

    np.testing.assert_array_equal(_line(axis, "Served dispatch — generator 4").get_xdata(), [2.0, 5.0])
    np.testing.assert_array_equal(_line(axis, "Served dispatch — generator 4").get_ydata(), [11.0, 23.0])
    np.testing.assert_array_equal(_line(axis, "Demand served").get_xdata(), [2.0, 5.0])
    np.testing.assert_array_equal(_line(axis, "Demand served").get_ydata(), [10.0, 13.0])
    commitment = figure.axes[1].lines[0]
    assert commitment.get_label() == "Served on/off — generator 4"
    np.testing.assert_array_equal(commitment.get_xdata(), [2.0, 5.0])
    np.testing.assert_array_equal(commitment.get_ydata(), [1.0, 0.0])
    plt.close(figure)


def test_default_generic_timing_remains_snapshot_aligned():
    states = [
        _uc_state(2, 900.0, 0, [[3.0, 7.0], [40.0, 50.0]]),
        _uc_state(5, 11.0, 1, [[4.0, 9.0], [60.0, 70.0]]),
        _uc_state(9, 23.0, 0, [[8.0, 12.0], [90.0, 100.0]]),
    ]

    figure, axis = plot_unit_commitment(trace={"states": states, "actions": [{}, {}]})

    np.testing.assert_array_equal(_line(axis, "Dispatch — generator 4").get_xdata(), [2.0, 5.0, 9.0])
    np.testing.assert_array_equal(_line(axis, "Dispatch — generator 4").get_ydata(), [900.0, 11.0, 23.0])
    np.testing.assert_array_equal(_line(axis, "Total demand").get_ydata(), [10.0, 13.0, 20.0])
    plt.close(figure)


def test_native_uc_environment_selects_served_period_automatically():
    native_uc_type = type("UnitCommitmentMasterEnv", (), {})
    native_env = native_uc_type()
    native_env.env_id = "UC-v1"
    states = [
        _uc_state(3, 800.0, 0, [[2.0, 6.0], [20.0, 30.0]]),
        _uc_state(8, 12.0, 1, [[3.0, 8.0], [40.0, 50.0]]),
    ]

    figure, axis = plot_unit_commitment(
        trace={"states": states, "actions": [{"power": [12.0]}]}, env=native_env
    )

    np.testing.assert_array_equal(_line(axis, "Served dispatch — generator 4").get_xdata(), [3.0])
    np.testing.assert_array_equal(_line(axis, "Demand served").get_ydata(), [8.0])
    plt.close(figure)


def test_served_period_single_snapshot_keeps_snapshot_semantics():
    state = {
        "t": 6,
        "p": {2: 17.0},
        "u_seq": {2: [1, 1]},
        "D_forecast": np.array([[5.0, 7.0], [80.0, 90.0]]),
    }

    figure, axis = plot_unit_commitment(state=state, timing="served_period")

    np.testing.assert_array_equal(_line(axis, "Previous dispatch — generator 2").get_xdata(), [6.0])
    np.testing.assert_array_equal(_line(axis, "Current demand forecast").get_ydata(), [12.0])
    assert figure.axes[1].lines[0].get_label() == "Previous on/off — generator 2"
    plt.close(figure)


def test_served_period_action_fallback_aligns_action_with_start_period():
    states = [
        {
            "t": 10,
            "p": {1: np.nan},
            "u_seq": {1: [np.nan]},
            "D_forecast": [[2.0, 5.0], [50.0, 60.0]],
        },
        {
            "t": 14,
            "p": {1: np.nan},
            "u_seq": {1: [np.nan]},
            "D_forecast": [[9.0, 12.0], [70.0, 80.0]],
        },
    ]
    trace = {
        "states": states,
        "actions": [{"power": {1: 16.0}, "on_off": {1: 1.0}}],
    }

    figure, axis = plot_unit_commitment(trace=trace, timing="served_period")

    dispatch = _line(axis, "Action dispatch — generator 1")
    assert dispatch.get_xdata().tolist() == [10.0]
    assert dispatch.get_ydata().tolist() == [16.0]
    assert _line(axis, "Demand served").get_ydata().tolist() == [7.0]
    assert figure.axes[1].lines[0].get_label() == "Action on/off — generator 1"
    assert figure.axes[1].lines[0].get_xdata().tolist() == [10.0]
    plt.close(figure)
