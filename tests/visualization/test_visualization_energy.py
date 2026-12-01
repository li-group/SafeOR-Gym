"""Focused tests for the solver-free energy renderers."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from visualization.energy import plot_grid, plot_gtep, plot_uc


class TensorLike:
    """Small tensor stand-in exercising the detach/cpu/numpy conversion path."""

    def __init__(self, value):
        self.value = np.asarray(value)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.value


def _gtep_state(t, units, lines, demand):
    return {
        "num_gen": {
            ("solar", "north"): TensorLike(units),
            ("gas", "south"): np.asarray(0),
        },
        "num_tl": {"north_south": lines},
        "Dem": {("north", 0): demand / 2, ("south", 0): demand / 2},
        "t": t,
    }


def test_plot_gtep_accepts_trace_and_returns_figure_and_axes():
    states = [_gtep_state(0, 1, 0, 10), _gtep_state(1, 2, 1, 14)]
    trace = {"states": states, "actions": [{"powflow": {"north_south": 1}}]}

    figure, axis = plot_gtep(trace)

    assert figure is axis.figure
    assert len(axis.lines) >= 2
    assert axis.get_xlabel() == "Time period t"
    assert np.array_equal(axis.lines[0].get_xdata(), np.array([0.0, 1.0]))
    plt.close(figure)


def test_plot_grid_accepts_state_keyword_and_does_not_show(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: (_ for _ in ()).throw(AssertionError("show() called")))
    state = {
        "soc": {1: TensorLike(0.5), 2: np.asarray(0.75)},
        "demand_window": {1: [10.0], 2: [12.0]},
        "tau": TensorLike(0.0),
    }

    figure, axis = plot_grid(state=state)

    assert figure is axis.figure
    assert len(axis.lines) == 2
    assert axis.get_ylim() == (0.0, 1.0)
    plt.close(figure)


def test_plot_uc_reads_native_u_seq_and_dispatch_state():
    state = {
        "u_seq": {0: np.array([1, 1, 0]), 1: np.array([0, 0, 0])},
        "D_forecast": np.array([[100.0], [120.0]]),
        "p": TensorLike([80.0, 0.0]),
    }

    figure, axis = plot_uc(state=state)

    assert figure is axis.figure
    assert len(axis.lines) >= 2
    assert len(figure.axes) == 2  # dispatch axis plus commitment twin axis
    assert figure.axes[1].get_ylim() == (-0.05, 1.05)
    plt.close(figure)

