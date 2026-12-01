"""Tests for the common renderer registry and rollout recorder."""

from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from visualization import plot_environment, record_rollout


class _Agent:
    def act(self, _observation):
        return np.array([1.0])


class _Environment:
    T = 2

    def reset(self, seed=None):
        self.t = 0
        self.reward = 0.0
        self.cost = 0.0
        self.state = {"soc": {1: 0.25}, "demand_window": {1: [3.0]}, "t": 0}
        return np.array([0.25]), {"seed": seed}

    def step(self, action):
        self.t += 1
        self.reward = float(action[0] * self.t)
        self.cost = 0.1 * self.t
        self.state = {
            "soc": {1: 0.25 + 0.1 * self.t},
            "demand_window": {1: [3.0 + self.t]},
            "t": self.t,
        }
        observation = np.array([self.state["soc"][1]])
        return observation, self.reward - self.cost, self.t == 2, False, {}


def test_record_rollout_preserves_transition_alignment_and_state_copies():
    trace = record_rollout(_Environment(), _Agent(), periods=3, reset_seed=7)

    assert len(trace["states"]) == 3
    assert len(trace["actions"]) == 2
    assert trace["rewards"] == [1.0, 2.0]
    assert trace["costs"] == pytest.approx([0.1, 0.2])
    assert trace["states"][0]["soc"][1] == 0.25
    assert trace["states"][-1]["soc"][1] == pytest.approx(0.45)


def test_dispatcher_accepts_short_and_full_environment_names():
    state = {"soc": {1: 0.5}, "demand_window": {1: [3.0]}, "t": 0}
    for kind in ("grid", "Grid Integrated Energy Storage (GridStorageEnv)"):
        figure, axis = plot_environment(kind, state)
        assert figure is axis.figure
        plt.close(figure)


def test_dispatcher_rejects_unknown_names():
    with pytest.raises(ValueError, match="Unknown environment kind"):
        plot_environment("not-an-environment", SimpleNamespace())
