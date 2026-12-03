"""Formal Gymnasium, diagnostics, and Pareto-report contracts."""

from __future__ import annotations

import numpy as np
import pytest
import gymnasium as gym
from gymnasium.utils.env_checker import check_env

from environments.diagnostics import EpisodeDiagnostics, build_pareto_report, pareto_mask
from environments.gymnasium_api import FAMILIES, _forecast_diagnostics, make_gymnasium_env


@pytest.mark.parametrize("family", tuple(FAMILIES))
def test_every_family_passes_formal_gymnasium_checker(family):
    env = make_gymnasium_env(family, difficulty="xxs", seed=7)
    check_env(env, skip_render_check=True)
    observation, info = env.reset(seed=7)
    assert env.observation_space.contains(observation)
    assert info["family"] == family
    action = env.action_space.sample()
    next_observation, reward, terminated, truncated, info = env.step(action)
    assert env.observation_space.contains(next_observation)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert info["penalized_reward"] == pytest.approx(reward - info["cost"])
    assert "violation_rate" in info["diagnostics"]
    assert "violation_magnitude_max" in info["diagnostics"]
    assert "action_saturation_rate" in info["diagnostics"]
    assert "state_staleness_rate" in info["diagnostics"]
    env.close()


def test_episode_diagnostics_exposes_failure_signals():
    metrics = EpisodeDiagnostics()
    metrics.reset(np.array([1.0, 2.0]))
    snapshot = metrics.update(
        reward=3.0,
        cost=2.0,
        observation=np.array([1.0, 2.0]),
        action=np.array([1.0, 0.0]),
        action_low=np.array([-1.0, -1.0]),
        action_high=np.array([1.0, 1.0]),
        forecast=np.array([4.0, 7.0]),
        realization=np.array([5.0, 5.0]),
    )
    assert snapshot["violation_rate"] == 1.0
    assert snapshot["violation_magnitude_mean"] == 2.0
    assert snapshot["state_staleness_rate"] == 1.0
    assert snapshot["action_saturation_rate"] == 0.5
    assert snapshot["forecast_bias"] == pytest.approx(0.5)
    assert snapshot["forecast_mae"] == pytest.approx(1.5)


def test_reward_cost_pareto_report_marks_nondominated_policies():
    assert pareto_mask([10.0, 9.0, 8.0], [5.0, 3.0, 6.0]).tolist() == [True, True, False]
    rows = [
        {"policy": "fast", "episode_reward": 10.0, "episode_cost": 5.0, "violation_rate": 1.0, "violation_magnitude_mean": 5.0, "feasible": False},
        {"policy": "safe", "episode_reward": 9.0, "episode_cost": 3.0, "violation_rate": 0.5, "violation_magnitude_mean": 3.0, "feasible": False},
        {"policy": "dominated", "episode_reward": 8.0, "episode_cost": 6.0, "violation_rate": 1.0, "violation_magnitude_mean": 6.0, "feasible": False},
    ]
    report = {row.policy: row for row in build_pareto_report(rows)}
    assert report["fast"].pareto_optimal
    assert report["safe"].pareto_optimal
    assert not report["dominated"].pareto_optimal


def test_registered_namespace_constructs_environment():
    env = gym.make("SafeOR/GTEP-v0", difficulty="xxs", seed=5)
    observation, info = env.reset(seed=5)
    assert env.observation_space.contains(observation)
    assert info["family"] == "gtep"
    env.close()


@pytest.mark.parametrize("family", tuple(FAMILIES))
def test_every_formal_family_exposes_stochastic_rolling_forecast(family):
    env = make_gymnasium_env(
        family,
        difficulty="s",
        seed=17,
        forecast_mode="unbiased",
        forecast_noise_std=0.5,
    )
    _, info = env.reset(seed=17)
    forecast = np.asarray(info["forecast"], dtype=float)
    assert "forecast_realization" not in info
    assert info["forecast_metrics_available"] is False
    # Tests are privileged evaluators; policies do not receive these targets.
    _, truth = _forecast_diagnostics(env.legacy_env)
    realization = np.asarray(truth, dtype=float)
    error = forecast - realization
    assert forecast.shape == realization.shape
    assert np.any(np.isclose(error, 0.0, atol=1e-6))
    assert np.any(~np.isclose(error, 0.0, atol=1e-6))
    env.close()
