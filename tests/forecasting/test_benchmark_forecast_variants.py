"""The benchmark varies forecast information without varying the physical episode."""

import numpy as np
import pytest

from environments.forecasting import FORECAST_VARIANT_MODES, ForecastModel
from environments.gymnasium_api import FAMILIES, SafeORGymnasiumEnv
from environments.seeded_env import make_seeded_gymnasium_env
from environments.seeding import SeedPlan


@pytest.mark.parametrize("family", FAMILIES)
def test_medium_variants_share_truth_and_differ_only_in_future_forecasts(family, monkeypatch):
    calls = []
    recording = False
    forecast = ForecastModel.forecast
    reset = SafeORGymnasiumEnv.reset

    def record(model, realized, *, start, horizon):
        window = forecast(model, realized, start=start, horizon=horizon)
        if recording:
            calls.append((model.config, start, np.asarray(realized).copy(), window.copy()))
        return window

    def reset_and_record(env, **kwargs):
        nonlocal recording
        recording = True
        return reset(env, **kwargs)

    monkeypatch.setattr(ForecastModel, "forecast", record)
    monkeypatch.setattr(SafeORGymnasiumEnv, "reset", reset_and_record)
    plan = SeedPlan.from_files(family=family, agent="rl")

    def rollout(variant):
        nonlocal recording
        env = make_seeded_gymnasium_env(
            family, difficulty="m", split="test", seed_plan=plan,
            forecast_mode=FORECAST_VARIANT_MODES[variant],
        )
        try:
            calls.clear()
            observation, _ = env.reset(seed=0)
            trace = []
            action = np.clip(np.zeros_like(env.action_space.low), env.action_space.low,
                             env.action_space.high)
            for _ in range(12):
                _, reward, terminated, truncated, info = env.step(action)
                trace.append((reward, info["cost"], terminated, truncated))
                if terminated or truncated:
                    break
            return observation, list(calls), trace
        finally:
            recording = False
            env.close()

    exact_obs, exact_calls, exact_trace = rollout("deterministic")
    noisy_obs, noisy_calls, noisy_trace = rollout("stochastic")
    replay_obs, replay_calls, replay_trace = rollout("stochastic")

    assert exact_obs.shape == noisy_obs.shape
    assert not np.array_equal(exact_obs, noisy_obs)
    np.testing.assert_array_equal(noisy_obs, replay_obs)
    assert len(exact_trace) == len(noisy_trace) == len(replay_trace) == 12
    np.testing.assert_allclose(exact_trace, noisy_trace)
    np.testing.assert_array_equal(noisy_trace, replay_trace)
    assert len(exact_calls) == len(noisy_calls) == len(replay_calls) > 0
    assert {0, 1} <= {entry[1] for entry in exact_calls}
    for exact_call, noisy_call, replay_call in zip(exact_calls, noisy_calls, replay_calls):
        exact_config, start, truth, exact = exact_call
        noisy_config, noisy_start, noisy_truth, noisy = noisy_call
        assert exact_config.mode == "deterministic"
        assert noisy_config.mode == "unbiased"
        assert noisy_config.known_steps == 1
        assert noisy_config.noise_std > 0
        assert start == noisy_start
        np.testing.assert_array_equal(truth, noisy_truth)
        np.testing.assert_array_equal(exact[0], truth[start])
        np.testing.assert_array_equal(noisy[0], truth[start])
        np.testing.assert_array_equal(noisy, replay_call[-1])
        available = min(len(exact), len(truth) - start)
        np.testing.assert_array_equal(exact[:available], truth[start:start + available])
    assert any(np.any(exact[-1][1:] != noisy[-1][1:])
               for exact, noisy in zip(exact_calls, noisy_calls))
