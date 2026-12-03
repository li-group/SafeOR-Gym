"""Policy-facing info must not reveal privileged forecast targets or errors."""

import numpy as np
import pytest

from environments.gymnasium_api import FAMILIES, make_gymnasium_env


@pytest.mark.parametrize("family", tuple(FAMILIES))
def test_future_targets_and_error_statistics_stay_out_of_policy_info(family):
    env = make_gymnasium_env(
        family, difficulty="s", seed=17,
        forecast_mode="unbiased", forecast_noise_std=0.5,
    )
    try:
        _, info = env.reset(seed=17)
        for _ in range(2):
            assert "forecast_realization" not in info
            assert info["forecast_metrics_available"] is False
            for metric in ("forecast_bias", "forecast_mae", "forecast_rmse"):
                assert info["diagnostics"][metric] == 0.0
            action = np.asarray(env.action_space.sample(), dtype=env.action_space.dtype)
            _, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        assert "forecast_realization" not in info
        assert info["forecast_metrics_available"] is False
        offline = env.privileged_evaluation_diagnostics()
        assert offline["privileged"] is True
        assert np.isfinite(offline["forecast_mae"])
    finally:
        env.close()
