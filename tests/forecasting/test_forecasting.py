"""Information-pattern tests for deterministic and uncertain forecasts."""

import numpy as np
import pytest

from environments.forecasting import ForecastConfig, ForecastModel


@pytest.mark.parametrize("mode", ["deterministic", "unbiased", "biased"])
def test_next_period_is_exact_in_every_forecast_mode(mode):
    model = ForecastModel(
        ForecastConfig(mode=mode, known_steps=1, bias=5.0, noise_std=2.0), seed=4
    )
    prediction = model.forecast([10.0, 20.0, 30.0, 40.0], start=1, horizon=3)
    assert prediction[0] == 20.0


def test_deterministic_forecast_matches_realized_window():
    model = ForecastModel(ForecastConfig(mode="deterministic"), seed=4)
    np.testing.assert_array_equal(
        model.forecast([10.0, 20.0, 30.0], start=0, horizon=3),
        [10.0, 20.0, 30.0],
    )


def test_unbiased_forecast_is_seeded_and_changes_only_unknown_tail():
    config = ForecastConfig(mode="unbiased", known_steps=1, noise_std=3.0)
    first = ForecastModel(config, seed=9).forecast([10.0, 20.0, 30.0], start=0, horizon=3)
    second = ForecastModel(config, seed=9).forecast([10.0, 20.0, 30.0], start=0, horizon=3)
    np.testing.assert_array_equal(first, second)
    assert first[0] == 10.0
    assert not np.array_equal(first[1:], [20.0, 30.0])


def test_biased_forecast_adds_configured_bias_without_modifying_truth():
    realized = np.array([10.0, 20.0, 30.0])
    model = ForecastModel(
        ForecastConfig(mode="biased", known_steps=1, bias=4.0, noise_std=0.0), seed=1
    )
    prediction = model.forecast(realized, start=0, horizon=3)
    np.testing.assert_array_equal(prediction, [10.0, 24.0, 34.0])
    np.testing.assert_array_equal(realized, [10.0, 20.0, 30.0])


def test_issue_time_forecast_reads_are_stable_and_share_prefixes():
    model = ForecastModel(
        ForecastConfig(mode="unbiased", known_steps=1, noise_std=2.0), seed=27
    )
    realized = np.arange(10.0)

    long_first = model.forecast(realized, start=2, horizon=5)
    repeated = model.forecast(realized, start=2, horizon=5)
    short = model.forecast(realized, start=2, horizon=3)
    other_order = ForecastModel(
        ForecastConfig(mode="unbiased", known_steps=1, noise_std=2.0), seed=27
    )
    other_order.forecast(realized, start=0, horizon=4)
    read_after_other_issue = other_order.forecast(realized, start=2, horizon=5)

    np.testing.assert_array_equal(long_first, repeated)
    np.testing.assert_array_equal(long_first[:3], short)
    np.testing.assert_array_equal(long_first, read_after_other_issue)


def test_deterministic_forecast_never_clips_truth():
    model = ForecastModel(
        ForecastConfig(mode="deterministic", known_steps=0, clip_min=0.0), seed=8
    )
    realized = np.array([-3.0, -2.0, 4.0])

    np.testing.assert_array_equal(
        model.forecast(realized, start=0, horizon=3), realized
    )


def test_zero_known_steps_still_keeps_first_stochastic_value_exact():
    model = ForecastModel(
        ForecastConfig(mode="unbiased", known_steps=0, noise_std=1.0, clip_min=0.0),
        seed=6,
    )
    realized = np.array([-2.0, -1.0, 3.0])

    prediction = model.forecast(realized, start=0, horizon=3)

    assert prediction[0] == realized[0]
