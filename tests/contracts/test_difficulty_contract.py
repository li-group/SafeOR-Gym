"""Cross-environment stress-level contract tests."""

import pytest

from environments.config_generators import DIFFICULTIES, get_difficulty


def test_difficulty_names_and_horizons_are_monotone():
    assert tuple(DIFFICULTIES) == ("xxs", "xs", "s", "m", "l", "xl", "xxl")
    horizons = [spec.episode_horizon for spec in DIFFICULTIES.values()]
    assert horizons == sorted(horizons)


def test_requested_small_information_patterns_are_exact():
    assert (DIFFICULTIES["xxs"].episode_horizon, DIFFICULTIES["xxs"].exact_lookahead) == (3, 3)
    assert (DIFFICULTIES["xs"].episode_horizon, DIFFICULTIES["xs"].exact_lookahead) == (3, 1)
    assert (
        DIFFICULTIES["s"].episode_horizon,
        DIFFICULTIES["s"].exact_lookahead,
        DIFFICULTIES["s"].uncertain_lookahead,
    ) == (5, 1, 1)


def test_unknown_difficulty_has_actionable_error():
    with pytest.raises(ValueError, match="choose one of"):
        get_difficulty("enormous")
