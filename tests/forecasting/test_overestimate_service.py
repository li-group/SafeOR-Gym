"""Unit checks for the simple diagnostic forecaster's information contract."""

from types import SimpleNamespace

import numpy as np
import pytest

from Benchmarks.overestimate_diagnostics import (
    ConstantDemandOverestimator, _audit_constant_profiles,
)
from environments.forecast_tools import ForecastRequest


@pytest.mark.parametrize("family,names,current,direction", [
    ("rtn", ("_forecast_models.product_1", "_utility_forecast_models.utility_1"), (-3., 5.), -1),
    ("stn", ("_forecast_models.product_1", "_utility_forecast_models.utility_1"), (-3., 5.), -1),
    ("unit_commitment", ("forecast_model._shared", "price_forecast_model"), (3., 5.), 1),
    ("asu", ("forecast_models.demand[0]", "forecast_models.price"), (3., 5.), 1),
    ("gasu", ("forecast_models.demand", "forecast_models.price"), (3., 5.), 1),
    ("blending", ("forecast_models.demand.p1", "forecast_models.source.s1"), (3., 5.), 1),
    ("gtep", ("demand.region.r1",), (3.,), 1),
    ("grid_storage", ("demand.bus.1",), (3.,), 1),
    ("supply_chain", ("demand.(1, 0)",), (3.,), 1),
])
def test_future_demand_bias_is_one_physical_unit_and_current_slot_is_exact(
    family, names, current, direction,
):
    history = np.tile(current, (3, 1))
    request = ForecastRequest(history, 2, 4, history_times=[0, 1, 2], channel_names=names)
    service = ConstantDemandOverestimator(family)
    result = service.forecast("overestimate", request)
    np.testing.assert_array_equal(result.window[0], current)
    np.testing.assert_array_equal(result.window[1:, 0], np.full(3, current[0] + direction))
    if len(current) > 1:
        np.testing.assert_array_equal(result.window[:, 1], np.full(4, current[1]))
    np.testing.assert_array_equal(request.history, history)
    assert result.backtest_mae is None
    assert not result.window.flags.writeable


def test_zero_bias_provides_paired_exact_control_and_one_slot_has_no_bias():
    request = ForecastRequest([[2.]], 0, 4, channel_names=("forecast_models.demand",))
    np.testing.assert_array_equal(
        ConstantDemandOverestimator("gasu", 0).forecast("overestimate", request).window,
        [[2.], [2.], [2.], [2.]],
    )
    exact = ForecastRequest([[2.]], 0, 1, channel_names=("forecast_models.demand",))
    np.testing.assert_array_equal(
        ConstantDemandOverestimator("gasu").forecast("overestimate", exact).window, [[2.]],
    )


def test_private_profile_audit_does_not_advance_live_time_and_rejects_nonconstant_truth():
    native = SimpleNamespace(T=12, t=0, window_len=4, regions=["r"],
                             actual_truth=np.ones((12, 1)))
    result = _audit_constant_profiles(native, "gtep", 12)
    assert result["constant_values"] == [1.]
    assert native.t == 0
    native.actual_truth[-1, 0] = 2.
    with pytest.raises(AssertionError):
        _audit_constant_profiles(native, "gtep", 12)
    assert native.t == 0


@pytest.mark.parametrize("bias", [-1., np.nan, np.inf])
def test_invalid_overestimate_bias_is_rejected(bias):
    with pytest.raises(ValueError, match="finite and non-negative"):
        ConstantDemandOverestimator("rtn", bias)

