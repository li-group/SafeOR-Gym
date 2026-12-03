from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pytest

from environments.forecast_tools import ForecastRequest, ForecastService
from environments.forecasting import ForecastConfig
from environments.gymnasium_api import FAMILIES, make_gymnasium_env
from environments.tool_forecasting import ToolForecastAdapter, current_issue_time


TOOL_VALUE = 731.0


class RecordingPredictor:
    def __init__(self, value: float = TOOL_VALUE):
        self.value = float(value)
        self.service = None
        self.calls = []

    def predict(self, history, future_horizon):
        request = self.service.active_request
        copied = np.array(history, dtype=float, copy=True)
        self.calls.append((request, copied, int(future_horizon)))
        return np.full((future_horizon, history.shape[1]), self.value, dtype=float)


class RecordingForecastService(ForecastService):
    def __init__(self, value: float = TOOL_VALUE):
        self.predictor = RecordingPredictor(value)
        self.predictor.service = self
        self.requests = []
        self.active_request = None
        super().__init__({"constant": self.predictor})

    def forecast(self, model_name: str, request: ForecastRequest):
        self.requests.append(request)
        self.active_request = request
        try:
            return super().forecast(model_name, request)
        finally:
            self.active_request = None


def _contains_value(value, target: float) -> bool:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    if isinstance(value, Mapping):
        return any(_contains_value(item, target) for item in value.values())
    if isinstance(value, (tuple, list)):
        return any(_contains_value(item, target) for item in value)
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return False
    return bool(np.any(np.isclose(array, target)))


def _truth_snapshot(env, family):
    legacy = env.legacy_env
    names = (
        "actual_truth",
        "deterministic_demand",
        "production_price_profile",
        "_episode_demand_profile",
        "_episode_price_profile",
        "_benchmark_prices",
        "_benchmark_demand",
        "_episode_supply_profiles",
        "_episode_demand_profiles",
        "tau0",
        "delta0",
    )
    snapshot = {name: getattr(legacy, name) for name in names if hasattr(legacy, name)}
    if family in {"supply_chain", "rtn", "stn"} and hasattr(legacy, "demand"):
        snapshot["demand"] = legacy.demand
    exogenous = getattr(legacy, "exogenous_data", None)
    if exogenous is not None and hasattr(exogenous, "series"):
        snapshot["exogenous_series"] = exogenous.series
    return snapshot


def _assert_tree_equal(left, right):
    if hasattr(left, "detach"):
        left = left.detach().cpu().numpy()
    if hasattr(right, "detach"):
        right = right.detach().cpu().numpy()
    if isinstance(left, Mapping):
        assert isinstance(right, Mapping)
        assert set(left) == set(right)
        for key in left:
            _assert_tree_equal(left[key], right[key])
        return
    if isinstance(left, (tuple, list)):
        assert isinstance(right, type(left))
        assert len(left) == len(right)
        for left_item, right_item in zip(left, right):
            _assert_tree_equal(left_item, right_item)
        return
    try:
        left_array = np.asarray(left)
        right_array = np.asarray(right)
    except (TypeError, ValueError):
        assert left == right
        return
    if left_array.dtype.kind in "biufc" and right_array.dtype.kind in "biufc":
        np.testing.assert_array_equal(left_array, right_array)
    else:
        assert left == right


def _matrix(values):
    result = np.asarray(values, dtype=float)
    if result.ndim == 0:
        result = result.reshape(1, 1)
    elif result.ndim == 1:
        result = result[:, None]
    return result.reshape(result.shape[0], -1)


def _expected_provider_history(env, family: str, issue_time: int):
    legacy = env.legacy_env
    profiles = []

    def add(name, values, explicit_names=None):
        if values is not None:
            profiles.append((name, values, explicit_names))

    def add_mapping(prefix, values):
        if isinstance(values, Mapping):
            for key, series in values.items():
                add(f"{prefix}.{key}", series)
        elif values is not None:
            add(prefix, values)

    if family == "gtep":
        names = tuple(str(value) for value in legacy.regions)
        add("demand", legacy.actual_truth, tuple(f"demand.region.{v}" for v in names))
    elif family == "grid_storage":
        names = tuple(str(value) for value in legacy.Buses)
        add("demand", legacy.actual_truth, tuple(f"demand.bus.{v}" for v in names))
    elif family == "gasu":
        add("demand", legacy._episode_demand_profile)
        add("price", legacy._episode_price_profile)
    elif family == "supply_chain":
        add_mapping("demand", legacy.demand)
    elif family == "blending":
        add_mapping("source", legacy._episode_supply_profiles)
        add_mapping("demand", legacy._episode_demand_profiles)
    elif family == "asu":
        add("price", legacy._benchmark_prices)
        add_mapping("demand", legacy._benchmark_demand)
    elif family in {"rtn", "stn"}:
        add_mapping("demand", legacy.demand)
        utilities = legacy.exogenous_data.series["utility_prices"]
        utility_names = tuple(legacy.exogenous_series_layout["utility_prices"])
        add(
            "utility_prices",
            utilities,
            tuple(f"utility_price.{name}" for name in utility_names),
        )
    elif family == "unit_commitment":
        actual = getattr(legacy, "actual_truth", legacy.deterministic_demand)
        add("demand", actual)
        add("production_price", getattr(legacy, "production_price_profile", None))

    matrices, channel_names = [], []
    for name, values, supplied_names in profiles:
        try:
            values = _matrix(values)
        except (TypeError, ValueError):
            continue
        if values.shape[0] <= issue_time:
            continue
        matrices.append(values[: issue_time + 1])
        if supplied_names is not None and len(supplied_names) == values.shape[1]:
            channel_names.extend(supplied_names)
        elif values.shape[1] == 1:
            channel_names.append(name)
        else:
            channel_names.extend(f"{name}[{column}]" for column in range(values.shape[1]))
    assert matrices, f"no test history extracted for {family}"
    rows = min(len(values) for values in matrices)
    return tuple(channel_names), np.concatenate([values[-rows:] for values in matrices], axis=1)


def _assert_request_is_causal(request):
    assert request.history.ndim == 2
    assert request.history.shape[1] == len(request.channel_names)
    assert request.horizon >= 1
    assert request.history_times[-1] == request.issue_time
    assert len(request.history_times) <= request.issue_time + 1
    assert max(request.history_times) == request.issue_time


def _assert_policy_info_is_current(info, env, *, terminal: bool):
    assert "forecast_realization" not in info
    assert "actual_truth" not in info
    assert info["forecast_metrics_available"] is False
    if terminal:
        assert "forecast" not in info
    else:
        assert "forecast" in info
    if "dict_state" in info:
        _assert_tree_equal(info["dict_state"], env.legacy_env.state)


@pytest.mark.parametrize("family", tuple(FAMILIES))
def test_all_nine_tool_forecasts_are_causal_and_preserve_native_transitions(family):
    baseline = make_gymnasium_env(family, seed=19, forecast_mode="deterministic")
    service = RecordingForecastService()
    env = make_gymnasium_env(
        family,
        seed=19,
        forecast_mode="deterministic",
        forecast_tool="constant",
        forecast_service=service,
    )
    try:
        assert env.action_space.shape == baseline.action_space.shape
        assert env.action_space.dtype == baseline.action_space.dtype
        np.testing.assert_array_equal(env.action_space.low, baseline.action_space.low)
        np.testing.assert_array_equal(env.action_space.high, baseline.action_space.high)
        # The constructor's shape probe is native-only; a selected predictor is
        # first invoked after the caller's public reset.
        assert service.requests == []
        assert service.predictor.calls == []
        with pytest.raises(RuntimeError, match="public reset"):
            env.forecast_request()

        for episode_seed in (19, 37):
            service.requests.clear()
            service.predictor.calls.clear()
            baseline_observation, _ = baseline.reset(seed=episode_seed)
            observation, info = env.reset(seed=episode_seed)
            np.testing.assert_array_equal(observation.shape, baseline_observation.shape)
            baseline_context = baseline.forecast_request()
            baseline_names, baseline_history = _expected_provider_history(
                baseline, family, baseline_context.issue_time
            )
            assert baseline_context.channel_names == baseline_names
            np.testing.assert_array_equal(baseline_context.history, baseline_history)
            assert service.requests
            current_issue = current_issue_time(env.legacy_env, family)
            assert current_issue == 0
            assert all(request.issue_time == current_issue for request in service.requests)
            for request in service.requests:
                _assert_request_is_causal(request)

            context = env.forecast_request()
            names, history = _expected_provider_history(env, family, context.issue_time)
            assert context.channel_names == names
            np.testing.assert_array_equal(context.history, history)
            assert context.history.shape == (1, len(names))
            assert context.horizon == 2  # s: one exact slot plus one predicted slot
            _assert_policy_info_is_current(info, env, terminal=False)
            _assert_tree_equal(
                _truth_snapshot(env, family), _truth_snapshot(baseline, family)
            )

            if context.horizon > 1:
                assert _contains_value(observation, TOOL_VALUE)
            for request, call_history, future_horizon in service.predictor.calls:
                np.testing.assert_array_equal(call_history, request.history)
                assert future_horizon == request.horizon - 1
                _assert_request_is_causal(request)
            # Current exact slots remain native values; future leads in the
            # refreshed native state/caches carry the predictor's sentinel.
            native_fields = (
                "state",
                "D_forecast",
                "production_price_forecast",
                "demand_forecast",
                "state_demand",
                "state_price",
                "_forecast_cache",
                "_utility_forecast_cache",
                "_benchmark_forecast_cache",
            )
            if context.horizon > 1:
                assert any(
                    _contains_value(getattr(env.legacy_env, field, None), TOOL_VALUE)
                    for field in native_fields
                )

            steps = 0
            while True:
                action = baseline.action_space.sample()
                baseline_next, baseline_reward, baseline_term, baseline_trunc, baseline_info = baseline.step(action)
                request_count = len(service.requests)
                next_observation, reward, terminated, truncated, next_info = env.step(action)
                assert reward == baseline_reward
                assert terminated == baseline_term
                assert truncated == baseline_trunc
                assert next_info["cost"] == baseline_info["cost"]
                assert next_info["penalized_reward"] == baseline_info["penalized_reward"]
                assert next_observation.shape == baseline_next.shape
                _assert_tree_equal(
                    _truth_snapshot(env, family), _truth_snapshot(baseline, family)
                )
                _assert_policy_info_is_current(
                    next_info, env, terminal=terminated or truncated
                )

                if terminated or truncated:
                    # Native terminal stepping is restored before transition,
                    # then forecast padding is masked without a service call.
                    assert len(service.requests) == request_count
                    with pytest.raises(RuntimeError, match="termination"):
                        env.forecast_request()
                    with pytest.raises(RuntimeError, match="termination"):
                        baseline.forecast_request()
                    break

                current_issue = current_issue_time(env.legacy_env, family)
                new_requests = service.requests[request_count:]
                assert new_requests, f"{family} did not refresh its current forecast"
                for request in new_requests:
                    assert request.issue_time == current_issue
                    _assert_request_is_causal(request)
                context = env.forecast_request()
                names, history = _expected_provider_history(env, family, current_issue)
                assert context.issue_time == current_issue
                assert context.channel_names == names
                np.testing.assert_array_equal(context.history, history)
                steps += 1
                assert steps < 512, f"{family} did not terminate"
    finally:
        env.close()
        baseline.close()


def test_factory_creates_default_service_for_named_forecast_tool_without_constructor_call():
    env = make_gymnasium_env("gtep", seed=4, forecast_tool="gaussian")
    try:
        assert isinstance(env.forecast_service, ForecastService)
        assert "gaussian" in env.forecast_service.available_models()
        assert env._has_reset is False
    finally:
        env.close()


@pytest.mark.parametrize("family", tuple(FAMILIES))
def test_default_environment_exposes_provider_context_for_every_realized_channel(family):
    env = make_gymnasium_env(family, seed=13, forecast_mode="deterministic")
    try:
        assert env.forecast_service is None
        assert env.forecast_tool is None
        with pytest.raises(RuntimeError, match="public reset"):
            env.forecast_request()
        env.reset(seed=13)
        request = env.forecast_request()
        names, history = _expected_provider_history(env, family, request.issue_time)
        assert request.channel_names == names
        np.testing.assert_array_equal(request.history, history)
        assert request.history.shape == (1, len(names))
        _assert_request_is_causal(request)
    finally:
        env.close()


def test_adapter_slices_future_preserves_exact_slot_clip_and_guards_issue_time():
    service = RecordingForecastService(value=-9.0)
    clipped = ToolForecastAdapter(
        "constant",
        service,
        allowed_issue_time=1,
        config=ForecastConfig(clip_min=0.0),
        channel_prefix="demand.region.north",
    )
    realized = np.array([[-4.0, 2.0], [1.0, 3.0], [55.0, 66.0]])
    changed_future = realized.copy()
    changed_future[2] = (9000.0, 9001.0)

    first = clipped.forecast(realized, start=1, horizon=2)
    second_service = RecordingForecastService(value=-9.0)
    second_adapter = ToolForecastAdapter(
        "constant",
        second_service,
        allowed_issue_time=1,
        config=ForecastConfig(clip_min=0.0),
        channel_prefix="demand.region.north",
    )
    second = second_adapter.forecast(changed_future, start=1, horizon=2)

    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first[0], realized[1])
    np.testing.assert_array_equal(first[1], np.zeros(2))
    assert service.requests[0].history.shape == (2, 2)
    assert max(service.requests[0].history_times) == 1
    assert np.max(service.requests[0].history) < 9000.0
    np.testing.assert_array_equal(
        service.requests[0].history, second_service.requests[0].history
    )
    with pytest.raises(RuntimeError, match="allowed issue time"):
        clipped.forecast(realized, start=2, horizon=2)
    assert len(service.requests) == 1


def test_adapter_preserves_signed_outputs_without_native_clip_min():
    service = RecordingForecastService(value=-9.0)
    adapter = ToolForecastAdapter(
        "constant",
        service,
        allowed_issue_time=1,
        config=ForecastConfig(clip_min=None),
        channel_prefix="signed_rtn_demand",
    )
    result = adapter.forecast(np.array([-4.0, -2.0, 3.0]), start=1, horizon=2)

    np.testing.assert_array_equal(result, np.array([-2.0, -9.0]))
