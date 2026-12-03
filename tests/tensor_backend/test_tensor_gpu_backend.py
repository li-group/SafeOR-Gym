"""Explicit-matrix tensor backend and stochastic forecast contracts."""

from __future__ import annotations

import pytest
import torch

from environments.forecasting import ForecastConfig, TensorForecastModel
from environments.tensor_env import (
    BatchedTensorEnv,
    TensorEnvSpec,
    make_tensor_env,
    make_tensor_spec,
)


def _small_model_config() -> dict:
    """A two-state model with hand-computable transition and cost equations."""

    return {
        "family": "two_state_test",
        "horizon": 3,
        "forecast_horizon": 2,
        "initial_state": [2.0, 3.0],
        "state_low": [0.0, 0.0],
        "state_high": [6.0, 8.0],
        "action_low": [-1.0, -1.0],
        "action_high": [1.0, 1.0],
        "transition": [[1.0, 0.0], [0.5, 1.0]],
        "control": [[2.0, 0.0], [0.0, 1.0]],
        "exogenous_effect": [[-1.0, 0.0], [0.0, -0.5]],
        "service": [[1.0, 0.0], [0.0, 1.0]],
        "state_value": [2.0, 1.0],
        "action_cost": [0.5, 1.0],
        "action_quadratic_cost": [0.25, 0.5],
        "exogenous": [[1.0, 2.0], [0.0, 1.0], [1.0, 0.0]],
    }


def _variable_dimension_config() -> dict:
    """Three states, two controls, and one exogenous feature."""

    return {
        "horizon": 4,
        "forecast_horizon": 3,
        "initial_state": [1.0, 2.0, 3.0],
        "state_low": [0.0, 0.0, 0.0],
        "state_high": [5.0, 6.0, 7.0],
        "action_low": [-1.0, 0.0],
        "action_high": [1.0, 2.0],
        "transition": torch.eye(3),
        "control": torch.zeros(3, 2),
        "exogenous_effect": torch.zeros(3, 1),
        "service": torch.zeros(1, 2),
        "state_value": [0.0, 0.0, 0.0],
        "action_cost": [0.0, 0.0],
        "action_quadratic_cost": [0.0, 0.0],
        "exogenous": [[0.0], [1.0], [2.0], [3.0]],
    }


def test_tensor_forecast_is_exact_first_noisy_farther_and_seeded():
    truth = torch.arange(12, dtype=torch.float32).reshape(2, 6, 1)
    config = ForecastConfig(mode="unbiased", known_steps=1, noise_std=1.0)
    first = TensorForecastModel(truth, config, horizon=3, seed=9)
    second = TensorForecastModel(truth, config, horizon=3, seed=9)
    issue = torch.tensor([0, 2])
    forecast = first.forecast(issue)
    torch.testing.assert_close(forecast, second.forecast(issue))
    torch.testing.assert_close(forecast[:, 0], truth[torch.arange(2), issue])
    assert not torch.equal(forecast[:, 1:], torch.stack((truth[0, 1:3], truth[1, 3:5])))


def test_tensor_deterministic_forecast_does_not_clip_realized_truth():
    truth = torch.tensor([[[-2.0], [-1.0], [3.0]]])
    model = TensorForecastModel(
        truth,
        ForecastConfig(mode="deterministic", known_steps=0, clip_min=0.0),
        horizon=3,
        seed=2,
    )

    torch.testing.assert_close(model.forecast(0), truth)


def test_tensor_zero_known_steps_still_preserves_exact_first_value():
    truth = torch.tensor([[[-2.0], [-1.0], [3.0]]])
    model = TensorForecastModel(
        truth,
        ForecastConfig(
            mode="unbiased", known_steps=0, noise_std=0.5, clip_min=0.0
        ),
        horizon=3,
        seed=12,
    )

    forecast = model.forecast(0)

    torch.testing.assert_close(forecast[:, 0], truth[:, 0])
    assert torch.all(forecast[:, 1:] >= 0.0)


def test_spec_dimensions_come_from_explicit_config_and_validate_shapes():
    spec = make_tensor_spec(_variable_dimension_config())

    assert isinstance(spec, TensorEnvSpec)
    assert spec.initial_state.shape == (3,)
    assert spec.action_low.shape == (2,)
    assert spec.exogenous_effect.shape == (3, 1)
    assert spec.exogenous.shape == (4, 1)
    env = make_tensor_env(spec, num_envs=2, device="cpu")
    assert env.observation_dim == 3 + 3
    assert env.action_dim == 2

    malformed = _variable_dimension_config()
    malformed["control"] = torch.zeros(2, 2)
    with pytest.raises(ValueError, match="control must have shape"):
        make_tensor_spec(malformed)


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("horizon", 3.5),
        ("horizon", True),
        ("forecast_horizon", 1.25),
        ("forecast_horizon", False),
    ],
)
def test_explicit_builder_rejects_nonintegral_or_boolean_horizons(field, bad_value):
    config = _small_model_config()
    config[field] = bad_value
    with pytest.raises(ValueError, match=f"{field} must be a positive integer"):
        make_tensor_spec(config)

    spec_fields = dict(make_tensor_spec(_small_model_config()).__dict__)
    spec_fields[field] = bad_value
    with pytest.raises(ValueError, match=f"{field} must be a positive integer"):
        TensorEnvSpec(**spec_fields)


def test_explicit_matrices_require_floating_tensors_and_reject_nan():
    integer_tensor_config = _small_model_config()
    integer_tensor_config["transition"] = torch.eye(2, dtype=torch.int64)
    with pytest.raises(TypeError, match="floating-point dtypes"):
        make_tensor_spec(integer_tensor_config)

    valid_spec = make_tensor_spec(_small_model_config())
    integer_fields = dict(valid_spec.__dict__)
    integer_fields["transition"] = torch.eye(2, dtype=torch.int64)
    with pytest.raises(TypeError, match="floating-point dtype"):
        TensorEnvSpec(**integer_fields)

    invalid_fields = dict(valid_spec.__dict__)
    invalid_fields["control"] = torch.tensor([[float("nan"), 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match="control must not contain NaN"):
        TensorEnvSpec(**invalid_fields)

    nan_bound_config = _small_model_config()
    nan_bound_config["state_low"] = [0.0, float("nan")]
    with pytest.raises(ValueError, match="state_low must not contain NaN"):
        make_tensor_spec(nan_bound_config)

    infinite_coefficient_config = _small_model_config()
    infinite_coefficient_config["transition"] = [[float("inf"), 0.0], [0.0, 1.0]]
    with pytest.raises(ValueError, match="transition must contain only finite values"):
        make_tensor_spec(infinite_coefficient_config)


def test_infinite_model_bounds_are_supported():
    config = _small_model_config()
    config["state_low"] = [float("-inf"), float("-inf")]
    config["state_high"] = [float("inf"), float("inf")]
    config["action_low"] = [float("-inf"), float("-inf")]
    config["action_high"] = [float("inf"), float("inf")]
    spec = make_tensor_spec(config)

    assert torch.isneginf(spec.state_low).all()
    assert torch.isposinf(spec.action_high).all()

    env = BatchedTensorEnv(
        spec,
        num_envs=2,
        forecast_mode="deterministic",
        forecast_noise_std=0.0,
    )
    state, _ = env.reset(seed=7)
    torch.testing.assert_close(state.physical, spec.initial_state.expand(2, -1))
    assert torch.isfinite(state.physical).all()
    step = env.step(torch.zeros((2, env.action_dim)))
    assert torch.isfinite(step.state.physical).all()
    assert torch.isfinite(step.reward).all()


@pytest.mark.parametrize("num_envs", [0, -1, 1.5, True])
def test_tensor_engine_requires_positive_integral_batch_size(num_envs):
    spec = make_tensor_spec(_small_model_config())

    with pytest.raises(ValueError, match="num_envs must be a positive integer"):
        BatchedTensorEnv(spec, num_envs=num_envs)


def test_family_names_are_rejected_instead_of_creating_surrogate_models():
    with pytest.raises(TypeError, match="family names are not models"):
        make_tensor_spec("rtn")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="family names do not define physical models"):
        make_tensor_env("rtn", num_envs=1)  # type: ignore[arg-type]


def test_single_batch_step_matches_scalar_matrix_equations():
    spec = make_tensor_spec(_small_model_config())
    env = BatchedTensorEnv(
        spec,
        num_envs=1,
        forecast_mode="deterministic",
        forecast_noise_std=0.0,
    )
    state, _ = env.reset(seed=17)
    before = state.physical[0]
    raw_action = torch.tensor([[1.5, -0.5]])
    step = env.step(raw_action)

    # Compute each scalar equation independently from the configured matrices.
    action = [1.0, -0.5]
    exogenous = [1.0, 2.0]
    raw_next = [
        float(before[0]) + 2.0 * action[0] - exogenous[0],
        0.5 * float(before[0]) + float(before[1]) + action[1] - 0.5 * exogenous[1],
    ]
    physical = [min(max(value, 0.0), upper) for value, upper in zip(raw_next, [6.0, 8.0])]
    lower_violation = sum(max(-value, 0.0) for value in raw_next)
    upper_violation = sum(max(value - upper, 0.0) for value, upper in zip(raw_next, [6.0, 8.0]))
    unmet = max(exogenous[0] - action[0], 0.0) + max(exogenous[1] - action[1], 0.0)
    action_violation = abs(1.5 - action[0])
    expected_cost = lower_violation + upper_violation + unmet + action_violation
    operating_cost = 0.5 * abs(action[0]) + abs(action[1])
    operating_cost += 0.25 * action[0] ** 2 + 0.5 * action[1] ** 2
    expected_reward = 2.0 * physical[0] + physical[1] - operating_cost

    torch.testing.assert_close(step.state.physical[0], torch.tensor(physical))
    assert step.cost.item() == pytest.approx(expected_cost)
    assert step.reward.item() == pytest.approx(expected_reward)


def test_batch_reset_and_forecast_replay_from_seed():
    config = _small_model_config()
    options = dict(
        num_envs=4,
        seed=8,
        forecast_mode="unbiased",
        forecast_known_steps=0,
        forecast_noise_std=0.2,
        device="cpu",
    )
    first = make_tensor_env(config, **options)
    second = make_tensor_env(config, **options)

    first_state, first_observation = first.reset(seed=23)
    second_state, second_observation = second.reset(seed=23)
    torch.testing.assert_close(first_state.physical, second_state.physical)
    torch.testing.assert_close(first_observation, second_observation)

    action = torch.zeros((4, first.action_dim))
    first_step = first.step(action)
    second_step = second.step(action)
    torch.testing.assert_close(first_step.observation, second_step.observation)
    torch.testing.assert_close(first_step.reward, second_step.reward)
    torch.testing.assert_close(first_step.cost, second_step.cost)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_explicit_matrix_engine_keeps_cuda_hot_path_on_cuda():
    env = make_tensor_env(
        _small_model_config(),
        num_envs=8,
        device="cuda",
        seed=3,
        forecast_mode="deterministic",
    )
    state, observation = env.reset(seed=5)
    step = env.step(torch.zeros((8, env.action_dim), device="cuda"))
    tensors = list(state) + [observation] + list(step.state) + list(step[1:])
    assert all(value.device.type == "cuda" for value in tensors if isinstance(value, torch.Tensor))
