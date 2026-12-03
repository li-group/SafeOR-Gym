"""Hand-verifiable deterministic forecast optimization test."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from algorithms.optimization_agents.forecast_agent import LinearForecastOptimizationAgent
from environments.tensor_env import BatchedTensorEnv, TensorEnvSpec


def _three_period_inventory_spec() -> TensorEnvSpec:
    """One unit of action serves one unit of forecast demand in each period."""

    tensor = lambda values: torch.tensor(values, dtype=torch.float32)
    return TensorEnvSpec(
        family="inventory_test",
        horizon=3,
        forecast_horizon=3,
        initial_state=tensor([0.0]),
        state_low=tensor([0.0]),
        state_high=tensor([1.0]),
        action_low=tensor([0.0]),
        action_high=tensor([1.0]),
        transition=tensor([[0.0]]),
        control=tensor([[1.0]]),
        exogenous_effect=tensor([[-1.0]]),
        service=tensor([[1.0]]),
        state_value=tensor([0.0]),
        action_cost=tensor([1.0]),
        action_quadratic_cost=tensor([0.0]),
        exogenous=tensor([[0.25], [0.75], [0.50]]),
    )


def test_optimal_agent_solves_from_deterministic_rolling_forecast():
    env = BatchedTensorEnv(
        _three_period_inventory_spec(),
        num_envs=1,
        forecast_mode="deterministic",
        forecast_known_steps=1,
        forecast_noise_std=0.0,
        seed=4,
    )
    agent = LinearForecastOptimizationAgent(env, solve_horizon=3)
    _, observation = env.reset(seed=4)

    # The observation contains the complete deterministic forecast, and the LP
    # has the unique minimum-cost plan u_t = demand_t.
    np.testing.assert_allclose(observation[0, 1:].numpy(), [0.25, 0.75, 0.50])
    first_action = agent.act(observation)
    np.testing.assert_allclose(first_action.numpy(), [[0.25]], atol=1e-7)
    np.testing.assert_allclose(
        agent.last_solutions[0].action_plan[:, 0], [0.25, 0.75, 0.50], atol=1e-7
    )
    assert agent.last_solutions[0].solver_status == 0

    changed_forecast = observation.clone()
    changed_forecast[0, 1] = 0.40
    changed_action = agent.act(changed_forecast)
    np.testing.assert_allclose(changed_action.numpy(), [[0.40]], atol=1e-7)

    first_step = env.step(first_action)
    assert first_step.cost.item() == pytest.approx(0.0)
    assert first_step.reward.item() == pytest.approx(-0.25)

    # After the rolling window advances, the optimizer acts on the newly
    # visible first forecast value rather than reusing the previous action.
    second_action = agent.act(first_step.observation)
    np.testing.assert_allclose(second_action.numpy(), [[0.75]], atol=1e-7)


def test_forecast_optimizer_rejects_stochastic_mode():
    env = BatchedTensorEnv(
        _three_period_inventory_spec(),
        num_envs=1,
        forecast_mode="unbiased",
        forecast_known_steps=1,
        forecast_noise_std=0.1,
        seed=4,
    )
    with pytest.raises(ValueError, match="requires deterministic forecasts"):
        LinearForecastOptimizationAgent(env)
