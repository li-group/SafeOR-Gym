"""Shared policy and batched-environment interface tests."""

import json

import gymnasium as gym
import numpy as np
import pytest
import torch

from algorithms.base import action_from
from algorithms.greedy_agents.base import GreedyAgent
from algorithms.llm_agents.base import LLMAgent
from algorithms.optimization_agents.base import OptimizationAgent
from environments.tensor_env import TorchVectorEnv


def test_greedy_agent_chooses_largest_finite_score():
    agent = GreedyAgent(lambda obs: [-1, 0, 2], lambda obs, action: -(action - obs) ** 2)
    assert agent.act(1.5) == 2


def test_optimization_agent_preserves_raw_solver_result():
    agent = OptimizationAgent(lambda obs: {"action": obs + 1, "status": "optimal"})
    assert agent.act(3) == 4
    assert agent.last_result.raw_result["status"] == "optimal"


def test_llm_agent_parses_clips_and_checks_shape():
    space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
    agent = LLMAgent(space, lambda prompt: json.dumps({"action": [2.0, -0.25]}))
    np.testing.assert_allclose(agent.act(np.array([0.0])), [1.0, -0.25])

    bad = LLMAgent(space, lambda prompt: {"action": [0.0]})
    with pytest.raises(ValueError, match="shape"):
        bad.act(np.array([0.0]))


class _TinyEnv:
    def __init__(self):
        self.value = 0.0

    def reset(self, seed=None):
        self.value = float(seed or 0)
        return torch.tensor([self.value]), {}

    def step(self, action):
        assert action.device.type == "cpu"
        self.value += float(action[0])
        self.reward = self.value
        self.cost = max(0.0, -self.value)
        return torch.tensor([self.value]), self.reward - self.cost, False, False, {}


def test_torch_vector_env_keeps_batched_results_on_selected_device():
    env = TorchVectorEnv([_TinyEnv, _TinyEnv], device="cpu")
    observation, _ = env.reset([1, 2])
    result = env.step(torch.tensor([[1.0], [-1.0]]))

    assert observation.shape == (2, 1)
    assert result[0].shape == (2, 1)
    assert all(tensor.device.type == "cpu" for tensor in result[:5])
    assert not env.fully_vectorized
    assert TorchVectorEnv.__module__ == "environments.tensor_env"


def test_torch_vector_env_preserves_legacy_reward_and_cost_attributes():
    env = TorchVectorEnv([_TinyEnv], device="cpu")
    env.reset([0])

    result = env.step(torch.tensor([[-1.0]]))

    assert result[1].item() == pytest.approx(-1.0)
    assert result[2].item() == pytest.approx(1.0)


class _FormalCostEnv:
    def __init__(self):
        self.cost = 99.0

    def reset(self, seed=None):
        return torch.tensor([0.0]), {}

    def step(self, action):
        return torch.tensor([1.0]), 4.0, False, False, {"cost": 2.5}


def test_torch_vector_env_reads_formal_info_cost():
    env = TorchVectorEnv([_FormalCostEnv], device="cpu")
    env.reset([None])

    result = env.step(torch.zeros((1, 1)))

    assert result[1].item() == pytest.approx(4.0)
    assert result[2].item() == pytest.approx(2.5)


class _ActionShapeEnv:
    def __init__(self):
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.steps = 0

    def reset(self, seed=None):
        return torch.tensor([0.0]), {}

    def step(self, action):
        self.steps += 1
        return torch.tensor([0.0]), 0.0, False, False, {}


def test_torch_vector_env_validates_action_shapes_before_advancing_any_env():
    env = TorchVectorEnv([_ActionShapeEnv, _ActionShapeEnv], device="cpu")
    env.reset([None, None])

    with pytest.raises(ValueError, match="action batch items must have shape"):
        env.step(torch.zeros((2, 2)))

    assert [instance.steps for instance in env.envs] == [0, 0]


class _VariableObservationEnv:
    def __init__(self, observation_dim):
        self.observation_dim = observation_dim

    def reset(self, seed=None):
        return torch.zeros(self.observation_dim), {}


def test_torch_vector_env_requires_identical_observation_shapes():
    env = TorchVectorEnv(
        [lambda: _VariableObservationEnv(1), lambda: _VariableObservationEnv(2)],
        device="cpu",
    )

    with pytest.raises(ValueError, match="reset observations must have identical shapes"):
        env.reset([None, None])


class _ClosableEnv(_TinyEnv):
    def __init__(self):
        super().__init__()
        self.closed = False

    def close(self):
        self.closed = True


def test_torch_vector_env_close_reaches_legacy_instances():
    env = TorchVectorEnv([_ClosableEnv, _ClosableEnv], device="cpu")
    env.close()

    assert [instance.closed for instance in env.envs] == [True, True]


def test_torch_vector_env_keeps_auto_cuda_default():
    env = TorchVectorEnv([_TinyEnv])

    expected_device = "cuda" if torch.cuda.is_available() else "cpu"
    assert env.device.type == expected_device


def test_action_from_supports_object_and_callable_policies():
    assert action_from(lambda observation: observation + 1, 2) == 3
