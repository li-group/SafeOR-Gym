"""Contracts for shared policy families and per-environment adapters."""

from __future__ import annotations

import json
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

from algorithms.base import AgentBase
from algorithms.environment_adapters import (
    ASUAgentAdapter,
    BlendingAgentAdapter,
    GASUAgentAdapter,
    GTEPAgentAdapter,
    GridStorageAgentAdapter,
    RTNAgentAdapter,
    STNAgentAdapter,
    SupplyChainAgentAdapter,
    UnitCommitmentAgentAdapter,
)
from algorithms.greedy_agents.asu_agent import ASUGreedyAgent
from algorithms.greedy_agents.base import GreedyAgent, GreedyAgentBase
from algorithms.greedy_agents.blending_agent import BlendingGreedyAgent
from algorithms.greedy_agents.gasu_agent import GASUGreedyAgent
from algorithms.greedy_agents.gtep_agent import GTEPGreedyAgent
from algorithms.greedy_agents.grid_storage_agent import GridStorageGreedyAgent
from algorithms.greedy_agents.rtn_agent import RTNGreedyAgent
from algorithms.greedy_agents.stn_agent import STNGreedyAgent
from algorithms.greedy_agents.supply_chain_agent import SupplyChainGreedyAgent
from algorithms.greedy_agents.unit_commitment_agent import UnitCommitmentGreedyAgent
from algorithms.llm_agents.asu_agent import ASULLMAgent
from algorithms.llm_agents.base import LLMAgent, LLMAgentBase
from algorithms.llm_agents.blending_agent import BlendingLLMAgent
from algorithms.llm_agents.gasu_agent import GASULLMAgent
from algorithms.llm_agents.gtep_agent import GTEPLLMAgent
from algorithms.llm_agents.grid_storage_agent import GridStorageLLMAgent
from algorithms.llm_agents.rtn_agent import RTNLLMAgent
from algorithms.llm_agents.stn_agent import STNLLMAgent
from algorithms.llm_agents.supply_chain_agent import SupplyChainLLMAgent
from algorithms.llm_agents.unit_commitment_agent import UnitCommitmentLLMAgent
from algorithms.optimization_agents.asu_agent import ASUOptimizationAgent
from algorithms.optimization_agents.base import OptimizationAgent, OptimizationAgentBase
from algorithms.optimization_agents.blending_agent import BlendingOptimizationAgent
from algorithms.optimization_agents.gasu_agent import GASUOptimizationAgent
from algorithms.optimization_agents.gtep_agent import GTEPOptimizationAgent
from algorithms.optimization_agents.grid_storage_agent import GridStorageOptimizationAgent
from algorithms.optimization_agents.rtn_agent import RTNOptimizationAgent
from algorithms.optimization_agents.stn_agent import STNOptimizationAgent
from algorithms.optimization_agents.supply_chain_agent import SupplyChainOptimizationAgent
from algorithms.optimization_agents.unit_commitment_agent import UnitCommitmentOptimizationAgent
from algorithms.rl_agents.asu_agent import ASURLAgent
from algorithms.rl_agents.base import RLAgent, RLAgentBase, RLPolicyUnavailableError
from algorithms.rl_agents.blending_agent import BlendingRLAgent
from algorithms.rl_agents.gasu_agent import GASURLAgent
from algorithms.rl_agents.gtep_agent import GTEPRLAgent
from algorithms.rl_agents.grid_storage_agent import GridStorageRLAgent
from algorithms.rl_agents.rtn_agent import RTNRLAgent
from algorithms.rl_agents.stn_agent import STNRLAgent
from algorithms.rl_agents.supply_chain_agent import SupplyChainRLAgent
from algorithms.rl_agents.unit_commitment_agent import UnitCommitmentRLAgent
from environments.gymnasium_api import make_gymnasium_env


def _space(shape: int, *, low: float = -1.0, high: float = 1.0) -> gym.spaces.Box:
    return gym.spaces.Box(low=low, high=high, shape=(shape,), dtype=np.float32)


def _fake_env(adapter_type):
    common = {
        "observation_space": _space(3, low=-100.0, high=100.0),
    }
    if adapter_type is GTEPAgentAdapter:
        return SimpleNamespace(
            **common,
            action_space=_space(2),
            mapping_act=[(0, ("addgen", "coal", "north")), (1, ("addgen", "gas", "north"))],
        )
    if adapter_type is GridStorageAgentAdapter:
        return SimpleNamespace(
            **common,
            action_space=_space(4),
            G=1,
            N=1,
            Generators=["g0"],
            Buses=["b0"],
        )
    if adapter_type is UnitCommitmentAgentAdapter:
        raw_action_space = gym.spaces.Dict(
            {
                "on_off": _space(2),
                "power": _space(2),
                "angle": _space(1),
            }
        )
        return SimpleNamespace(
            **common,
            action_space=_space(5),
            raw_action_space=raw_action_space,
            num_gen=2,
            num_bus=2,
            env_id="UC-v1",
        )
    if adapter_type is GASUAgentAdapter:
        return SimpleNamespace(
            **common,
            action_space=_space(3, low=0.0, high=1.0),
            compressors={"c0": object()},
        )
    if adapter_type is ASUAgentAdapter:
        return SimpleNamespace(
            **common,
            action_space=_space(2, low=0.0, high=1.0),
            row_liqprod=2,
            extreme_points_liqp=np.array([[1.0, 0.0], [0.0, 1.0]]),
        )
    if adapter_type is BlendingAgentAdapter:
        return SimpleNamespace(
            **common,
            action_space=_space(2),
            mapping_act=[(0, ("tau", "feed_a")), (1, ("delta", "product"))],
        )
    if adapter_type is SupplyChainAgentAdapter:
        return SimpleNamespace(
            **common,
            action_space=_space(2),
            reordering_routes=[("warehouse", "store_a"), ("warehouse", "store_b")],
        )
    if adapter_type is RTNAgentAdapter:
        return SimpleNamespace(
            **common,
            action_space=_space(2),
            num_tasks=2,
            task_names=["mix", "react"],
        )
    if adapter_type is STNAgentAdapter:
        return SimpleNamespace(
            **common,
            action_space=_space(4),
            num_tasks=2,
            task_names=["mix", "react"],
            equipments=["unit_a", "unit_b"],
        )
    raise AssertionError(f"unhandled adapter {adapter_type}")


FAMILY_CLASSES = [
    (GTEPAgentAdapter, GTEPGreedyAgent, GTEPOptimizationAgent, GTEPLLMAgent, GTEPRLAgent),
    (GridStorageAgentAdapter, GridStorageGreedyAgent, GridStorageOptimizationAgent, GridStorageLLMAgent, GridStorageRLAgent),
    (UnitCommitmentAgentAdapter, UnitCommitmentGreedyAgent, UnitCommitmentOptimizationAgent, UnitCommitmentLLMAgent, UnitCommitmentRLAgent),
    (GASUAgentAdapter, GASUGreedyAgent, GASUOptimizationAgent, GASULLMAgent, GASURLAgent),
    (ASUAgentAdapter, ASUGreedyAgent, ASUOptimizationAgent, ASULLMAgent, ASURLAgent),
    (BlendingAgentAdapter, BlendingGreedyAgent, BlendingOptimizationAgent, BlendingLLMAgent, BlendingRLAgent),
    (SupplyChainAgentAdapter, SupplyChainGreedyAgent, SupplyChainOptimizationAgent, SupplyChainLLMAgent, SupplyChainRLAgent),
    (RTNAgentAdapter, RTNGreedyAgent, RTNOptimizationAgent, RTNLLMAgent, RTNRLAgent),
    (STNAgentAdapter, STNGreedyAgent, STNOptimizationAgent, STNLLMAgent, STNRLAgent),
]
FORMAL_FAMILIES = [
    "gtep",
    "grid_storage",
    "unit_commitment",
    "gasu",
    "asu",
    "blending",
    "supply_chain",
    "rtn",
    "stn",
]


def test_concrete_agents_implement_the_abstract_policy_families():
    assert issubclass(GreedyAgent, GreedyAgentBase)
    assert issubclass(OptimizationAgent, OptimizationAgentBase)
    assert issubclass(LLMAgent, LLMAgentBase)
    assert issubclass(RLAgent, RLAgentBase)
    with pytest.raises(TypeError):
        AgentBase()


@pytest.mark.parametrize(
    "adapter_type,greedy_type,optimization_type,llm_type,rl_type", FAMILY_CLASSES
)
def test_each_environment_exposes_concrete_policy_children(
    adapter_type, greedy_type, optimization_type, llm_type, rl_type
):
    env = _fake_env(adapter_type)
    adapter = adapter_type(env)
    observation = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    encoded = adapter.encode_observation(observation)
    np.testing.assert_allclose(encoded, observation)

    action_shape = adapter.expected_action_shape()
    zeros = np.zeros(action_shape, dtype=np.float32)

    greedy = greedy_type(env, lambda _obs: (zeros,), lambda _obs, _act: 1.0)
    np.testing.assert_array_equal(greedy.act(observation), zeros)
    assert isinstance(greedy, GreedyAgentBase)

    optimizer = optimization_type(env, lambda _obs: {"action": zeros})
    np.testing.assert_array_equal(optimizer.act(observation), zeros)
    assert isinstance(optimizer, OptimizationAgentBase)
    np.testing.assert_array_equal(optimizer.last_result.raw_result["action"], zeros)

    def llm_backend(prompt):
        payload = json.loads(prompt.splitlines()[-1])
        assert payload["environment"] == adapter.family
        assert len(payload["action_coordinates"]) == action_shape[0]
        return {"action": zeros.tolist()}

    llm = llm_type(env, llm_backend)
    np.testing.assert_array_equal(llm.act(observation), zeros)
    assert isinstance(llm, LLMAgentBase)

    seen_policy_observation = []

    def policy_stub(encoded_observation):
        seen_policy_observation.append(np.asarray(encoded_observation).copy())
        return zeros

    rl = rl_type(env, policy_stub)
    np.testing.assert_array_equal(rl.act(observation), zeros)
    np.testing.assert_array_equal(seen_policy_observation[0], observation)
    assert isinstance(rl, RLAgentBase)


@pytest.mark.parametrize("family_types", FAMILY_CLASSES)
def test_environment_adapters_reject_malformed_or_out_of_bounds_actions(family_types):
    adapter_type = family_types[0]
    env = _fake_env(adapter_type)
    adapter = adapter_type(env)
    with pytest.raises(ValueError, match="shape"):
        adapter.validate_action(np.zeros((adapter.expected_action_shape()[0] + 1,)))

    invalid = np.full(adapter.expected_action_shape(), 2.0, dtype=np.float32)
    with pytest.raises(ValueError, match="bounds"):
        adapter.validate_action(invalid)


@pytest.mark.parametrize("family_types", FAMILY_CLASSES)
def test_environment_rl_classes_report_missing_trained_policy(family_types):
    adapter_type, _greedy_type, _optimization_type, _llm_type, rl_type = family_types
    with pytest.raises(RLPolicyUnavailableError, match="No trained RL policy"):
        rl_type(_fake_env(adapter_type))


@pytest.mark.parametrize("family,family_types", list(zip(FORMAL_FAMILIES, FAMILY_CLASSES)))
def test_formal_xxs_environment_binds_each_family_agent_and_accepts_its_action(
    family, family_types
):
    # Injected callbacks are smoke-test doubles; this test performs no solver
    # optimization or RL training.
    adapter_type, greedy_type, optimization_type, llm_type, rl_type = family_types
    env = make_gymnasium_env(family, difficulty="xxs", seed=23)
    try:
        observation, _ = env.reset(seed=23)
        action_space = env.action_space
        action = np.clip(
            np.zeros(action_space.shape, dtype=action_space.dtype),
            action_space.low,
            action_space.high,
        ).astype(action_space.dtype)
        adapter = adapter_type(env)
        assert adapter.expected_action_shape() == action_space.shape
        assert adapter.encode_observation(observation).ndim == 1

        policies = (
            greedy_type(env, lambda _obs: (action,), lambda _obs, _action: 0.0),
            optimization_type(env, lambda _obs: {"action": action}),
            llm_type(env, lambda _prompt: {"action": action.tolist()}),
            rl_type(env, lambda _encoded_observation: action),
        )
        for policy in policies:
            observation, _ = env.reset(seed=23)
            selected = policy.act(observation)
            assert action_space.contains(selected), (
                f"{type(policy).__name__} returned an invalid formal action "
                f"for {family}: {np.asarray(selected)!r}"
            )
            next_observation, _reward, _terminated, _truncated, _info = env.step(selected)
            assert env.observation_space.contains(next_observation)
    finally:
        env.close()


@pytest.mark.parametrize(
    "family,greedy_type",
    [
        ("gtep", GTEPGreedyAgent),
        ("grid_storage", GridStorageGreedyAgent),
        ("unit_commitment", UnitCommitmentGreedyAgent),
    ],
)
def test_formal_energy_greedy_agents_work_without_callbacks(family, greedy_type):
    env = make_gymnasium_env(family, difficulty="xxs", seed=29)
    try:
        observation, _ = env.reset(seed=29)
        selected = greedy_type(env).act(observation)
        assert env.action_space.contains(selected)
        next_observation, _reward, _terminated, _truncated, _info = env.step(selected)
        assert env.observation_space.contains(next_observation)
    finally:
        env.close()


def test_rl_agent_supports_predict_objects_and_checks_action_shape():
    class PolicyStub:
        def predict(self, observation, deterministic=True):
            assert deterministic is True
            np.testing.assert_allclose(observation, [0.25, 0.75])
            return np.array([2.0, -0.5], dtype=np.float32), None

    agent = RLAgent(_space(2), PolicyStub())
    np.testing.assert_allclose(agent.act(np.array([0.25, 0.75])), [1.0, -0.5])

    bad = RLAgent(_space(2), lambda _observation: np.array([0.0]))
    with pytest.raises(ValueError, match="shape"):
        bad.act(np.array([0.25, 0.75]))
