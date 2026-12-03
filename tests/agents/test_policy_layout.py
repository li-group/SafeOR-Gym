"""Canonical modules own policy classes and the redundant shims are absent."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path

import algorithms
import pytest


ROOT = Path(__file__).resolve().parents[2]
FAMILIES = {
    "asu": "ASU",
    "blending": "Blending",
    "gasu": "GASU",
    "gtep": "GTEP",
    "grid_storage": "GridStorage",
    "rtn": "RTN",
    "stn": "STN",
    "supply_chain": "SupplyChain",
    "unit_commitment": "UnitCommitment",
}
POLICIES = {
    "greedy": "GreedyAgent",
    "optimization": "OptimizationAgent",
    "llm": "LLMAgent",
    "rl": "RLAgent",
}
REMOVED_SOURCE_PATHS = (
    "algorithms/agent.py",
    "algorithms/agent_hierarchy.py",
    "algorithms/greedy_agent.py",
    "algorithms/optimization_agent.py",
    "algorithms/llm_agent.py",
    "algorithms/rl_agent.py",
    "algorithms/forecast_optimization_agent.py",
    "algorithms/energy_greedy.py",
    "algorithms/energy_optimization.py",
    "algorithms/network_agents.py",
    "algorithms/network_optimization.py",
    "algorithms/environment_agents/__init__.py",
    "algorithms/environment_agents/asu.py",
    "algorithms/environment_agents/base.py",
    "algorithms/environment_agents/blending.py",
    "algorithms/environment_agents/energy_common.py",
    "algorithms/environment_agents/gasu.py",
    "algorithms/environment_agents/grid_storage.py",
    "algorithms/environment_agents/gtep.py",
    "algorithms/environment_agents/rtn.py",
    "algorithms/environment_agents/stn.py",
    "algorithms/environment_agents/supply_chain.py",
    "algorithms/environment_agents/unit_commitment.py",
    "environments/network_agents.py",
    "environments/network_optimization.py",
    "environments/network_benchmarks.py",
    "environments/vector_env.py",
    "environments/multiagent/baselines.py",
    "environments/multiagent/evaluation.py",
)


@pytest.mark.parametrize(
    "family,policy,module_name",
    [
        (family, policy, f"algorithms.{policy}_agents.{family}_agent")
        for family in FAMILIES
        for policy in POLICIES
    ],
)
def test_policy_class_is_defined_in_its_type_folder(family, policy, module_name):
    class_name = FAMILIES[family] + POLICIES[policy]
    policy_class = getattr(import_module(module_name), class_name)

    assert policy_class.__module__ == module_name


def test_common_policy_api_exports_reference_canonical_definitions():
    from algorithms.base import Agent, AgentBase, action_from
    from algorithms.environment_adapters import ASUAgentAdapter
    from algorithms.environment_base import EnvironmentAgentAdapter
    from algorithms.greedy_agents.base import GreedyAgent, GreedyAgentBase
    from algorithms.llm_agents.base import LLMAgent, LLMAgentBase
    from algorithms.optimization_agents.base import (
        OptimizationAgent,
        OptimizationAgentBase,
        OptimizationResult,
    )
    from algorithms.rl_agents.base import RLAgent, RLAgentBase

    assert algorithms.Agent is Agent
    assert algorithms.AgentBase is AgentBase
    assert algorithms.action_from is action_from
    assert algorithms.GreedyAgent is GreedyAgent
    assert algorithms.GreedyAgentBase is GreedyAgentBase
    assert algorithms.LLMAgent is LLMAgent
    assert algorithms.LLMAgentBase is LLMAgentBase
    assert algorithms.OptimizationAgent is OptimizationAgent
    assert algorithms.OptimizationAgentBase is OptimizationAgentBase
    assert algorithms.OptimizationResult is OptimizationResult
    assert algorithms.RLAgent is RLAgent
    assert algorithms.RLAgentBase is RLAgentBase
    assert algorithms.EnvironmentAgentAdapter is EnvironmentAgentAdapter
    assert algorithms.ASUAgentAdapter is ASUAgentAdapter
    assert OptimizationResult.__module__ == "algorithms.optimization_agents.base"


@pytest.mark.parametrize("relative_path", REMOVED_SOURCE_PATHS)
def test_redundant_compatibility_source_files_are_removed(relative_path):
    path = ROOT.joinpath(*relative_path.split("/"))
    assert not path.exists(), f"obsolete compatibility source remains: {relative_path}"
