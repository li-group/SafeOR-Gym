"""Canonical layout and seeded behavior for random environment policies."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import gymnasium.spaces as spaces
import numpy as np
import pytest

from algorithms.base import AgentBase
from algorithms.random_agents.base import RandomAgent


ROOT = Path(__file__).resolve().parents[2]
FAMILIES = (
    ("asu", "ASURandomAgent"),
    ("blending", "BlendingRandomAgent"),
    ("gasu", "GASURandomAgent"),
    ("gtep", "GTEPRandomAgent"),
    ("grid_storage", "GridStorageRandomAgent"),
    ("rtn", "RTNRandomAgent"),
    ("stn", "STNRandomAgent"),
    ("supply_chain", "SupplyChainRandomAgent"),
    ("unit_commitment", "UnitCommitmentRandomAgent"),
)


def _fake_environment(family: str):
    family_attributes = {
        "asu": (2, {"row_liqprod": 2}),
        "blending": (2, {"mapping_act": [(0, "a"), (1, "b")]}),
        "gasu": (3, {"compressors": {"c0": object()}}),
        "gtep": (2, {"mapping_act": [(0, "a"), (1, "b")]}),
        "grid_storage": (4, {"G": 1, "N": 1}),
        "rtn": (2, {"num_tasks": 2, "task_names": ["mix", "react"]}),
        "stn": (
            4,
            {
                "num_tasks": 2,
                "task_names": ["mix", "react"],
                "equipments": ["unit_a", "unit_b"],
            },
        ),
        "supply_chain": (2, {"reordering_routes": [("w", "a"), ("w", "b")]}),
        "unit_commitment": (4, {"num_gen": 2, "num_bus": 2, "env_id": "UC-v0"}),
    }
    action_size, family_attributes = family_attributes[family]
    return SimpleNamespace(
        action_space=spaces.Box(-1.0, 1.0, shape=(action_size,), dtype=np.float32),
        **family_attributes,
    )


def test_random_agent_has_a_canonical_module_and_the_old_module_is_removed():
    assert RandomAgent.__module__ == "algorithms.random_agents.base"
    assert not (ROOT / "algorithms" / "random_agent.py").exists()


@pytest.mark.parametrize("family,class_name", FAMILIES)
def test_family_random_agents_live_in_their_canonical_modules(family, class_name):
    module_name = f"algorithms.random_agents.{family}_agent"
    agent_type = getattr(import_module(module_name), class_name)

    assert agent_type.__module__ == module_name
    assert issubclass(agent_type, AgentBase)
    assert agent_type.policy_family == "random"


def test_generic_random_agent_preserves_seeded_numpy_samples():
    action_space = spaces.Box(
        low=np.array([-2.0, 0.25], dtype=np.float32),
        high=np.array([3.0, 4.0], dtype=np.float32),
        dtype=np.float32,
    )
    seed = 813
    agent = RandomAgent(action_space, seed=seed)
    expected_rng = np.random.default_rng(seed)
    low = np.asarray(action_space.low, dtype=np.float64)
    high = np.asarray(action_space.high, dtype=np.float64)

    for _ in range(5):
        expected = expected_rng.uniform(low, high).astype(action_space.dtype)
        np.testing.assert_array_equal(agent.act(None), expected)


@pytest.mark.parametrize("family,class_name", FAMILIES)
def test_family_agents_reuse_validation_without_changing_seeded_samples(family, class_name):
    module_name = f"algorithms.random_agents.{family}_agent"
    agent_type = getattr(import_module(module_name), class_name)
    env = _fake_environment(family)
    seed = 211
    family_agent = agent_type(env, seed=seed)
    generic_agent = RandomAgent(env.action_space, seed=seed)

    for _ in range(4):
        action = family_agent.act(None)
        np.testing.assert_array_equal(action, generic_agent.act(None))
        assert env.action_space.contains(action)

    with pytest.raises(ValueError, match="shape"):
        family_agent.validate_action(np.zeros(env.action_space.shape[0] + 1))
