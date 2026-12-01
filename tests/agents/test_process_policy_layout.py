"""Contracts for the extracted ASU, GASU, and blending policies."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

import gymnasium.spaces as spaces
import numpy as np
import pytest

from algorithms.environment_assets import environment_asset_path
from algorithms.greedy_agents.asu_agent import ASUGreedyAgent
from algorithms.greedy_agents.blending_agent import BlendingGreedyAgent
from algorithms.greedy_agents.gasu_agent import GASUGreedyAgent
from algorithms.optimization_agents.asu_agent import ASUOptimizationAgent
from algorithms.optimization_agents.blending_agent import BlendingOptimizationAgent
from algorithms.optimization_agents.gasu_agent import GASUOptimizationAgent


_PROCESS_LAYOUT = (
    (
        "asu",
        "ASUOptimizationAgent",
        "ASURollingOptimizationAgent",
        "algorithms.optimization_agents.asu_agent",
    ),
    (
        "gasu",
        "GASUOptimizationAgent",
        "GASURollingOptimizationAgent",
        "algorithms.optimization_agents.gasu_agent",
    ),
    (
        "blending",
        "BlendingOptimizationAgent",
        "BlendingRollingOptimizationAgent",
        "algorithms.optimization_agents.blending_agent",
    ),
)


def _benchmark_module(family: str):
    path = environment_asset_path(family, "benchmark.py")
    name = f"_safeor_policy_layout_{family}"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module, path


def _environment(family: str, shape: tuple[int, ...]):
    env = SimpleNamespace(
        action_space=spaces.Box(
            low=-1.0, high=1.0, shape=shape, dtype=np.float32
        )
    )
    if family == "asu":
        env.row_liqprod = shape[0]
    elif family == "gasu":
        env.compressors = {f"c{index}": object() for index in range((shape[0] - 1) // 2)}
    else:
        env.mapping_act = [(index, ("flow", str(index))) for index in range(shape[0])]
    return env


@pytest.mark.parametrize(
    "family,shape,greedy_type,optimization_type",
    [
        ("asu", (2,), ASUGreedyAgent, ASUOptimizationAgent),
        ("gasu", (3,), GASUGreedyAgent, GASUOptimizationAgent),
        ("blending", (2,), BlendingGreedyAgent, BlendingOptimizationAgent),
    ],
)
def test_callback_agents_keep_the_shared_bounded_contract(
    family, shape, greedy_type, optimization_type
):
    env = _environment(family, shape)
    zero = np.zeros(shape, dtype=np.float32)

    greedy = greedy_type(env, lambda _observation: [zero], lambda _observation, _action: 0.0)
    np.testing.assert_array_equal(greedy.act(None), zero)
    greedy.candidates = lambda _observation: [np.full(shape, 2.0, dtype=np.float32)]
    with pytest.raises(ValueError, match="outside the action-space bounds"):
        greedy.act(None)

    optimization = optimization_type(env, lambda _observation: {"action": zero})
    np.testing.assert_array_equal(optimization.act(None), zero)
    optimization.solve = lambda _observation: {"action": np.full(shape, 2.0, dtype=np.float32)}
    with pytest.raises(ValueError, match="outside the action-space bounds"):
        optimization.act(None)


@pytest.mark.parametrize(
    "agent_type,parameters",
    [
        (ASUGreedyAgent, ("env", "candidates", "evaluator", "tie_tolerance")),
        (GASUGreedyAgent, ("env", "candidates", "evaluator", "tie_tolerance")),
        (BlendingGreedyAgent, ("env", "candidates", "evaluator", "tie_tolerance")),
        (ASUOptimizationAgent, ("env", "solve", "extract_action")),
        (GASUOptimizationAgent, ("env", "solve", "extract_action")),
        (BlendingOptimizationAgent, ("env", "solve", "extract_action")),
    ],
)
def test_environment_specific_agents_retain_callback_signatures(agent_type, parameters):
    assert tuple(inspect.signature(agent_type).parameters) == parameters


@pytest.mark.parametrize("family,historical_name,concrete_name,module_name", _PROCESS_LAYOUT)
def test_benchmark_legacy_optimizer_name_is_a_lazy_compatibility_alias(
    family, historical_name, concrete_name, module_name
):
    benchmark, _ = _benchmark_module(family)
    implementation = importlib.import_module(module_name)
    tree = ast.parse(Path(benchmark.__file__).read_text(encoding="utf-8"))

    assert getattr(benchmark, historical_name) is getattr(implementation, concrete_name)
    assert "algorithms" not in {
        imported.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for imported in node.names
    }
    assert not any(
        isinstance(node, ast.ImportFrom)
        and (node.module or "").startswith("algorithms")
        for node in ast.walk(tree)
    )


@pytest.mark.parametrize("family", ["asu", "gasu", "blending"])
def test_benchmark_modules_contain_generation_code_and_lazy_policy_shims_only(family):
    benchmark, path = _benchmark_module(family)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    top_level_classes = [node.name for node in tree.body if isinstance(node, ast.ClassDef)]
    top_level_functions = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]

    assert top_level_classes == []
    assert top_level_functions.count("__getattr__") == 1
    assert all("greedy" not in name and "optimization" not in name for name in top_level_functions)
    assert callable(benchmark.generate_config)
    assert callable(benchmark.make_greedy_agent)
    assert callable(benchmark.make_optimization_agent)
