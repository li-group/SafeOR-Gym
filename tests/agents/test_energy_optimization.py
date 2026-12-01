"""Solver-status and adapter contracts that do not require a Gurobi license."""

from types import SimpleNamespace

import numpy as np
import pytest

from algorithms.optimization_agents import energy_common as adapters
from algorithms.optimization_agents.gtep_agent import GTEPOptimizationAgent, optimize_gtep
from algorithms.optimization_agents.grid_storage_agent import GridStorageOptimizationAgent
from algorithms.optimization_agents.unit_commitment_agent import UnitCommitmentOptimizationAgent
from algorithms.optimization_agents import gtep_agent as gtep_family
from algorithms.optimization_agents import grid_storage_agent as grid_family
from algorithms.optimization_agents import unit_commitment_agent as uc_family


if adapters.TerminationCondition is None:
    # This suite exercises proxy logic without requiring Pyomo's optional
    # parser dependencies or a solver installation.
    adapters.TerminationCondition = SimpleNamespace(
        optimal="optimal", feasible="feasible", infeasible="infeasible"
    )


def _result(termination):
    return SimpleNamespace(solver=SimpleNamespace(termination_condition=termination))


def test_validate_optimal_status_rejects_nonoptimal_results():
    adapters.validate_optimal_status(_result(adapters.TerminationCondition.optimal))
    with pytest.raises(RuntimeError, match="did not reach an optimal"):
        adapters.validate_optimal_status(_result(adapters.TerminationCondition.feasible))


@pytest.mark.parametrize("family", ["gtep", "grid_storage", "unit_commitment"])
def test_each_energy_adapter_defaults_to_gurobi_and_checks_status(monkeypatch, family):
    calls = []

    class FakeSolver:
        def solve(self, _model, **_kwargs):
            calls.append("solve")
            return _result(adapters.TerminationCondition.optimal)

    def fake_factory(name):
        calls.append(name)
        return FakeSolver()

    fake_module = SimpleNamespace(
        optimal_simulation=lambda _env, solver, **kwargs: (
            solver.solve(None, tee=kwargs["tee"]),
            np.array([[0.0, 1.0]], dtype=np.float32),
        )[1]
    )
    monkeypatch.setattr(adapters, "SolverFactory", fake_factory)
    monkeypatch.setattr(adapters, "load_full_space_module", lambda _family: fake_module)

    actions = adapters.solve_energy(family, object())
    assert actions.shape == (1, 2)
    assert calls == ["gurobi", "solve"]


def test_energy_adapter_surfaces_nonoptimal_solver_result(monkeypatch):
    class FakeSolver:
        def solve(self, _model, **_kwargs):
            return _result(adapters.TerminationCondition.infeasible)

    fake_module = SimpleNamespace(
        optimal_simulation=lambda _env, solver, **kwargs: solver.solve(None, tee=kwargs["tee"])
    )
    monkeypatch.setattr(adapters, "SolverFactory", lambda _name: FakeSolver())
    monkeypatch.setattr(adapters, "load_full_space_module", lambda _family: fake_module)

    with pytest.raises(RuntimeError, match="did not reach an optimal"):
        adapters.solve_energy("gtep", object())


@pytest.mark.parametrize(
    "family,agent_type,action_size",
    [
        ("gtep", GTEPOptimizationAgent, 2),
        ("grid_storage", GridStorageOptimizationAgent, 4),
        ("unit_commitment", UnitCommitmentOptimizationAgent, 5),
    ],
)
def test_family_optimizers_default_to_shared_bridge_and_take_first_action(
    monkeypatch, family, agent_type, action_size
):
    from types import SimpleNamespace

    from gymnasium import spaces

    if family == "gtep":
        legacy_env = SimpleNamespace(
            action_space=spaces.Box(-1.0, 1.0, shape=(action_size,), dtype=np.float32),
            mapping_act=[(0, ("addgen", "g0", "r0")), (1, ("addgen", "g1", "r0"))],
        )
    elif family == "grid_storage":
        legacy_env = SimpleNamespace(
            action_space=spaces.Box(-1.0, 1.0, shape=(action_size,), dtype=np.float32),
            G=1,
            N=1,
            Generators=["g0"],
            Buses=["b0"],
        )
    else:
        raw_space = spaces.Dict(
            {
                "on_off": spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32),
                "power": spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32),
                "angle": spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32),
            }
        )
        legacy_env = SimpleNamespace(
            action_space=spaces.Box(-1.0, 1.0, shape=(action_size,), dtype=np.float32),
            raw_action_space=raw_space,
            num_gen=2,
            num_bus=2,
            env_id="UC-v1",
        )
    formal_env = SimpleNamespace(
        action_space=legacy_env.action_space,
        legacy_env=legacy_env,
    )

    calls = []

    def fake_solve(selected_family, selected_env, *, solver, tee):
        calls.append((selected_family, selected_env, solver, tee))
        return np.array([[0.25] * action_size, [-0.25] * action_size], dtype=np.float32)

    monkeypatch.setattr(adapters, "solve_causal_energy", fake_solve)
    agent = agent_type(formal_env, solver="test-solver", tee=True)
    selected = agent.act(np.zeros(1, dtype=np.float32))

    np.testing.assert_array_equal(selected, np.full(action_size, 0.25, dtype=np.float32))
    assert calls == [(family, legacy_env, "test-solver", True)]

    callback_agent = agent_type(
        formal_env,
        lambda _observation: {"action": np.full(action_size, -0.5, dtype=np.float32)},
    )
    np.testing.assert_array_equal(
        callback_agent.act(None), np.full(action_size, -0.5, dtype=np.float32)
    )
    assert len(calls) == 1


def test_generic_energy_optimizer_remains_constructible(monkeypatch):
    from types import SimpleNamespace

    from gymnasium import spaces

    env = SimpleNamespace(
        action_space=spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32),
    )
    monkeypatch.setattr(
        adapters,
        "solve_causal_energy",
        lambda _family, _env, **_kwargs: np.array([[0.0, 0.5]], dtype=np.float32),
    )
    agent = adapters.EnergyOptimizationAgent(env, "gtep")
    np.testing.assert_array_equal(agent.act(None), [0.0, 0.5])


@pytest.mark.parametrize(
    "module,helper,family",
    [
        (gtep_family, optimize_gtep, "gtep"),
        (grid_family, grid_family.optimize_grid_storage, "grid_storage"),
        (uc_family, uc_family.optimize_unit_commitment, "unit_commitment"),
    ],
)
def test_family_optimization_helpers_return_full_plan_without_adapter_validation(
    monkeypatch, module, helper, family
):
    plan = np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32)
    calls = []
    env = SimpleNamespace(legacy_env=object())

    def fake_solve(selected_family, selected_env, *, solver, tee):
        calls.append((selected_family, selected_env, solver, tee))
        return plan

    monkeypatch.setattr(module, "solve_energy", fake_solve)
    selected = helper(env, solver="test", tee=True)
    assert selected is plan
    assert calls == [(family, env.legacy_env, "test", True)]
