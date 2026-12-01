"""Hand-computable, solver-free diagnostics for energy environments."""

from pathlib import Path

import numpy as np
import pytest

from conftest import load_environment_module


def scalar(value):
    return value.detach().cpu().item() if hasattr(value, "detach") else float(value)


def test_one_region_generation_expansion_balance_and_cost(fixture_root):
    module = load_environment_module(
        "Generation and Transmission Expansion Planning(GTEPEnv)"
    )
    env = module.Generator_transmission_expansion_env(
        "Capacity-Expansion",
        config_file=str(fixture_root / "energy" / "gtep_one_region.json"),
        device="cpu",
    )
    env.reset(seed=1)

    # Normalized zero maps to one of the two installable units: capacity 10,
    # installation cost 3, demand 5, and therefore no violation.
    _obs, returned_reward, terminated, truncated, _ = env.step(
        np.array([0.0], dtype=np.float32)
    )
    assert env.state["num_gen"]["g", "r"] == 1
    assert env.reward == pytest.approx(-3.0)
    assert env.cost == pytest.approx(0.0)
    assert scalar(returned_reward) == pytest.approx(-3.0)
    assert bool(scalar(terminated))
    assert not bool(scalar(truncated))


def test_generation_reset_exposes_first_period_demand(fixture_root):
    module = load_environment_module(
        "Generation and Transmission Expansion Planning(GTEPEnv)"
    )
    env = module.Generator_transmission_expansion_env(
        "Capacity-Expansion",
        config_file=str(fixture_root / "energy" / "gtep_one_region.json"),
        device="cpu",
    )
    env.reset(seed=1)
    assert env.state["Dem"]["r", 0] == pytest.approx(5.0)


@pytest.fixture()
def one_bus_grid(fixture_root):
    module = load_environment_module("Grid Integrated Energy Storage (GridStorageEnv)")
    return module.BatteryOperationEnv(
        "Battery-v0",
        config_file=str(fixture_root / "energy" / "grid_one_bus.json"),
        device="cpu",
    )


def test_one_bus_grid_exact_balance_soc_reward_and_termination(one_bus_grid):
    env = one_bus_grid
    env.reset(seed=2)
    # Physical action (generation, charge, discharge, shed) = (5, 0, 0, 0).
    action = np.array([0.0, -1.0, -1.0, -1.0], dtype=np.float32)
    _obs, returned_reward, terminated, truncated, _ = env.step(action)

    np.testing.assert_allclose(env.E, [5.0])
    np.testing.assert_allclose(env.slack, [0.0])
    assert env.cost == pytest.approx(0.0)
    assert env.reward == pytest.approx(-2.0)  # one constant generator-cost term
    assert scalar(returned_reward) == pytest.approx(-2.0)
    assert not bool(scalar(terminated))
    assert not bool(scalar(truncated))

    _obs, _reward, terminated, _truncated, _ = env.step(
        np.array([0.4, -1.0, -1.0, -1.0], dtype=np.float32)
    )
    assert bool(scalar(terminated))


def test_grid_returned_state_contains_next_period_demand(one_bus_grid):
    env = one_bus_grid
    env.reset(seed=2)
    env.step(np.array([0.0, -1.0, -1.0, -1.0], dtype=np.float32))
    assert env.state["demand_window"][1][0] == pytest.approx(7.0)
    assert env.state["tau"] == pytest.approx(1.0)


def test_unit_commitment_cost_is_per_step(repo_root, monkeypatch):
    module = load_environment_module("UnitCommitment")
    env = module.UnitCommitmentMasterEnv(
        "UC-v0",
        config_file=str(
            repo_root / "environments" / "envs" / "UnitCommitment" / "unit_commitment_config.json"
        ),
        device="cpu",
    )
    env.reset(seed=4)
    monkeypatch.setattr(env, "_compute_cost", lambda *_args: 2.0)
    action = np.concatenate([env.u.copy(), env.p.copy()])

    env.step(action)
    first_cost = env.cost
    env.step(action)
    second_cost = env.cost

    assert first_cost == pytest.approx(2.0)
    assert second_cost == pytest.approx(2.0)
