"""Twelve-period seeded random-policy smoke tests for every environment family."""

from __future__ import annotations

import importlib.util
import json
import sys

import numpy as np
import pytest

from algorithms.random_agents.base import RandomAgent
from algorithms.random_agents.diagnostics import as_float, as_numpy
from conftest import environment_import_path, load_environment_module
from environments.config_generators.energy import (
    generate_gtep_config,
    generate_grid_storage_config,
    generate_unit_commitment_config,
)
from environments.config_generators.network import (
    generate_rtn_config,
    generate_stn_config,
    generate_supply_chain_config,
)


def _write(tmp_path, name, config):
    path = tmp_path / name
    path.write_text(json.dumps(config), encoding="utf-8")
    return str(path)


def _load_process_benchmark(directory):
    with environment_import_path(directory) as env_dir:
        name = "safeor_moderate_" + str(abs(hash(directory)))
        spec = importlib.util.spec_from_file_location(name, env_dir / "benchmark.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module


def _make_environment(case, tmp_path):
    directory, class_name, env_id, generator_kind = case
    module = load_environment_module(directory)
    cls = getattr(module, class_name)

    if generator_kind == "gtep":
        path = _write(tmp_path, "gtep_m.json", generate_gtep_config("m", seed=31))
        return cls(env_id, config_file=path, device="cpu")
    if generator_kind == "grid":
        path = _write(tmp_path, "grid_m.json", generate_grid_storage_config("m", seed=31))
        return cls(env_id, config_file=path, device="cpu")
    if generator_kind == "uc":
        path = _write(tmp_path, "uc_m.json", generate_unit_commitment_config("m", seed=31))
        return cls(env_id, config_file=path, device="cpu")
    if generator_kind == "rtn":
        path = _write(tmp_path, "rtn_m.json", generate_rtn_config("m", seed=31))
        return cls(env_id, config_file=path, device="cpu")
    if generator_kind == "stn":
        path = _write(tmp_path, "stn_m.json", generate_stn_config("m", seed=31))
        return cls(env_id, config_file=path, device="cpu")
    if generator_kind == "supply":
        path = _write(tmp_path, "supply_m.json", generate_supply_chain_config("m", seed=31))
        return cls(env_id, config_file=path, device="cpu")

    benchmark = _load_process_benchmark(directory)
    generator = getattr(benchmark, generator_kind)
    path = _write(tmp_path, f"{class_name}_m.json", generator("m", seed=31))
    return cls(env_id, config_file=path, device="cpu")


CASES = [
    ("Generation and Transmission Expansion Planning(GTEPEnv)", "Generator_transmission_expansion_env", "Capacity-Expansion", "gtep"),
    ("Grid Integrated Energy Storage (GridStorageEnv)", "BatteryOperationEnv", "Battery-v0", "grid"),
    ("UnitCommitment", "UnitCommitmentMasterEnv", "UC-v0", "uc"),
    ("Resource Task Network", "RTNEnv", "generated", "rtn"),
    ("State Task Network", "STNEnv", "generated", "stn"),
    ("Multi-Echelon Supply Chain (InvMgmtEnv)", "InvMgmtEnv", "generated", "supply"),
    ("Production Scheduling in Air Separation Unit (ASUEnv)", "ASUEnv", "ASU1", "generate_asu_config"),
    ("Integrated scheduling and maintenance (SchedMaintEnv)", "GASU", "GASU-v0", "generate_gasu_config"),
    ("Multiperiod Blending Problem(BlendingEnv)", "BlendEnv", "Blending-simple", "generate_blending_config"),
]


@pytest.mark.parametrize("case", CASES, ids=[case[1] for case in CASES])
def test_moderate_seeded_random_rollout(case, tmp_path):
    """A generated m instance must survive its full nominal horizon on CPU."""

    env = _make_environment(case, tmp_path)
    observation, _ = env.reset(seed=47)
    observation = as_numpy(observation)
    initial_shape = observation.shape
    agent = RandomAgent(env.action_space, seed=53)
    transitions = 0

    for _ in range(12):
        action = agent.act(observation)
        assert env.action_space.contains(action)
        next_observation, returned, terminated, truncated, _ = env.step(action)
        next_observation = as_numpy(next_observation)
        assert next_observation.shape == initial_shape
        assert np.all(np.isfinite(next_observation))
        assert np.isfinite(as_float(returned))
        assert np.isfinite(float(env.reward))
        assert np.isfinite(float(env.cost)) and float(env.cost) >= 0.0
        assert as_float(returned) == pytest.approx(float(env.reward) - float(env.cost))
        transitions += 1
        observation = next_observation
        if bool(as_float(terminated)) or bool(as_float(truncated)):
            break

    assert transitions == 12
    env.close()
