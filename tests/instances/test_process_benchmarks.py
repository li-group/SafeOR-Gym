"""Generated process-family benchmark and policy contracts."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import environment_import_path, load_environment_module
from environments.config_generators import DIFFICULTIES


ASU = "Production Scheduling in Air Separation Unit (ASUEnv)"
GASU = "Integrated scheduling and maintenance (SchedMaintEnv)"
BLEND = "Multiperiod Blending Problem(BlendingEnv)"


def _load_benchmark_module(directory):
    with environment_import_path(directory) as env_dir:
        name = "safeor_benchmark_" + str(abs(hash(directory)))
        spec = importlib.util.spec_from_file_location(name, env_dir / "benchmark.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module


@pytest.mark.parametrize("directory, generator_name", [
    (ASU, "generate_asu_config"),
    (GASU, "generate_gasu_config"),
    (BLEND, "generate_blending_config"),
])
def test_each_process_generator_covers_the_full_difficulty_ladder(directory, generator_name):
    module = _load_benchmark_module(directory)
    generator = getattr(module, generator_name)
    for difficulty in DIFFICULTIES:
        first = generator(difficulty, seed=19)
        second = generator(difficulty, seed=19)
        assert first == second
        assert json.dumps(first)
        if directory == BLEND:
            metadata = first["env_init_cfgs"]["benchmark"]
        else:
            metadata = first["benchmark"]
        assert metadata["difficulty"] == difficulty
        assert metadata["episode_horizon"] == DIFFICULTIES[difficulty].episode_horizon
        assert metadata["forecast_horizon"] == max(DIFFICULTIES[difficulty].forecast_horizon, 1)
        assert metadata["known_steps"] == DIFFICULTIES[difficulty].exact_lookahead


def test_xxs_and_m_process_instances_have_seeded_cpu_transitions(tmp_path):
    cases = [
        (ASU, "ASUEnv", "generate_asu_config", "ASU1", "greedy_asu_action"),
        (GASU, "GASU", "generate_gasu_config", "GASU-v0", "greedy_gasu_action"),
        (BLEND, "BlendEnv", "generate_blending_config", "Blending-simple", "greedy_blending_action"),
    ]
    for directory, class_name, generator_name, env_id, greedy_name in cases:
        module = _load_benchmark_module(directory)
        config = getattr(module, generator_name)("xxs", seed=7)
        config_path = tmp_path / (class_name + ".json")
        config_path.write_text(json.dumps(config), encoding="utf-8")
        env_module = load_environment_module(directory)
        env = getattr(env_module, class_name)(env_id, config_file=str(config_path), device="cpu")
        observation, _ = env.reset(seed=7)
        action = getattr(module, greedy_name)(env, observation)
        assert env.action_space.contains(np.asarray(action))
        next_observation, returned, terminated, truncated, _ = env.step(action)
        assert np.isfinite(float(returned.detach().cpu().item() if hasattr(returned, "detach") else returned))
        assert not bool(truncated.detach().cpu().item() if hasattr(truncated, "detach") else truncated)
        if hasattr(next_observation, "device"):
            assert next_observation.device.type == "cpu"
        assert int(env.T) == DIFFICULTIES["xxs"].episode_horizon
        env.close()


def test_moderate_generated_instances_roll_out_on_cpu():
    cases = [
        (ASU, "ASUEnv", "ASU1"),
        (GASU, "GASU", "GASU-v0"),
        (BLEND, "BlendEnv", "Blending-simple"),
    ]
    for directory, class_name, env_id in cases:
        env_module = load_environment_module(directory)
        env = getattr(env_module, class_name)(env_id, difficulty="m", seed=23, device="cpu")
        observation, _ = env.reset(seed=23)
        for _ in range(min(12, int(env.T))):
            action = env.action_space.sample()
            observation, returned, terminated, truncated, _ = env.step(action)
            assert np.isfinite(float(returned.detach().cpu().item() if hasattr(returned, "detach") else returned))
            if bool(terminated.detach().cpu().item() if hasattr(terminated, "detach") else terminated):
                break
        if hasattr(observation, "device"):
            assert observation.device.type == "cpu"
        env.close()


@pytest.mark.parametrize("directory, class_name, generator_name, env_id, forecast_key", [
    (ASU, "ASUEnv", "generate_asu_config", "ASU1", "electricity_prices"),
    (GASU, "GASU", "generate_gasu_config", "GASU-v0", "demand"),
])
def test_biased_process_forecast_keeps_next_period_exact(directory, class_name, generator_name, env_id, forecast_key, tmp_path):
    module = _load_benchmark_module(directory)
    config = getattr(module, generator_name)("m", seed=11, forecast_mode="biased", bias=2.0, noise_std=0.0)
    config_path = tmp_path / (class_name + "_forecast.json")
    config_path.write_text(json.dumps(config), encoding="utf-8")
    env_module = load_environment_module(directory)
    env = getattr(env_module, class_name)(env_id, config_file=str(config_path), device="cpu")
    env.reset(seed=11)
    metadata = config["benchmark"]
    profile = metadata["price_profile"] if forecast_key == "electricity_prices" else metadata["demand_profile"]
    first = float(np.asarray(env.state[forecast_key]).reshape(-1)[0])
    expected_first = float(profile[0]) if forecast_key == "electricity_prices" else float(profile[0])
    assert first == pytest.approx(expected_first)
    env.step(np.zeros(env.action_space.shape, dtype=np.float32))
    current = float(np.asarray(env.state[forecast_key]).reshape(-1)[0])
    assert current == pytest.approx(float(profile[1]))
    if len(profile) > 2:
        farther = float(np.asarray(env.state[forecast_key]).reshape(-1)[1])
        assert farther == pytest.approx(float(profile[2]) + 2.0)
    env.close()


def test_blending_biased_forecast_keeps_next_period_availability_exact(tmp_path):
    module = _load_benchmark_module(BLEND)
    config = module.generate_blending_config("m", seed=13, forecast_mode="biased", bias=2.0, noise_std=0.0)
    path = tmp_path / "blending_forecast.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    env_module = load_environment_module(BLEND)
    env = env_module.BlendEnv("Blending-simple", config_file=str(path), device="cpu")
    env.reset(seed=13)
    profile = config["env_init_cfgs"]["benchmark"]["supply_profile"]
    assert env.state["sources_avail"]["s1"]["0"] == pytest.approx(profile[0])
    env.step(np.full(env.action_space.shape, -1.0, dtype=np.float32))
    assert env.state["sources_avail"]["s1"]["0"] == pytest.approx(profile[1])
    assert env.state["sources_avail"]["s1"]["1"] == pytest.approx(profile[2] + 2.0)
    env.close()
