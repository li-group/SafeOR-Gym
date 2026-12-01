"""Physical energy transitions use episode truth rather than forecast views."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from conftest import load_environment_module


TRUTH = np.array([11.0, 22.0, 33.0])
GTEP_DIRECTORY = "Generation and Transmission Expansion Planning(GTEPEnv)"


def _write_config(tmp_path, name, config):
    path = tmp_path / name
    path.write_text(json.dumps(config), encoding="utf-8")
    return str(path)


def _make_uc(tmp_path, forecast_mode):
    root = Path(__file__).resolve().parents[2]
    config = json.loads(
        (root / "environments" / "envs" / "UnitCommitment" / "unit_commitment_config.json")
        .read_text(encoding="utf-8")
    )
    config["common"].update(
        {
            "T": 3,
            "forecast_length": 3,
            "model_type": "deterministic",
            "forecast_mode": forecast_mode,
            "forecast_known_steps": 3 if forecast_mode == "deterministic" else 1,
            "forecast_noise_std": 25.0,
            "forecast_bias": 0.0,
            "deterministic_demand": [[value] for value in TRUTH],
        }
    )
    config["UC-v0"]["deterministic_demand"] = [[value] for value in TRUTH]
    module = load_environment_module("UnitCommitment")
    env = module.UnitCommitmentMasterEnv(
        "UC-v0",
        config_file=_write_config(tmp_path, f"uc-{forecast_mode}.json", config),
        device="cpu",
        seed=17,
    )
    env.reset(seed=17)
    return env


def _make_gtep(tmp_path, forecast_mode):
    config = {
        "env_init_cfgs": {
            "action_sample": {"addgen": {"g": {"r": 0}}, "powflow": {}},
            "T": 3,
            "window_len": 3,
            "gencap": {"g": 10},
            "maxgen": {"g": {"r": 2}},
            "tlcap": {},
            "installcost": {"generators": {"g": 3}, "transmission": {}},
            "demand": {"r": {str(period + 1): value for period, value in enumerate(TRUTH)}},
            "forecast_mode": forecast_mode,
            "forecast_known_steps": 3 if forecast_mode == "deterministic" else 1,
            "forecast_noise_std": 25.0,
            "forecast_bias": 0.0,
        }
    }
    module = load_environment_module(GTEP_DIRECTORY)
    env = module.Generator_transmission_expansion_env(
        "Capacity-Expansion",
        config_file=_write_config(tmp_path, f"gtep-{forecast_mode}.json", config),
        device="cpu",
        seed=17,
    )
    env.reset(seed=17)
    return env


def _run_uc(env, *, mutate_forecast):
    action = np.zeros(2 * env.num_gen, dtype=np.float32)
    transitions = []
    for period, expected_demand in enumerate(TRUTH):
        if mutate_forecast:
            env.D_forecast[:] = 900.0 + period
        actual_demand = env.exogenous.at(period)["demand"]
        np.testing.assert_array_equal(actual_demand, [expected_demand])

        _state, returned_reward, terminated, _truncated, _info = env.step(action)
        expected_reward = -(
            np.sum(env.c) + env.C_RP * env.R + env.C_LS * expected_demand
        )
        assert env.reward == pytest.approx(expected_reward)
        assert env.cost == pytest.approx(0.0)
        assert float(returned_reward) == pytest.approx(expected_reward)
        assert bool(terminated) is (period == len(TRUTH) - 1)
        transitions.append((env.reward, env.cost))
    np.testing.assert_array_equal(env.actual_truth[:, 0], TRUTH)
    return np.asarray(transitions)


def _run_gtep(env, *, mutate_forecast):
    action = np.array([-1.0], dtype=np.float32)
    transitions = []
    for period, expected_demand in enumerate(TRUTH):
        if mutate_forecast:
            for region in env.regions:
                for lead in range(env.window_len):
                    env.state["Dem"][region, lead] = 900.0 + lead
        actual_demand = env.exogenous.at(period)["demand"]
        np.testing.assert_array_equal(actual_demand, [expected_demand])

        _state, returned_reward, terminated, _truncated, _info = env.step(action)
        expected_cost = env.D * expected_demand**2 + env.P
        assert env.reward == pytest.approx(0.0)
        assert env.cost == pytest.approx(expected_cost)
        assert float(returned_reward) == pytest.approx(-expected_cost)
        assert bool(terminated) is (period == len(TRUTH) - 1)
        transitions.append((env.reward, env.cost))
    np.testing.assert_array_equal(env.actual_truth[:, 0], TRUTH)
    return np.asarray(transitions)


def test_uc_transition_uses_episode_truth_when_every_public_forecast_slot_is_mutated(tmp_path):
    baseline = _make_uc(tmp_path, "deterministic")
    adversarial = _make_uc(tmp_path, "deterministic")

    baseline_trace = _run_uc(baseline, mutate_forecast=False)
    adversarial_trace = _run_uc(adversarial, mutate_forecast=True)

    np.testing.assert_array_equal(adversarial_trace, baseline_trace)


def test_gtep_transition_uses_episode_truth_when_every_public_forecast_slot_is_mutated(tmp_path):
    baseline = _make_gtep(tmp_path, "deterministic")
    adversarial = _make_gtep(tmp_path, "deterministic")

    baseline_trace = _run_gtep(baseline, mutate_forecast=False)
    adversarial_trace = _run_gtep(adversarial, mutate_forecast=True)

    np.testing.assert_array_equal(adversarial_trace, baseline_trace)


def test_gtep_standalone_demand_cost_uses_current_truth_period(tmp_path):
    env = _make_gtep(tmp_path, "deterministic")
    for region in env.regions:
        for lead in range(env.window_len):
            env.state["Dem"][region, lead] = 900.0 + lead
    env.pens_step = {key: 0 for key in env.env_spec_log}
    action = env.sanitize_action(np.array([-1.0], dtype=np.float32))

    cost = env.compute_cost_demand_satisfaction(action)

    assert cost == pytest.approx(env.D * TRUTH[0] ** 2 + env.P)
    assert env.t == 0


@pytest.mark.parametrize("family", ["uc", "gtep"])
def test_energy_native_rewards_and_costs_do_not_depend_on_forecast_mode(tmp_path, family):
    make_env = _make_uc if family == "uc" else _make_gtep
    run = _run_uc if family == "uc" else _run_gtep
    deterministic = make_env(tmp_path, "deterministic")
    stochastic = make_env(tmp_path, "unbiased")

    if family == "uc":
        assert not np.array_equal(deterministic.D_forecast, stochastic.D_forecast)
    else:
        deterministic_window = [
            deterministic.state["Dem"][region, lead]
            for region in deterministic.regions
            for lead in range(deterministic.window_len)
        ]
        stochastic_window = [
            stochastic.state["Dem"][region, lead]
            for region in stochastic.regions
            for lead in range(stochastic.window_len)
        ]
        assert not np.array_equal(deterministic_window, stochastic_window)

    deterministic_trace = run(deterministic, mutate_forecast=False)
    stochastic_trace = run(stochastic, mutate_forecast=False)
    np.testing.assert_allclose(stochastic_trace, deterministic_trace)
