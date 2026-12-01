"""Episode-fixed external profiles for the process environments."""

from __future__ import annotations

import importlib.util
import json
import sys

import numpy as np
import pytest

from conftest import environment_import_path, load_environment_module


CASES = [
    (
        "Production Scheduling in Air Separation Unit (ASUEnv)",
        "ASUEnv",
        "ASU1",
    ),
    (
        "Integrated scheduling and maintenance (SchedMaintEnv)",
        "GASU",
        "GASU-v0",
    ),
    (
        "Multiperiod Blending Problem(BlendingEnv)",
        "BlendEnv",
        "Blending-simple",
    ),
]


def _make_env(case, *, seed, mode, noise_std=0.0):
    directory, class_name, env_id = case
    module = load_environment_module(directory)
    env_class = getattr(module, class_name)
    return env_class(
        env_id,
        difficulty="m",
        seed=seed,
        forecast_mode=mode,
        forecast_bias=2.0,
        forecast_noise_std=noise_std,
        device="cpu",
    )


def _load_benchmark_module(directory):
    name = "safeor_episode_benchmark_" + "_".join(
        directory.replace("(", "_").replace(")", "_").split()
    )
    with environment_import_path(directory) as env_dir:
        spec = importlib.util.spec_from_file_location(name, env_dir / "benchmark.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module


def _forecast_view(case, env):
    directory = case[0]
    if directory == CASES[0][0]:
        return (
            env.state["electricity_prices"].copy(),
            env.state["demand"].copy(),
        )
    if directory == CASES[1][0]:
        return (
            env.state["electricity_price"].copy(),
            env.state["demand"].copy(),
        )
    source = env.sources[0]
    demand = env.demands[0]
    return (
        np.asarray(
            [env.state["sources_avail"][source][str(i)] for i in range(env.window_len)]
        ),
        np.asarray(
            [env.state["demands_avail"][demand][str(i)] for i in range(env.window_len)]
        ),
    )


def _refresh_forecast(case, env):
    directory = case[0]
    if directory == CASES[0][0]:
        env._update_benchmark_forecast()
    elif directory == CASES[1][0]:
        env.update_information_state()
    else:
        env._update_forecast_schedule()


def _assert_exact_first_and_biased_tail(case, env):
    truth = env._episode_exogenous.series
    if case[0] == CASES[0][0]:
        forecast_price, forecast_demand = _forecast_view(case, env)
        offsets = np.r_[0.0, np.full(env.forecast_horizon - 1, 2.0)]
        np.testing.assert_allclose(
            forecast_price,
            truth["price"][: env.forecast_horizon] + offsets,
        )
        np.testing.assert_allclose(
            forecast_demand,
            (truth["demand"][: env.forecast_horizon] + offsets[:, None]).T,
        )
        horizon = env.forecast_horizon
    elif case[0] == CASES[1][0]:
        forecast_price, forecast_demand = _forecast_view(case, env)
        offsets = np.asarray([0.0] + [2.0] * (env.state_horizon - 1))
        np.testing.assert_allclose(
            forecast_price,
            truth["price"][: env.state_horizon] + offsets,
        )
        np.testing.assert_allclose(
            forecast_demand,
            truth["demand"][: env.state_horizon] + offsets,
        )
        horizon = env.state_horizon
    else:
        source = env.sources[0]
        demand = env.demands[0]
        source_truth = truth[f"source:{source}"]
        demand_truth = truth[f"demand:{demand}"]
        forecast_source, forecast_demand = _forecast_view(case, env)
        offsets = np.asarray([0.0] + [2.0] * (env.window_len - 1))
        np.testing.assert_allclose(
            forecast_source,
            source_truth[: env.window_len] + offsets,
        )
        np.testing.assert_allclose(
            forecast_demand,
            demand_truth[: env.window_len] + offsets,
        )
        horizon = env.window_len

    assert horizon > 1
    assert env.forecast_known_steps == 1


@pytest.mark.parametrize("case", CASES)
def test_process_truth_is_episode_fixed_seeded_private_and_mode_independent(case):
    seed = 131
    deterministic = _make_env(case, seed=seed, mode="deterministic")
    biased = _make_env(case, seed=seed, mode="biased")
    try:
        _, info = biased.reset(seed=seed)
        deterministic.reset(seed=seed)
        assert "dict_state" in info
        assert "episode_exogenous" not in info

        exogenous = biased._episode_exogenous
        deterministic_truth = deterministic._episode_exogenous.oracle_snapshot()
        initial_truth = exogenous.oracle_snapshot()
        assert exogenous.horizon >= biased.T
        assert set(initial_truth) == set(deterministic_truth)
        for name, values in initial_truth.items():
            np.testing.assert_array_equal(values, deterministic_truth[name])
            assert not exogenous.series[name].flags.writeable

        _assert_exact_first_and_biased_tail(case, biased)
        first_view = _forecast_view(case, biased)
        _refresh_forecast(case, biased)
        repeated_view = _forecast_view(case, biased)
        for first, repeated in zip(first_view, repeated_view):
            np.testing.assert_array_equal(first, repeated)

        biased.reset(seed=seed)
        replayed_truth = biased._episode_exogenous.oracle_snapshot()
        for name, values in initial_truth.items():
            np.testing.assert_array_equal(values, replayed_truth[name])
        replayed_view = _forecast_view(case, biased)
        for first, repeated in zip(first_view, replayed_view):
            np.testing.assert_array_equal(first, repeated)

        biased.reset(seed=seed + 1)
        next_seed_truth = biased._episode_exogenous.oracle_snapshot()
        for name, values in initial_truth.items():
            np.testing.assert_array_equal(values, next_seed_truth[name])
    finally:
        deterministic.close()
        biased.close()


@pytest.mark.parametrize("case", CASES)
def test_generated_xxs_configuration_profiles_override_difficulty_regeneration(
    case, tmp_path
):
    directory, class_name, env_id = case
    benchmark_module = _load_benchmark_module(directory)
    generator_name = {
        CASES[0][0]: "generate_asu_config",
        CASES[1][0]: "generate_gasu_config",
        CASES[2][0]: "generate_blending_config",
    }[directory]
    config = getattr(benchmark_module, generator_name)("xxs", seed=17)
    metadata = (
        config["env_init_cfgs"]["benchmark"]
        if directory == CASES[2][0]
        else config["benchmark"]
    )

    expected = {}
    if directory == CASES[0][0]:
        expected["price"] = np.full(len(metadata["price_profile"]), 0.37125)
        metadata["price_profile"] = expected["price"].tolist()
        expected["demand"] = np.column_stack(
            [
                np.full(len(values), 0.11 * (index + 1))
                for index, values in enumerate(metadata["demand_profile"].values())
            ]
        )
        metadata["demand_profile"] = {
            product: expected["demand"][:, index].tolist()
            for index, product in enumerate(metadata["demand_profile"])
        }
    elif directory == CASES[1][0]:
        expected["demand"] = np.full(len(metadata["demand_profile"]), 0.7125)
        expected["price"] = np.full(len(metadata["price_profile"]), 1.2375)
        metadata["demand_profile"] = expected["demand"].tolist()
        metadata["price_profile"] = expected["price"].tolist()
    else:
        expected[f"source:s1"] = np.full(len(metadata["supply_profile"]), 1.7125)
        expected[f"demand:p1"] = np.full(len(metadata["demand_profile"]), 0.6125)
        metadata["supply_profile"] = expected["source:s1"].tolist()
        metadata["demand_profile"] = expected["demand:p1"].tolist()

    config_path = tmp_path / f"{class_name}_custom_xxs.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    env_module = load_environment_module(directory)
    env = getattr(env_module, class_name)(
        env_id, config_file=str(config_path), device="cpu"
    )
    try:
        for seed in (17, 18):
            env.reset(seed=seed)
            truth = env._episode_exogenous.oracle_snapshot()
            for name, values in expected.items():
                np.testing.assert_allclose(
                    truth[name], values, rtol=1e-7, atol=1e-7
                )
    finally:
        env.close()


@pytest.mark.parametrize("case", CASES)
def test_sample_on_reset_is_the_explicit_profile_regeneration_opt_in(case):
    env = _make_env(case, seed=29, mode="deterministic")
    try:
        env.benchmark_config["sample_on_reset"] = True
        env.reset(seed=131)
        first_truth = env._episode_exogenous.oracle_snapshot()
        env.reset(seed=132)
        next_truth = env._episode_exogenous.oracle_snapshot()
        assert any(
            not np.array_equal(first_truth[name], next_truth[name])
            for name in first_truth
        )
    finally:
        env.close()


@pytest.mark.parametrize("case", CASES)
def test_forecast_seed_can_change_errors_without_resampling_configured_truth(case):
    env = _make_env(case, seed=29, mode="unbiased", noise_std=0.7)
    try:
        env.reset(seed=83)
        first_truth = env._episode_exogenous.oracle_snapshot()
        first_forecast = _forecast_view(case, env)
        env.reset(seed=84)
        next_truth = env._episode_exogenous.oracle_snapshot()
        next_forecast = _forecast_view(case, env)

        for name, values in first_truth.items():
            np.testing.assert_array_equal(values, next_truth[name])
        assert any(
            not np.array_equal(first, following)
            for first, following in zip(first_forecast, next_forecast)
        )
    finally:
        env.close()


def _corrupt_forecast_slots(case, env):
    sentinel = np.float32(1_000_000.0)
    if case[0] == CASES[0][0]:
        env.state["electricity_prices"][:] = sentinel
        env.state["demand"][:] = sentinel
        env.demand_today[:] = sentinel
    elif case[0] == CASES[1][0]:
        env.state["electricity_price"][:] = sentinel
        env.state["demand"][:] = sentinel
        env.state_price[:] = sentinel
        env.state_demand[:] = sentinel
    else:
        for profiles, value in (
            (env.state["sources_avail"], -float(sentinel)),
            (env.state["demands_avail"], float(sentinel)),
        ):
            for values in profiles.values():
                for period in values:
                    values[period] = value


def _diagnostic_action(case, env):
    if case[0] == CASES[0][0]:
        return np.ones(env.action_space.shape, dtype=np.float32)
    if case[0] == CASES[1][0]:
        compressor_count = len(env.compressors)
        return np.asarray(
            [0.0] * compressor_count
            + [0.5] * compressor_count
            + [0.25],
            dtype=np.float32,
        )
    action = np.full(env.action_space.shape, -1.0, dtype=np.float32)
    for index, path in env.mapping_act:
        if path[0] == "tau":
            action[index] = 1.0
    return action


@pytest.mark.parametrize("case", CASES)
def test_mutating_public_forecast_slots_does_not_change_realized_reward_or_cost(case):
    baseline = _make_env(case, seed=41, mode="biased")
    adversarial = _make_env(case, seed=41, mode="biased")
    try:
        baseline.reset(seed=41)
        adversarial.reset(seed=41)
        if case[0] == CASES[2][0]:
            for env in (baseline, adversarial):
                for source in env.sources:
                    env.state["sources"][source] = env.s_inv_ub[source] - 0.01
        action = _diagnostic_action(case, baseline)

        baseline.step(action.copy())
        _corrupt_forecast_slots(case, adversarial)
        adversarial.step(action.copy())

        assert adversarial.reward == pytest.approx(baseline.reward, rel=1e-7, abs=1e-7)
        assert adversarial.cost == pytest.approx(baseline.cost, rel=1e-7, abs=1e-7)
        if case[0] == CASES[2][0]:
            assert baseline.cost > 0.0
        baseline_truth = baseline._episode_exogenous.oracle_snapshot()
        adversarial_truth = adversarial._episode_exogenous.oracle_snapshot()
        for name, values in baseline_truth.items():
            np.testing.assert_array_equal(values, adversarial_truth[name])
    finally:
        baseline.close()
        adversarial.close()
