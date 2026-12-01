"""Focused contracts for episode-indexed native/formal seeding."""
from __future__ import annotations

import json
import random
import types

import gymnasium as gym
import numpy as np
import pytest
import torch

from environments import seeded_env
from environments.seeded_env import SeededNativeEnv, make_seeded_gymnasium_env


class FakePlan:
    family = "rtn"

    def __init__(self, forecast_offset=500):
        self.forecast_offset = forecast_offset
        self.calls = []

    def to_dict(self):
        return {"family": self.family, "agent": "fake", "forecast_offset": self.forecast_offset}

    def resolve(self, *, split, run_index, episode_index, trial_index, worker_index):
        self.calls.append((split, run_index, episode_index, trial_index, worker_index))
        return {
            "experiment": {"master_seed": 17},
            "learning": {"initialization": run_index + 10, "training_order": run_index + 20},
            "physical_world": {
                "initial_state": episode_index,
                "demand": episode_index + 30,
                "prices": episode_index + 40,
                "parameters": episode_index + 50,
            },
            "information": {"forecast_error": self.forecast_offset + episode_index},
            "execution": {"action_sampling": episode_index + 60},
        }


class FakeNative:
    def __init__(self, *, env_id, config_file, device="cpu", **kwargs):
        self.env_id = env_id
        self.device = device
        with open(config_file, encoding="utf-8") as stream:
            self.config = json.load(stream)
        if self.config.get("fail_constructor"):
            raise RuntimeError("candidate constructor failed")
        constructor_seed = self.config["initial_state"] + 70
        random.seed(constructor_seed)
        np.random.seed(constructor_seed)
        torch.manual_seed(constructor_seed)
        self.resources = tuple(self.config["reactants"])
        action_bound = self.config["action_bound"]
        self.action_space = gym.spaces.Box(
            -action_bound, action_bound, tuple(self.config["action_shape"]), dtype=np.float32
        )
        self.observation_space = gym.spaces.Box(
            -self.config["observation_bound"],
            self.config["observation_bound"],
            tuple(self.config["observation_shape"]),
            dtype=np.float32,
        )
        self.T = 1
        self.t = 0
        self.terminated = False
        self.truncated = False
        self.reward = 0.0
        self.cost = 0.0
        self.env_spec_log = {"calls": 0.0}
        self.closed = False

    def reset(self, seed=None, options=None):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if self.config.get("fail_reset"):
            raise RuntimeError("candidate reset failed")
        self._reset_seed = seed
        self.t = 0
        self.terminated = self.truncated = False
        return np.zeros(self.observation_space.shape, dtype=np.float32), {
            "physical_world": {"secret": 1},
            "public": True,
        }

    def step(self, action):
        self.t = 1
        self.terminated = True
        self.env_spec_log["calls"] += 1
        return (
            np.zeros(self.observation_space.shape, dtype=np.float32),
            0.0,
            True,
            False,
            {"public": True, "physical_world": {"secret": 1}, "future_truth": [9]},
        )

    def render(self):
        return None

    def close(self):
        self.closed = True


def _fake_config(family, difficulty, seeds, base_config, forecast_kwargs):
    initial = seeds["physical_world"]["initial_state"]
    resources = ("z_raw", "a_raw") if initial != 90 else ("z_raw", "b_raw")
    return {
        "reactants": {name: {"X0": 1.0} for name in resources},
        "initial_state": initial,
        "forecast_seed": seeds["information"]["forecast_error"],
        "observation_shape": [2] if initial == 91 else [1],
        "action_shape": [2] if initial == 92 else [1],
        "observation_bound": 10.0 + initial / 1000.0,
        "action_bound": 0.5 if initial == 94 else 1.0,
        "fail_constructor": initial == 99,
        "fail_reset": initial == 93,
    }


@pytest.fixture
def fake_composer(monkeypatch):
    monkeypatch.setattr(seeded_env, "_generate_seeded_config", _fake_config)


def _static_seeds():
    return FakePlan().resolve(
        split="train", run_index=0, episode_index=0, trial_index=0, worker_index=0
    )


def _make_native(plan=None, **kwargs):
    if plan is not None:
        kwargs["seed_plan"] = plan
    elif "seed_config" not in kwargs:
        kwargs["seed_plan"] = FakePlan()
    return SeededNativeEnv(
        FakeNative, "rtn-v0", family="rtn", **kwargs
    )


def test_native_reset_stream_rebuilds_and_keeps_private_manifest(fake_composer):
    plan = FakePlan()
    env = _make_native(plan)
    prototype = env._runtime.current.native
    cohort_space = env.observation_space
    assert np.all(np.isneginf(cohort_space.low))
    assert np.all(np.isposinf(cohort_space.high))
    assert env._runtime.next_index == 0

    observation, info = env.reset()
    assert info == {"episode_index": 0}
    assert observation.shape == (1,)
    assert prototype.closed
    assert env._runtime.current.native is not prototype
    first_native_bound = env._runtime.current.native.observation_space.high[0]
    assert env._runtime.current.native._reset_seed == 500
    assert list(env.resources) == ["z_raw", "a_raw"]
    assert env.env_spec_log["calls"] == 0.0

    _, next_info = env.reset()
    assert next_info == {"episode_index": 1}
    second_native_bound = env._runtime.current.native.observation_space.high[0]
    assert second_native_bound != first_native_bound
    assert env.observation_space is cohort_space
    assert np.all(np.isneginf(env.observation_space.low))
    assert np.all(np.isposinf(env.observation_space.high))
    step_info = env.step(0)[-1]
    assert step_info == {"public": True}
    assert env.seed_manifest["family"] == "rtn"
    assert env.seed_manifest["episode_index"] == 1
    assert len(env.seed_manifest["config_sha256"]) == 64
    assert isinstance(
        env.seed_manifest["seed_capabilities"]["physical_world"]["prices"]["paths"],
        list,
    )
    json.dumps(env.seed_manifest, allow_nan=False)
    env.close()
    assert env.seed_manifest["episode_index"] == 1


@pytest.mark.parametrize(
    ("episode_index", "message"),
    [
        (90, "topology"), (91, "observation-space schema"),
        (92, "action-space schema"), (94, "action-space schema"),
        (99, "constructor"),
    ],
)
def test_failed_candidate_leaves_live_environment_untouched(
    fake_composer, episode_index, message
):
    env = _make_native()
    old = env._runtime.current.native
    old_manifest = env.seed_manifest
    with pytest.raises((ValueError, RuntimeError), match=message):
        env.reset(seed=episode_index)
    assert env._runtime.current.native is old
    assert not old.closed
    assert env.seed_manifest == old_manifest
    assert env._runtime.next_index == 0
    env.close()


def test_reset_failure_and_fixed_panel_preserve_stream_position(fake_composer):
    env = _make_native(episode_indices=[5, 9])
    first, info = env.reset()
    assert info == {"episode_index": 5}
    current = env._runtime.current.native
    with pytest.raises(RuntimeError, match="candidate reset"):
        env.reset(seed=93)
    assert env._runtime.current.native is current
    assert not current.closed
    assert env.seed_manifest["episode_index"] == 5

    assert env.reset()[1] == {"episode_index": 9}
    assert env.reset(seed=5)[1] == {"episode_index": 5}
    assert env.reset()[1] == {"episode_index": 9}
    env.close()


def test_rng_isolation_and_forecast_seed_independence(fake_composer):
    def draw_triplet():
        return random.random(), float(np.random.random()), float(torch.rand(()).item())

    results = []
    for forecast_offset in (111, 999):
        random.seed(1234)
        np.random.seed(1234)
        torch.manual_seed(1234)
        expected = draw_triplet()
        random.seed(1234)
        np.random.seed(1234)
        torch.manual_seed(1234)
        env = _make_native(FakePlan(forecast_offset))
        assert draw_triplet() == expected  # prototype construction is isolated too
        random.seed(1234)
        np.random.seed(1234)
        torch.manual_seed(1234)
        env.reset()
        results.append(draw_triplet())
        env.close()
    assert results[0] == results[1]


def test_seed_stream_snapshot_is_bounded_and_restores_only_at_boundary(fake_composer):
    seeds = _static_seeds()
    env = _make_native(seed_config=seeds)
    env.reset()
    state = env.state_dict()
    assert state["next_index"] == 1
    assert "seed_plan_materialized" in state
    assert "resolved_episodes" not in state["seed_plan_materialized"]
    with pytest.raises(RuntimeError, match="episode boundaries"):
        env.load_state_dict(state)

    restored = _make_native(seed_config=seeds)
    restored.load_state_dict(state)
    assert restored.reset()[1] == {"episode_index": 1}
    env.close()
    restored.close()


@pytest.mark.parametrize(
    "changed_context",
    [
        {"split": "test"},
        {"run_index": 2},
        {"trial_index": 3},
        {"worker_index": 4},
        {"difficulty": "s"},
        {"env_id": "other-rtn-v0"},
    ],
)
def test_seed_snapshot_rejects_a_different_grid_context(fake_composer, changed_context):
    seeds = _static_seeds()
    base = {
        "split": "train", "run_index": 1, "trial_index": 2, "worker_index": 3,
        "difficulty": "m", "env_id": "rtn-v0",
    }
    source = SeededNativeEnv(
        FakeNative, base["env_id"], family="rtn", seed_config=seeds,
        **{key: value for key, value in base.items() if key not in ("env_id", "difficulty")},
        difficulty=base["difficulty"],
    )
    source.reset()
    snapshot = source.state_dict()
    target_context = {**base, **changed_context}
    target = SeededNativeEnv(
        FakeNative, target_context["env_id"], family="rtn", seed_config=seeds,
        **{
            key: value for key, value in target_context.items()
            if key not in ("env_id", "difficulty")
        },
        difficulty=target_context["difficulty"],
    )
    with pytest.raises(ValueError, match="context"):
        target.load_state_dict(snapshot)
    source.close()
    target.close()


def test_formal_factory_forwards_grid_indices_and_keeps_real_native(monkeypatch, fake_composer):
    from environments import gymnasium_api

    plan = FakePlan()

    class FakeSafe:
        def __init__(self, legacy_env, *, owned_tempdir, **kwargs):
            self.legacy_env = legacy_env
            self._owned_tempdir = owned_tempdir
            self.action_space = legacy_env.action_space
            self.observation_space = legacy_env.observation_space
            legacy_env.reset(seed=0)

        def reset(self, *, seed=None, options=None):
            return self.legacy_env.reset(seed=seed, options=options)

        def step(self, action):
            return self.legacy_env.step(action)

        def render(self):
            return None

        def privileged_evaluation_diagnostics(self):
            return {"privileged": True}

        def close(self):
            self.legacy_env.close()
            self._owned_tempdir.cleanup()

    monkeypatch.setattr(
        gymnasium_api, "_load", lambda _directory: types.SimpleNamespace(RTNEnv=FakeNative)
    )
    monkeypatch.setattr(gymnasium_api, "SafeORGymnasiumEnv", FakeSafe)
    env = make_seeded_gymnasium_env(
        "rtn", difficulty="xxs", seed_plan=plan, split="test",
        run_index=4, trial_index=6, worker_index=8,
    )
    cohort_space = env.observation_space
    assert np.all(np.isneginf(cohort_space.low))
    assert np.all(np.isposinf(cohort_space.high))
    _, info = env.reset(seed=12)
    assert info == {"episode_index": 12}
    assert plan.calls[-1] == ("test", 4, 12, 6, 8)
    assert isinstance(env._safe_env.legacy_env, FakeNative)
    assert env._safe_env.legacy_env._reset_seed == 512
    assert env.observation_space is cohort_space
    assert env._safe_env.legacy_env.observation_space.high[0] != 10.0
    env.close()
    assert env.seed_manifest["episode_index"] == 12


def test_training_config_passes_difficulty_plan_state_and_role_limits():
    from Benchmarks.train_seeded_rl import build_training_config
    from environments.seeding import SeedPlan

    config = build_training_config(
        family="rtn", difficulty="xxs", run_index=2, total_steps=120,
        steps_per_epoch=30,
    )
    init = config["env_cfgs"]["env_init_cfgs"]
    plan = SeedPlan.from_state_dict(init["seed_config"]["plan_state"])
    expected = plan.resolve(split="train", run_index=2)["learning"]["initialization"]
    assert config["seed"] == expected
    assert init["difficulty"] == "xxs"
    assert "config_file" not in init and "base_config_file" not in init
    assert "learning.initialization" in init["seed_config"]["externally_consumed_roles"]
    assert "learning.training_order" in init["seed_config"]["externally_inactive_roles"]
    assert "execution.action_sampling" in init["seed_config"]["externally_inactive_roles"]

    for lengths in ((0, 10), (100, 0), (101, 10)):
        with pytest.raises(ValueError):
            build_training_config(
                family="rtn", total_steps=lengths[0], steps_per_epoch=lengths[1]
            )


def test_random_seed_roles_are_materialized_once_and_reused(
    tmp_path, monkeypatch, fake_composer
):
    import environments.seeding as seeding
    from Benchmarks.train_seeded_rl import build_training_config

    experiment = {
        "schema_version": 1,
        "experiment": {"master_seed": "random"},
        "information": {
            "forecast_error": {"seed": "random", "vary_by": ["split", "episode"]}
        },
    }
    world = {
        "schema_version": 1,
        "family": "rtn",
        "physical_world": {
            role: {"seed": "random", "vary_by": []}
            for role in ("initial_state", "demand", "prices", "parameters")
        },
    }
    agent = {
        "agent": "rl",
        "learning": {
            role: {"seed": "random", "vary_by": ["run"]}
            for role in ("initialization", "training_order")
        },
        "execution": {
            "action_sampling": {
                "seed": "random", "vary_by": ["run", "split", "episode", "trial"]
            }
        },
    }
    paths = [tmp_path / name for name in ("experiment.json", "rtn.json", "rl.json")]
    for path, value in zip(paths, (experiment, world, agent)):
        path.write_text(json.dumps(value), encoding="utf-8")
    draws = []
    monkeypatch.setattr(seeding.secrets, "randbelow", lambda _limit: draws.append(len(draws) + 1) or draws[-1])

    config = build_training_config(
        family="rtn", agent="rl", experiment_file=paths[0], world_file=paths[1],
        agent_file=paths[2], run_index=2, total_steps=20, steps_per_epoch=10,
    )
    materialization_draws = len(draws)
    assert materialization_draws > 0
    init = config["env_cfgs"]["env_init_cfgs"]
    env = SeededNativeEnv(
        FakeNative, "rtn-v0", family="rtn", difficulty=init["difficulty"],
        run_index=2, seed_config=init["seed_config"],
    )
    assert len(draws) == materialization_draws
    assert env.seed_manifest["seeds"]["learning"]["initialization"] == config["seed"]
    env.close()


def test_registered_rtn_cmdp_rebuilds_real_native_episode():
    pytest.importorskip("omnisafe")
    import environments
    from environments.seeding import SeedPlan

    plan = SeedPlan.from_files(family="rtn", agent="random")
    env = environments.safeor_make(
        "rtn-v0", seed_plan=plan, env_init_cfgs={"difficulty": "xxs", "device": "cpu"}
    )
    try:
        old = env._env._runtime.current.native
        _, info = env.reset(seed=3)
        new = env._env._runtime.current.native
        assert info == {"episode_index": 3}
        assert old is not new
        assert new._reset_seed == plan.resolve(episode_index=3)["information"]["forecast_error"]
        assert env.seed_manifest["episode_index"] == 3
        _, info = env.reset()
        assert info == {"episode_index": 4}
    finally:
        env.close()
