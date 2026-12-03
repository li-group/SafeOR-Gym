"""Focused tests for the nine-family multi-seed evaluation runner."""

from __future__ import annotations

import json

import numpy as np
import pytest

from Benchmarks import run_multiseed_evaluation as runner


class _Box:
    low = np.array([-1.0], dtype=np.float32)
    high = np.array([1.0], dtype=np.float32)
    shape = (1,)
    dtype = np.dtype(np.float32)


class _TinyEnv:
    def __init__(self, transitions=None):
        self.action_space = _Box()
        self.transitions = transitions or ((1.0, 0.0, True),)
        self.horizon = len(self.transitions)
        self.index = 0
        self.seed_seen = None
        self.closed = False

    def reset(self, *, seed=None):
        self.seed_seen = seed
        self.index = 0
        return np.array([0.0], dtype=np.float32), {}

    def step(self, action):
        assert np.asarray(action).shape == (1,)
        reward, cost, done = self.transitions[self.index]
        self.index += 1
        return (
            np.array([self.index], dtype=np.float32),
            reward,
            done,
            False,
            {"cost": cost},
        )

    def close(self):
        self.closed = True


def test_scenario_panel_is_reused_across_run_seeds_and_envs_are_fresh(monkeypatch):
    monkeypatch.setattr(runner, "_family_names", lambda: ("unit_commitment",))
    made = []
    core_calls = []

    def make_env(family, **kwargs):
        env = _TinyEnv()
        made.append((family, kwargs, env))
        return env

    def core(
        evaluate,
        *,
        run_seeds,
        scenario_seeds,
        metadata,
        bootstrap_seed,
        bootstrap_samples,
    ):
        core_calls.append(
            (
                tuple(run_seeds),
                tuple(scenario_seeds),
                metadata,
                bootstrap_seed,
                bootstrap_samples,
            )
        )
        return {
            "episodes": [
                evaluate(run_seed=run_seed, scenario_seed=scenario_seed)
                for run_seed in run_seeds
                for scenario_seed in scenario_seeds
            ]
        }

    def seed_mapper(split, index, *, master_seed):
        assert split == "validation"
        return master_seed + 1000 + index

    result = runner.run_multiseed_evaluation(
        family="nine",
        run_seeds=(4, 9),
        scenario_indices=(1, 3),
        split="validation",
        master_seed=20,
        env_factory=make_env,
        core_evaluator=core,
        seed_mapper=seed_mapper,
    )

    assert len(core_calls) == 1
    assert core_calls[0][0:2] == ((4, 9), (1021, 1023))
    assert len(made) == 4
    assert [kwargs["seed"] for _, kwargs, _ in made] == [1021, 1023, 1021, 1023]
    assert [env.seed_seen for _, _, env in made] == [1021, 1023, 1021, 1023]
    assert len({id(env) for _, _, env in made}) == 4
    assert all(env.closed for _, _, env in made)
    episodes = result["unit_commitment"]["episodes"]
    assert [
        (row["rawdata"]["run_seed"], row["rawdata"]["scenario_seed"])
        for row in episodes
    ] == [(4, 1021), (4, 1023), (9, 1021), (9, 1023)]
    metadata = core_calls[0][2]
    assert metadata["scenario_panel_conditioning"].startswith("fixed scenario panel")
    assert metadata["independent_policy_runs"] is False
    assert "not an independent trained policy" in metadata["run_seed_semantics"]


def test_specific_family_selection_and_invalid_family(monkeypatch):
    monkeypatch.setattr(
        runner, "_family_names", lambda: ("unit_commitment", "gtep")
    )
    seen = []

    def core(evaluate, *, metadata, **kwargs):
        seen.append(metadata["family"])
        return {"metadata": metadata}

    result = runner.run_multiseed_evaluation(
        family="gtep",
        run_seeds=(0,),
        scenario_indices=(0,),
        core_evaluator=core,
        seed_mapper=lambda split, index, *, master_seed: 123 + index,
    )
    assert list(result) == ["gtep"]
    assert seen == ["gtep"]

    with pytest.raises(ValueError, match="unknown family"):
        runner.run_multiseed_evaluation(
            family="not_a_family",
            core_evaluator=core,
            seed_mapper=lambda split, index, *, master_seed: index,
        )

    custom_metadata = runner.run_multiseed_evaluation(
        family="gtep",
        policy="custom",
        policy_factory=lambda **kwargs: None,
        run_seeds=(0,),
        scenario_indices=(0,),
        core_evaluator=core,
        seed_mapper=lambda split, index, *, master_seed: 123 + index,
    )["gtep"]["metadata"]
    assert custom_metadata["trained_policies"] is None
    assert custom_metadata["automatic_training"] is False


def test_family_evaluator_callback_closes_over_the_selected_family(monkeypatch):
    monkeypatch.setattr(
        runner, "_family_names", lambda: ("unit_commitment", "gtep")
    )
    callbacks = {}

    def make_env(family, **kwargs):
        env = _TinyEnv()
        env.family_seen = family
        return env

    def core(evaluate, *, metadata, **kwargs):
        callbacks[metadata["family"]] = evaluate
        return {"family": metadata["family"]}

    runner.run_multiseed_evaluation(
        family="all",
        run_seeds=(0,),
        scenario_indices=(0,),
        env_factory=make_env,
        core_evaluator=core,
        seed_mapper=lambda split, index, *, master_seed: 123 + index,
    )

    for family, callback in callbacks.items():
        result = callback(run_seed=0, scenario_seed=123)
        assert result["rawdata"]["family"] == family


def test_environment_is_closed_when_custom_policy_factory_raises():
    env = _TinyEnv()

    def fail_factory(*, env, run_seed):
        assert run_seed == 7
        raise RuntimeError("factory failed")

    with pytest.raises(RuntimeError, match="factory failed"):
        runner.evaluate_episode(
            "unit_commitment",
            7,
            19,
            policy="custom",
            policy_factory=fail_factory,
            env_factory=lambda family, **kwargs: env,
        )

    assert env.closed


def test_horizon_guard_and_nonfinite_metric_failures_close_environment():
    class NeverTerminatingEnv(_TinyEnv):
        def __init__(self):
            super().__init__()
            self.horizon = 2

        def step(self, action):
            self.index += 1
            return np.array([self.index], dtype=np.float32), 1.0, False, False, {
                "cost": 0.0
            }

    runaway = NeverTerminatingEnv()
    with pytest.raises(RuntimeError, match="declared horizon"):
        runner.evaluate_episode(
            "unit_commitment",
            0,
            3,
            env_factory=lambda family, **kwargs: runaway,
        )
    assert runaway.closed

    nonfinite = _TinyEnv(transitions=((float("nan"), 0.0, True),))
    with pytest.raises(ValueError, match="step reward must be finite"):
        runner.evaluate_episode(
            "unit_commitment",
            0,
            3,
            env_factory=lambda family, **kwargs: nonfinite,
        )
    assert nonfinite.closed


def test_explicit_violation_magnitude_is_gated_by_raw_cost():
    class MagnitudeEnv(_TinyEnv):
        def __init__(self, cost, magnitude):
            super().__init__()
            self.cost = cost
            self.magnitude = magnitude

        def step(self, action):
            self.index += 1
            return (
                np.array([self.index], dtype=np.float32),
                1.0,
                True,
                False,
                {"cost": self.cost, "violation_magnitude": self.magnitude},
            )

    env = MagnitudeEnv(cost=0.5, magnitude=2.0)
    result = runner.evaluate_episode(
        "unit_commitment",
        0,
        3,
        env_factory=lambda family, **kwargs: env,
    )
    assert result["metrics"]["effective_cost"] == 0.5
    assert result["metrics"]["violation_magnitude_mean"] == 2.0
    assert result["metrics"]["violation_magnitude_max"] == 2.0
    assert env.closed

    tiny_env = MagnitudeEnv(cost=1e-6, magnitude=2.0)
    tiny_result = runner.evaluate_episode(
        "unit_commitment",
        0,
        3,
        env_factory=lambda family, **kwargs: tiny_env,
    )
    assert tiny_result["metrics"]["effective_cost"] == 0.0
    assert tiny_result["metrics"]["violation_rate"] == 0.0
    assert tiny_result["metrics"]["violation_magnitude_mean"] == 0.0
    assert tiny_result["metrics"]["feasible_episode"] == 1.0
    assert tiny_env.closed


def test_custom_factory_receives_env_and_seed_and_act_receives_only_observation():
    env = _TinyEnv()
    seen = {}

    class FrozenPolicy:
        def act(self, observation):
            seen["observation"] = np.asarray(observation).copy()
            return np.array([0.25], dtype=np.float32)

    def factory(*, env, run_seed):
        seen["env"] = env
        seen["run_seed"] = run_seed
        return FrozenPolicy()

    result = runner.evaluate_episode(
        "unit_commitment",
        8,
        13,
        policy="custom",
        policy_factory=factory,
        env_factory=lambda family, **kwargs: env,
    )

    assert seen["env"] is env
    assert seen["run_seed"] == 8
    assert seen["observation"].tolist() == [0.0]
    assert result["rawdata"]["steps"] == 1
    assert env.closed


def test_terminal_step_metrics_include_deadband_and_final_observation():
    env = _TinyEnv(transitions=((1.25, 1e-6, False), (2.75, 0.5, True)))
    result = runner.evaluate_episode(
        "unit_commitment",
        2,
        11,
        env_factory=lambda family, **kwargs: env,
    )

    metrics = result["metrics"]
    assert metrics["raw_return"] == 4.0
    assert metrics["raw_cost"] == pytest.approx(0.500001)
    assert metrics["effective_cost"] == 0.5
    assert metrics["violation_rate"] == 0.5
    assert metrics["violation_magnitude_mean"] == 0.25
    assert metrics["violation_magnitude_max"] == 0.5
    assert metrics["feasible_episode"] == 0.0
    assert metrics["steps"] == 2.0
    assert result["rawdata"]["steps"] == 2
    assert result["rawdata"]["final_observation"] == [2.0]
    assert result["rawdata"]["violation_count"] == 1
    assert env.closed


def test_single_family_keeps_the_full_panel_bootstrap_seed(monkeypatch):
    monkeypatch.setattr(runner, "_family_names", lambda: ("asu", "rtn"))

    def capture_core(evaluate, **kwargs):
        return {"bootstrap_seed": kwargs["bootstrap_seed"]}

    options = {
        "run_seeds": (0, 1),
        "scenario_indices": (0,),
        "bootstrap_seed": 31,
        "core_evaluator": capture_core,
        "seed_mapper": lambda split, index, master_seed: 100 + index,
    }
    panel = runner.run_multiseed_evaluation(family="all", **options)
    single = runner.run_multiseed_evaluation(family="rtn", **options)
    assert single["rtn"] == panel["rtn"] == {"bootstrap_seed": 32}


def test_cli_writes_complete_manifest_and_refuses_to_overwrite(tmp_path, monkeypatch):
    output = tmp_path / "evaluation.json"
    calls = []
    supplied_result = {
        "unit_commitment": {
            "metrics": {"raw_return": 3.0},
            "rawdata": [{"scenario_seed": 2, "final_observation": [1.0]}],
        }
    }

    def fake_run(**kwargs):
        calls.append(kwargs)
        return supplied_result

    monkeypatch.setattr(runner, "run_multiseed_evaluation", fake_run)
    args = [
        "--family",
        "nine",
        "--run-seeds",
        "0",
        "1",
        "--scenario-indices",
        "2",
        "--output",
        str(output),
    ]

    returned = runner.main(args)
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved == returned
    assert saved["manifest_schema_version"] == 1
    assert saved["results"] == supplied_result
    assert saved["metadata"]["scenario_track"] == "generated_scenario_seed evaluation only"
    assert saved["metadata"]["temporal_ood_track"] == "not_implemented"
    assert saved["metadata"]["configuration_ood_track"] == "not_implemented"
    assert saved["metadata"]["independent_policy_runs"] is False
    assert len(calls) == 1

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        runner.main(args)
    assert len(calls) == 1
