from __future__ import annotations

import csv
import importlib
import json
import sys
import types
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch

from Benchmarks.RL import omnisafe_support as rl
from environments.gymnasium_api import FAMILIES
from environments.seeding import SeedPlan


def _plan(family="rtn"):
    return SeedPlan.from_files(family=family, agent="rl")


def test_injected_seed_plan_drives_training_config_and_sac_warmup(tmp_path):
    plan = _plan()
    config = rl._build_config_from_plan(
        family="rtn",
        algorithm="sac",
        difficulty="m",
        seed_plan=plan,
        plan_file_dir=tmp_path / "seed_plan",
        log_dir=tmp_path / "logs",
        run_index=2,
        trial_index=3,
        worker_index=4,
        device="cpu",
        total_steps=10_000,
        steps_per_epoch=1_000,
        torch_threads=1,
    )
    env_cfg = config["env_cfgs"]["env_init_cfgs"]["seed_config"]
    assert env_cfg["plan_state"] == plan.to_dict()
    assert "forecast_mode" not in config["env_cfgs"]["env_init_cfgs"]
    assert config["seed"] == plan.resolve(
        split="train", run_index=2, trial_index=3, worker_index=4
    )["learning"]["initialization"]
    assert config["algo_cfgs"]["start_learning_steps"] == 1_000
    assert config["algo_cfgs"]["update_cycle"] == 1
    assert config["algo_cfgs"]["batch_size"] == 256


@pytest.mark.parametrize(
    ("forecast_variant", "forecast_mode"),
    (("deterministic", "deterministic"), ("stochastic", "unbiased")),
)
def test_forecast_variant_maps_to_native_mode_in_training_config(
    tmp_path, forecast_variant, forecast_mode
):
    variant, mode = rl._forecast_variant_settings(forecast_variant)
    config = rl._build_config_from_plan(
        family="rtn",
        algorithm="ppo",
        difficulty="m",
        forecast_mode=mode,
        seed_plan=_plan(),
        plan_file_dir=tmp_path / "seed_plan",
        log_dir=tmp_path / "logs",
        run_index=0,
        trial_index=0,
        worker_index=0,
        device="cpu",
        total_steps=1_000,
        steps_per_epoch=1_000,
        torch_threads=1,
    )
    assert variant == forecast_variant
    assert config["env_cfgs"]["env_init_cfgs"]["forecast_mode"] == forecast_mode


def test_rl_training_cli_defaults_to_deterministic_forecasts():
    from Benchmarks.RL.train import build_parser

    args = build_parser().parse_args(["--rl-root", "runs", "--family", "rtn"])
    assert args.forecast_variant == "deterministic"


def test_sac_critic_update_evidence_requires_nonzero_loss_after_warmup(tmp_path):
    progress = tmp_path / "progress.csv"
    with progress.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=("TotalEnvSteps", "Loss/Loss_reward_critic")
        )
        writer.writeheader()
        writer.writerow({"TotalEnvSteps": 1_000, "Loss/Loss_reward_critic": 0.0})
        writer.writerow({"TotalEnvSteps": 2_000, "Loss/Loss_reward_critic": 0.75})
    report = rl._verify_sac_critic_updates(
        tmp_path,
        start_learning_steps=1_000,
        update_cycle=1,
        batch_size=256,
        steps_per_epoch=1_000,
    )
    assert report["status"] == "verified"
    assert report["nonzero_critic_loss_rows"] == 1
    assert report["first_update_total_env_steps"] == 2_000

    with progress.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=("TotalEnvSteps", "Loss/Loss_reward_critic")
        )
        writer.writeheader()
        writer.writerow({"TotalEnvSteps": 10_000, "Loss/Loss_reward_critic": 0.0})
    with pytest.raises(RuntimeError, match="no nonzero reward-critic loss"):
        rl._verify_sac_critic_updates(
            tmp_path,
            start_learning_steps=1_000,
            update_cycle=1,
            batch_size=256,
            steps_per_epoch=1_000,
        )


class _FakeActor(torch.nn.Module):
    last_observation = None

    def __init__(self):
        super().__init__()
        self.probe = torch.nn.Parameter(torch.tensor(0.0))

    def predict(self, observation, deterministic=True):
        type(self).last_observation = observation.detach().cpu().numpy().copy()
        return torch.tensor([0.5, -0.5], device=observation.device)


def _install_actor_builder(monkeypatch, *, supports_output_activation=True):
    actor_module = types.ModuleType("omnisafe.models.actor")

    if supports_output_activation:
        class ActorBuilder:
            last_options = None

            def __init__(
                self, *, obs_space, act_space, hidden_sizes, activation,
                weight_initialization_mode, output_activation,
            ):
                type(self).last_options = {
                    "output_activation": output_activation,
                    "obs_space": obs_space,
                    "act_space": act_space,
                }

            def build_actor(self, actor_type):
                return _FakeActor()
    else:
        class ActorBuilder:
            def __init__(
                self, *, obs_space, act_space, hidden_sizes, activation,
                weight_initialization_mode,
            ):
                pass

            def build_actor(self, actor_type):
                return _FakeActor()

    actor_module.ActorBuilder = ActorBuilder
    models_module = types.ModuleType("omnisafe.models")
    models_module.__path__ = []
    monkeypatch.setitem(sys.modules, "omnisafe.models", models_module)
    monkeypatch.setitem(sys.modules, "omnisafe.models.actor", actor_module)
    return ActorBuilder


def test_frozen_factory_uses_tensor_safe_load_normalization_and_saved_activation(
    tmp_path, monkeypatch
):
    run_dir = tmp_path / "rtn" / "sac" / "run-000"
    log_dir = run_dir / "omnisafe" / "SAC-run" / "seed-000"
    checkpoint = log_dir / "torch_save" / "epoch-2.pt"
    checkpoint.parent.mkdir(parents=True)
    config_path = log_dir / "config.json"
    config_path.write_text(json.dumps({
        "algo": "SAC",
        "algo_cfgs": {"obs_normalize": True},
        "model_cfgs": {
            "actor_type": "gaussian_sac",
            "weight_initialization_mode": "kaiming_uniform",
            "actor": {
                "hidden_sizes": [4], "activation": "relu",
                "output_activation": "tanh",
            },
        },
    }), encoding="utf-8")
    normalizer = {
        "_mean": torch.tensor([1.0, 1.0]),
        "_std": torch.tensor([2.0, 2.0]),
        "_clip": torch.tensor([5.0, 5.0]),
        "_count": torch.tensor(3),
    }
    torch.save({"pi": {"probe": torch.tensor(1.0)}, "obs_normalizer": normalizer}, checkpoint)
    evidence_path = run_dir / "evidence.json"
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    evidence_path.write_text(json.dumps({
        "schema_version": 1,
        "status": "complete_with_evaluation_failures",
        "training_status": "complete",
        "checkpoint_status": "verified",
        "family": "rtn",
        "algorithm": "sac",
        "omnisafe_algorithm": "SAC",
        "checkpoint_path": str(checkpoint.resolve()),
        "checkpoint_sha256": rl._sha256(checkpoint),
        "config_path": str(config_path.resolve()),
        "evaluations": {"validation": {"status": "failed"}, "test": None},
    }), encoding="utf-8")

    ActorBuilder = _install_actor_builder(monkeypatch)
    real_load = torch.load
    load_options = []

    def checked_load(*args, **kwargs):
        load_options.append(kwargs.copy())
        return real_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", checked_load)
    env = types.SimpleNamespace(
        family="rtn",
        observation_space=gym.spaces.Box(-np.inf, np.inf, shape=(2,), dtype=np.float32),
        action_space=gym.spaces.Box(
            low=np.array([0.0, -2.0], dtype=np.float32),
            high=np.array([10.0, 2.0], dtype=np.float32),
        ),
    )
    factory = rl.make_policy_factory("sac", run_dir)
    policy = factory(env=env, run_seed=0)
    action = policy.act(np.array([3.0, 5.0], dtype=np.float32))

    np.testing.assert_allclose(_FakeActor.last_observation, [1.0, 2.0])
    np.testing.assert_allclose(action, [7.5, -1.0])
    assert ActorBuilder.last_options["output_activation"] == "tanh"
    assert load_options and all(options.get("weights_only") is True for options in load_options)
    manifest = rl.read_checkpoint_manifest(run_dir)
    assert manifest["checkpoint_status"] == "verified"
    assert manifest["status"] == "complete_with_evaluation_failures"


def test_output_activation_fallback_only_ignores_default_relu(tmp_path, monkeypatch):
    run_dir = tmp_path / "external"
    run_dir.mkdir()
    checkpoint = run_dir / "torch_save" / "epoch-1.pt"
    checkpoint.parent.mkdir()
    torch.save({"pi": {"probe": torch.tensor(0.0)}}, checkpoint)
    config = {
        "algo": "PPO",
        "algo_cfgs": {"obs_normalize": False},
        "model_cfgs": {
            "actor_type": "gaussian_learning",
            "weight_initialization_mode": "kaiming_uniform",
            "actor": {
                "hidden_sizes": [4], "activation": "relu",
                "output_activation": "relu",
            },
        },
    }
    (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    _install_actor_builder(monkeypatch, supports_output_activation=False)
    env = types.SimpleNamespace(
        family="rtn",
        observation_space=gym.spaces.Box(-np.inf, np.inf, shape=(2,), dtype=np.float32),
        action_space=gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32),
    )
    policy = rl.make_policy_factory("ppo", checkpoint)(env=env, run_seed=0)
    np.testing.assert_allclose(policy.act(np.zeros(2, dtype=np.float32)), [0.5, -0.5])


def test_training_job_writes_selected_checkpoint_and_seed_evidence(tmp_path, monkeypatch):
    omni = importlib.import_module("omnisafe")
    evaluation_variants = []

    class FakeAgent:
        received_config = None
        persist_forecast_mode = True

        def __init__(self, algorithm, env_id, custom_cfgs):
            self.algorithm = algorithm
            self.env_id = env_id
            self.custom_cfgs = custom_cfgs
            type(self).received_config = custom_cfgs

        def learn(self):
            log_root = Path(self.custom_cfgs["logger_cfgs"]["log_dir"])
            run = log_root / "fake-run" / "seed-000"
            (run / "torch_save").mkdir(parents=True)
            saved_config = {
                "algo": self.algorithm,
                "algo_cfgs": self.custom_cfgs["algo_cfgs"],
                "model_cfgs": {
                    "actor_type": "gaussian_learning",
                    "weight_initialization_mode": "kaiming_uniform",
                    "actor": {"hidden_sizes": [4], "activation": "relu"},
                },
            }
            if type(self).persist_forecast_mode:
                saved_config["env_cfgs"] = self.custom_cfgs["env_cfgs"]
            (run / "config.json").write_text(json.dumps(saved_config), encoding="utf-8")
            torch.save({"pi": {"probe": torch.tensor(0.0)}}, run / "torch_save" / "epoch-1.pt")
            return 3.0, 0.0, 4.0

    monkeypatch.setattr(omni, "Agent", FakeAgent, raising=False)

    def fake_evaluate_checkpoint(checkpoint, **kwargs):
        evaluation_variants.append(kwargs["forecast_variant"])
        return {"status": "complete", "split": kwargs["split"]}

    monkeypatch.setattr(rl, "evaluate_checkpoint", fake_evaluate_checkpoint)
    run_dir = tmp_path / "rtn" / "ppo" / "run-000"
    result = rl.train_policy(
        family="rtn", algorithm="ppo", seed_plan=_plan(), run_dir=run_dir,
        forecast_variant="stochastic",
        total_steps=1_000, steps_per_epoch=1_000,
    )
    assert result["status"] == "complete"
    assert result["checkpoint_status"] == "verified"
    assert result["checkpoint_selection"] == {
        "rule": "latest_saved_epoch",
        "validation_used_for_selection": False,
        "test_used_for_selection": False,
    }
    assert Path(result["checkpoint_path"]).name == "epoch-1.pt"
    assert result["forecast_variant"] == "stochastic"
    assert result["forecast_mode"] == "unbiased"
    assert FakeAgent.received_config["env_cfgs"]["env_init_cfgs"]["forecast_mode"] == "unbiased"
    assert evaluation_variants == ["stochastic", "stochastic"]
    assert result["evaluations"]["validation"]["split"] == "validation"
    assert result["evaluations"]["test"]["split"] == "test"
    assert rl.read_checkpoint_manifest(run_dir)["checkpoint_path"] == result["checkpoint_path"]

    FakeAgent.persist_forecast_mode = False
    unmatched_run = tmp_path / "rtn" / "ppo" / "run-001"
    with pytest.raises(ValueError, match="saved checkpoint config forecast mode None"):
        rl.train_policy(
            family="rtn", algorithm="ppo", seed_plan=_plan(), run_dir=unmatched_run,
            forecast_variant="stochastic", run_index=1,
            total_steps=1_000, steps_per_epoch=1_000, evaluate=False,
        )
    unmatched_evidence = rl.read_checkpoint_manifest(unmatched_run)
    assert unmatched_evidence["checkpoint_status"] == "unavailable"
    assert unmatched_evidence["training_status"] == "failed"
    assert unmatched_evidence["error"]["stage"] == "verify_checkpoint"


def test_sac_job_applies_warmup_and_requires_real_critic_loss_rows(tmp_path, monkeypatch):
    omni = importlib.import_module("omnisafe")

    class FakeSacAgent:
        write_update = True
        received_config = None

        def __init__(self, algorithm, env_id, custom_cfgs):
            self.algorithm = algorithm
            self.custom_cfgs = custom_cfgs
            type(self).received_config = custom_cfgs

        def learn(self):
            run = Path(self.custom_cfgs["logger_cfgs"]["log_dir"]) / "fake" / "seed-000"
            (run / "torch_save").mkdir(parents=True)
            saved_config = {
                "algo": self.algorithm,
                "algo_cfgs": self.custom_cfgs["algo_cfgs"],
                "model_cfgs": {
                    "actor_type": "gaussian_sac",
                    "weight_initialization_mode": "kaiming_uniform",
                    "actor": {"hidden_sizes": [4], "activation": "relu"},
                },
            }
            (run / "config.json").write_text(json.dumps(saved_config), encoding="utf-8")
            torch.save({"pi": {"probe": torch.tensor(0.0)}}, run / "torch_save" / "epoch-1.pt")
            with (run / "progress.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream, fieldnames=("TotalEnvSteps", "Loss/Loss_reward_critic")
                )
                writer.writeheader()
                writer.writerow({"TotalEnvSteps": 1_000, "Loss/Loss_reward_critic": 0.0})
                writer.writerow({
                    "TotalEnvSteps": 2_000,
                    "Loss/Loss_reward_critic": 0.75 if type(self).write_update else 0.0,
                })
            return None

    monkeypatch.setattr(omni, "Agent", FakeSacAgent, raising=False)
    result = rl.train_policy(
        family="rtn", algorithm="sac", seed_plan=_plan(),
        run_dir=tmp_path / "rtn" / "sac" / "run-000",
        total_steps=10_000, steps_per_epoch=1_000, evaluate=False,
    )
    algo_cfg = FakeSacAgent.received_config["algo_cfgs"]
    assert algo_cfg["start_learning_steps"] == 1_000
    assert algo_cfg["update_cycle"] == 1
    assert algo_cfg["batch_size"] == 256
    assert result["checkpoint_status"] == "verified"
    assert result["off_policy_update_evidence"]["nonzero_critic_loss_rows"] == 1
    assert result["off_policy_update_evidence"]["first_update_total_env_steps"] == 2_000

    FakeSacAgent.write_update = False
    failed_run = tmp_path / "rtn" / "sac" / "run-001"
    with pytest.raises(RuntimeError, match="no nonzero reward-critic loss"):
        rl.train_policy(
            family="rtn", algorithm="sac", seed_plan=_plan(), run_dir=failed_run,
            run_index=1, total_steps=10_000, steps_per_epoch=1_000, evaluate=False,
        )
    failed = rl.read_checkpoint_manifest(failed_run)
    assert failed["training_status"] == "failed"
    assert failed["checkpoint_status"] == "unavailable"
    assert failed["checkpoint_path"] is None


def test_failed_training_is_recorded_without_usable_checkpoint(tmp_path, monkeypatch):
    omni = importlib.import_module("omnisafe")

    class FailingAgent:
        def __init__(self, *args, **kwargs):
            pass

        def learn(self):
            raise RuntimeError("simulated backend failure")

    monkeypatch.setattr(omni, "Agent", FailingAgent, raising=False)
    run_dir = tmp_path / "rtn" / "ppo" / "run-000"
    with pytest.raises(RuntimeError, match="simulated backend failure"):
        rl.train_policy(
            family="rtn", algorithm="ppo", seed_plan=_plan(), run_dir=run_dir,
            total_steps=1_000, steps_per_epoch=1_000, evaluate=False,
        )
    evidence = rl.read_checkpoint_manifest(run_dir)
    assert evidence["training_status"] == "failed"
    assert evidence["checkpoint_status"] == "unavailable"
    assert evidence["checkpoint_path"] is None
    assert evidence["error"]["stage"] == "train"


def test_checkpoint_evaluation_injects_same_seed_plan_across_validation_and_test(
    tmp_path, monkeypatch
):
    plan = _plan()
    checkpoint = tmp_path / "epoch-1.pt"
    checkpoint.write_bytes(b"checkpoint placeholder")
    evidence = tmp_path / "evidence.json"
    evidence.write_text(json.dumps({
        "schema_version": 1,
        "status": "complete",
        "training_status": "complete",
        "checkpoint_status": "verified",
        "family": "rtn",
        "algorithm": "ppo",
        "omnisafe_algorithm": "PPO",
        "forecast_variant": "stochastic",
        "checkpoint_path": str(checkpoint.resolve()),
        "checkpoint_sha256": "abc",
        "config_path": str((tmp_path / "config.json").resolve()),
    }), encoding="utf-8")
    monkeypatch.setattr(
        rl,
        "make_policy_factory",
        lambda *args, **kwargs: lambda **factory_kwargs: types.SimpleNamespace(
            act=lambda observation: np.zeros(1, dtype=np.float32)
        ),
    )
    seeded_module = importlib.import_module("environments.seeded_env")
    requested_splits = []
    requested_forecast_modes = []

    class SeededEnv:
        family = "rtn"

        def __init__(self, split):
            self.split = split
            self.seed_manifest = None

        def reset(self, *, seed):
            seeds = plan.resolve(split=self.split, run_index=0, episode_index=seed)
            self.seed_manifest = {"split": self.split, "seeds": seeds}
            return np.zeros(1, dtype=np.float32), {}

        def close(self):
            pass

    def make_seeded(family, **kwargs):
        assert kwargs["seed_plan"] is plan
        requested_splits.append(kwargs["split"])
        requested_forecast_modes.append(kwargs.get("forecast_mode"))
        return SeededEnv(kwargs["split"])

    monkeypatch.setattr(seeded_module, "make_seeded_gymnasium_env", make_seeded)
    evaluator = importlib.import_module("Benchmarks.run_multiseed_evaluation")

    def fake_evaluate_episode(
        family, run_seed, scenario_seed, *, difficulty, policy,
        env_factory, policy_factory,
    ):
        env = env_factory(family, difficulty=difficulty, seed=scenario_seed)
        observation, _ = env.reset(seed=scenario_seed)
        policy_object = policy_factory(env=env, run_seed=run_seed)
        policy_object.act(observation)
        manifest = env.seed_manifest
        env.close()
        return {
            "metrics": {"raw_return": float(scenario_seed), "raw_cost": 0.0},
            "rawdata": {"scenario_index": scenario_seed, "seed_manifest": manifest},
        }

    monkeypatch.setattr(evaluator, "evaluate_episode", fake_evaluate_episode)
    validation = rl.evaluate_checkpoint(
        evidence,
        family="rtn",
        seed_plan=plan,
        split="validation",
        episode_indices=(0, 2),
    )
    test = rl.evaluate_checkpoint(
        evidence,
        family="rtn",
        seed_plan=plan,
        split="test",
        episode_indices=(0, 2),
    )
    assert requested_splits == ["validation"] * 2 + ["test"] * 2
    assert requested_forecast_modes == ["unbiased"] * 4
    assert validation["difficulty"] == test["difficulty"] == "m"
    assert validation["forecast_variant"] == test["forecast_variant"] == "stochastic"
    assert validation["forecast_mode"] == test["forecast_mode"] == "unbiased"
    assert validation["aggregate_metrics"]["raw_return"] == 1.0
    assert validation["episodes"][0]["rawdata"]["seed_manifest"]["split"] == "validation"
    assert test["episodes"][0]["rawdata"]["seed_manifest"]["split"] == "test"
    assert (
        validation["episodes"][0]["rawdata"]["seed_manifest"]["seeds"]
        != test["episodes"][0]["rawdata"]["seed_manifest"]["seeds"]
    )


def test_panel_predeclares_predictable_nine_family_job_paths(tmp_path, monkeypatch):
    plans = {family: _plan(family) for family in FAMILIES}
    seen = []

    def fake_train_policy(**kwargs):
        seen.append((kwargs["run_dir"], kwargs["forecast_variant"]))
        return {
            "status": "complete",
            "training_status": "complete",
            "checkpoint_status": "verified",
            "checkpoint_path": str(Path(kwargs["run_dir"]) / "model.pt"),
            "evaluation_failures": [],
        }

    monkeypatch.setattr(rl, "train_policy", fake_train_policy)
    panel = rl.train_panel(
        seed_plans=plans,
        rl_root=tmp_path / "rl",
        forecast_variant="stochastic",
        evaluate=False,
    )
    assert panel["status"] == "complete"
    assert panel["forecast_variant"] == "stochastic"
    assert panel["forecast_mode"] == "unbiased"
    assert len(panel["jobs"]) == 9 * 3
    assert Path(seen[0][0]).parts[-3:] == ("asu", "ppo", "run-000")
    assert all(variant == "stochastic" for _, variant in seen)
    assert all(Path(path).parts[-2] in {"ppo", "ppolag", "sac"} for path, _ in seen)
    assert (tmp_path / "rl" / "panel-run-000.json").is_file()
