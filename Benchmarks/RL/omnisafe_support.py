"""Train and evaluate frozen OmniSafe policies on seeded SafeOR-Gym tasks.

Runner API::

    factory = make_policy_factory("sac", checkpoint_or_family_mapping)
    policy = factory(env=env, run_seed=0)
    action = policy.act(observation)

Training writes ``<rl_root>/<family>/<algorithm>/run-<index>/evidence.json``.
``train_policy`` accepts an already materialized :class:`SeedPlan`; it does not
draw or replace the caller's seed plan. All optional OmniSafe imports are lazy.
"""
from __future__ import annotations

import hashlib
import json
import csv
import inspect
import re
import traceback
from collections.abc import Callable, Mapping, Sequence
from contextlib import redirect_stdout
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import torch


ALGORITHMS = {"ppo": "PPO", "ppolag": "PPOLag", "sac": "SAC"}
DEFAULT_DIFFICULTY = "m"
DEFAULT_EPISODE_INDICES = (0, 1, 2)
EVIDENCE_SCHEMA_VERSION = 1
_ALGORITHM_KIND = {"ppo": "on_policy", "ppolag": "constrained_on_policy", "sac": "off_policy"}


def _algorithm_key(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("algorithm must be one of 'ppo', 'ppolag', or 'sac'")
    key = value.strip().lower().replace("-", "")
    if key not in ALGORITHMS:
        raise ValueError(f"unsupported algorithm {value!r}; choose from {tuple(ALGORITHMS)}")
    return key


def _forecast_variant_settings(
    variant: str | None,
) -> tuple[str | None, str | None]:
    """Map a public forecast variant to the native environment mode."""
    if variant is None:
        return None, None
    if not isinstance(variant, str):
        raise ValueError("forecast_variant must be 'deterministic' or 'stochastic'")
    from environments.forecasting import FORECAST_VARIANT_MODES

    key = variant.strip().lower()
    if key not in FORECAST_VARIANT_MODES:
        raise ValueError(
            f"unsupported forecast_variant {variant!r}; "
            f"choose from {tuple(FORECAST_VARIANT_MODES)}"
        )
    return key, FORECAST_VARIANT_MODES[key]


def _verify_saved_forecast_mode(
    saved_config: Mapping[str, Any], expected_mode: str
) -> None:
    """Require OmniSafe's checkpoint config to preserve an explicit mode."""
    env_cfgs = saved_config.get("env_cfgs")
    init_cfgs = env_cfgs.get("env_init_cfgs") if isinstance(env_cfgs, Mapping) else None
    saved_mode = init_cfgs.get("forecast_mode") if isinstance(init_cfgs, Mapping) else None
    if saved_mode != expected_mode:
        raise ValueError(
            "saved checkpoint config forecast mode "
            f"{saved_mode!r} does not match requested mode {expected_mode!r}"
        )


def _validate_indices(values: Sequence[int], label: str) -> tuple[int, ...]:
    result = tuple(values)
    if not result:
        raise ValueError(f"{label} must contain at least one index")
    if any(type(value) is not int or value < 0 for value in result):
        raise ValueError(f"{label} must contain non-negative integers")
    if len(set(result)) != len(result):
        raise ValueError(f"{label} must not contain duplicates")
    return result


def _validate_seed_plan(family: str, seed_plan: Any) -> None:
    from environments.seeding import SeedPlan

    if not isinstance(seed_plan, SeedPlan):
        raise TypeError("seed_plan must be a materialized environments.seeding.SeedPlan")
    if seed_plan.family.lower() != family.lower():
        raise ValueError(
            f"SeedPlan family {seed_plan.family!r} does not match {family!r}"
        )


def _json_write(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _plan_file_documents(seed_plan: Any) -> dict[str, dict[str, Any]]:
    state = seed_plan.to_dict()
    experiment = {
        "schema_version": 1,
        "experiment": state["experiment"],
        "information": state["information"],
    }
    if "analysis" in state:
        experiment["analysis"] = state["analysis"]
    return {
        "experiment.json": experiment,
        "world.json": {
            "schema_version": 1,
            "family": state["family"],
            "physical_world": state["physical_world"],
        },
        "agent.json": {
            "agent": state["agent"],
            "learning": state["learning"],
            "execution": state["execution"],
        },
    }


def _build_config_from_plan(
    *,
    family: str,
    algorithm: str,
    difficulty: str,
    forecast_mode: str | None = None,
    seed_plan: Any,
    plan_file_dir: Path,
    log_dir: Path,
    run_index: int,
    trial_index: int,
    worker_index: int,
    device: str,
    total_steps: int,
    steps_per_epoch: int,
    torch_threads: int,
) -> dict[str, Any]:
    """Reuse the repository config builder with files materialized from input plan."""
    from Benchmarks.train_seeded_rl import build_training_config
    from environments.seeding import SeedPlan

    docs = _plan_file_documents(seed_plan)
    plan_file_dir.mkdir(parents=True, exist_ok=True)
    for name, document in docs.items():
        _json_write(plan_file_dir / name, document)
    rebuilt = SeedPlan.from_files(
        plan_file_dir / "experiment.json",
        plan_file_dir / "world.json",
        plan_file_dir / "agent.json",
        family=family,
        agent=seed_plan.agent,
    )
    if rebuilt.to_dict() != seed_plan.to_dict():
        raise ValueError("materialized seed plan changed while preparing OmniSafe config")
    config = build_training_config(
        family=family,
        difficulty=difficulty,
        experiment_file=plan_file_dir / "experiment.json",
        world_file=plan_file_dir / "world.json",
        agent_file=plan_file_dir / "agent.json",
        agent=seed_plan.agent,
        run_index=run_index,
        trial_index=trial_index,
        worker_index=worker_index,
        device=device,
        total_steps=total_steps,
        steps_per_epoch=steps_per_epoch,
        torch_threads=torch_threads,
        log_dir=log_dir,
    )
    if forecast_mode is not None:
        config["env_cfgs"]["env_init_cfgs"]["forecast_mode"] = forecast_mode
    config["logger_cfgs"].update(
        {"use_wandb": False, "use_tensorboard": False, "save_model_freq": 1}
    )
    if algorithm == "sac":
        if total_steps < 2:
            raise ValueError("SAC needs at least two training steps to perform an update")
        warmup_steps = min(1_000, max(0, total_steps // 10))
        available_steps = total_steps - warmup_steps
        batch_size = min(256, max(2, available_steps // 2))
        config["algo_cfgs"].update(
            {
                "start_learning_steps": warmup_steps,
                "update_cycle": 1,
                "batch_size": batch_size,
            }
        )
    return config


def _evidence_path(path: Path) -> Path | None:
    if path.is_file() and path.name == "evidence.json":
        return path
    for parent in (path, *path.parents):
        candidate = parent / "evidence.json" if parent.is_dir() else None
        if candidate is not None and candidate.is_file():
            return candidate
    return None


def _checkpoint_candidates(root: Path) -> list[Path]:
    if root.is_file():
        return [root] if root.suffix.lower() == ".pt" else []
    candidates = list(root.rglob("epoch-*.pt"))
    candidates.extend(root.rglob("model.pt"))
    candidates.extend(root.rglob("checkpoint.pt"))
    return [path for path in candidates if path.is_file()]


def _epoch_number(path: Path) -> int:
    match = re.search(r"epoch-(\d+)\.pt$", path.name)
    return int(match.group(1)) if match else -1


def _select_checkpoint(root: Path) -> Path:
    candidates = _checkpoint_candidates(root)
    if not candidates:
        raise FileNotFoundError(f"no OmniSafe .pt checkpoint found under {root}")
    return max(candidates, key=lambda path: (_epoch_number(path), path.stat().st_mtime_ns))


def _config_for_checkpoint(checkpoint: Path) -> Path:
    for parent in (checkpoint.parent, *checkpoint.parents):
        candidate = parent / "config.json"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"no OmniSafe config.json found beside {checkpoint}")


def read_checkpoint_manifest(path: str | Path) -> dict[str, Any]:
    """Read a training evidence file or infer a minimal manifest for an OmniSafe run.

    ``path`` may be the per-job run directory, its ``evidence.json``, an OmniSafe
    log directory, or an individual ``.pt`` checkpoint. Returned manifests use
    an absolute ``checkpoint_path`` so a runner can pass that value directly to
    :func:`make_policy_factory`.
    """
    source = Path(path).expanduser().resolve()
    evidence = _evidence_path(source)
    if evidence is not None:
        manifest = json.loads(evidence.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError(f"checkpoint evidence must contain a JSON object: {evidence}")
        if manifest.get("schema_version") != EVIDENCE_SCHEMA_VERSION:
            raise ValueError(f"unsupported checkpoint evidence schema in {evidence}")
        checkpoint = manifest.get("checkpoint_path")
        if checkpoint:
            checkpoint_path = Path(checkpoint)
            if not checkpoint_path.is_absolute():
                checkpoint_path = (evidence.parent / checkpoint_path).resolve()
            manifest["checkpoint_path"] = str(checkpoint_path)
        manifest["evidence_path"] = str(evidence)
        return manifest

    checkpoint = _select_checkpoint(source)
    config_path = _config_for_checkpoint(checkpoint)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    omni_algorithm = config.get("algo")
    if not isinstance(omni_algorithm, str):
        raise ValueError(f"OmniSafe config has no algorithm name: {config_path}")
    key = _algorithm_key(omni_algorithm)
    return {
        "schema_version": EVIDENCE_SCHEMA_VERSION,
        "status": "available",
        "training_status": "external",
        "checkpoint_status": "available",
        "family": None,
        "algorithm": key,
        "omnisafe_algorithm": ALGORITHMS[key],
        "algorithm_kind": _ALGORITHM_KIND[key],
        "checkpoint_path": str(checkpoint.resolve()),
        "checkpoint_sha256": _sha256(checkpoint),
        "config_path": str(config_path.resolve()),
        "omnisafe_run_dir": str(config_path.parent),
        "source": "external_omnisafe_run",
    }


def _load_torch_checkpoint(path: Path) -> Mapping[str, Any]:
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(loaded, Mapping):
        raise TypeError(f"OmniSafe checkpoint must contain a mapping: {path}")
    return loaded


def _verify_sac_critic_updates(
    log_dir: Path,
    *,
    start_learning_steps: int,
    update_cycle: int,
    batch_size: int,
    steps_per_epoch: int,
) -> dict[str, Any]:
    """Require nonzero critic-loss rows in the lab fork's progress.csv."""
    progress_files = list(log_dir.rglob("progress.csv"))
    if not progress_files:
        raise RuntimeError("SAC training produced no progress.csv for critic-update evidence")
    progress_path = max(progress_files, key=lambda item: item.stat().st_mtime_ns)
    with progress_path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = set(reader.fieldnames or ())
        metric = "Loss/Loss_reward_critic"
        if metric not in fieldnames:
            raise RuntimeError(
                f"SAC progress.csv is missing the expected critic metric {metric!r}"
            )
        update_rows: list[dict[str, float]] = []
        for row in reader:
            try:
                loss = float(row[metric])
                steps = float(row.get("TotalEnvSteps", "nan"))
            except (TypeError, ValueError):
                continue
            if np.isfinite(loss) and loss != 0.0:
                update_rows.append({"critic_loss": loss, "total_env_steps": steps})
    if not update_rows:
        raise RuntimeError(
            "SAC progress.csv contains no nonzero reward-critic loss; actual critic updates "
            "could not be verified"
        )
    first_steps = update_rows[0]["total_env_steps"]
    if not np.isfinite(first_steps) or not (
        start_learning_steps < first_steps <= start_learning_steps + steps_per_epoch
    ):
        raise RuntimeError(
            "SAC progress does not show its first critic update within one epoch after "
            f"the configured warm-up ({start_learning_steps} steps)"
        )
    return {
        "status": "verified",
        "progress_path": str(progress_path.resolve()),
        "critic_metric": "Loss/Loss_reward_critic",
        "nonzero_critic_loss_rows": len(update_rows),
        "first_update_total_env_steps": update_rows[0]["total_env_steps"],
        "last_update_total_env_steps": update_rows[-1]["total_env_steps"],
        "start_learning_steps": start_learning_steps,
        "update_cycle": update_cycle,
        "batch_size": batch_size,
    }


def _validate_training_options(
    *, run_index: int, trial_index: int, worker_index: int,
    total_steps: int, steps_per_epoch: int, torch_threads: int,
) -> None:
    for label, value in (
        ("run_index", run_index), ("trial_index", trial_index),
        ("worker_index", worker_index),
    ):
        if type(value) is not int or value < 0:
            raise ValueError(f"{label} must be a non-negative integer")
    for label, value in (
        ("total_steps", total_steps), ("steps_per_epoch", steps_per_epoch),
        ("torch_threads", torch_threads),
    ):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{label} must be a positive integer")
    if total_steps % steps_per_epoch:
        raise ValueError("total_steps must be divisible by steps_per_epoch")


def train_policy(
    *,
    family: str,
    algorithm: str,
    seed_plan: Any,
    run_dir: str | Path,
    difficulty: str = DEFAULT_DIFFICULTY,
    forecast_variant: str | None = None,
    run_index: int = 0,
    trial_index: int = 0,
    worker_index: int = 0,
    total_steps: int = 10_000,
    steps_per_epoch: int = 1_000,
    torch_threads: int = 1,
    device: str = "cpu",
    episode_indices: Sequence[int] = DEFAULT_EPISODE_INDICES,
    evaluate: bool = True,
) -> dict[str, Any]:
    """Train one family/algorithm job and write checkpoint plus evaluation evidence.

    The selected checkpoint is the latest saved epoch. Validation and test use
    the same episode indices under distinct ``SeedPlan`` splits. Exceptions
    during training are written to ``evidence.json`` and re-raised.
    """
    from environments.gymnasium_api import FAMILIES

    family = family.lower() if isinstance(family, str) else family
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}; choose from {tuple(FAMILIES)}")
    algorithm = _algorithm_key(algorithm)
    forecast_variant, forecast_mode = _forecast_variant_settings(forecast_variant)
    _validate_seed_plan(family, seed_plan)
    _validate_training_options(
        run_index=run_index, trial_index=trial_index, worker_index=worker_index,
        total_steps=total_steps, steps_per_epoch=steps_per_epoch,
        torch_threads=torch_threads,
    )
    if not isinstance(difficulty, str) or not difficulty:
        raise ValueError("difficulty must be a non-empty string")
    episode_indices = _validate_indices(episode_indices, "episode_indices")
    run_dir = Path(run_dir).expanduser().resolve()
    if run_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing RL run directory: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=False)
    log_dir = run_dir / "omnisafe"
    plan_file_dir = run_dir / "seed_plan"
    config_path = run_dir / "training_config.json"
    evidence_path = run_dir / "evidence.json"
    evidence: dict[str, Any] = {
        "schema_version": EVIDENCE_SCHEMA_VERSION,
        "status": "running",
        "training_status": "running",
        "checkpoint_status": "unavailable",
        "family": family,
        "algorithm": algorithm,
        "omnisafe_algorithm": ALGORITHMS[algorithm],
        "algorithm_kind": _ALGORITHM_KIND[algorithm],
        "difficulty": difficulty,
        "forecast_variant": forecast_variant,
        "forecast_mode": forecast_mode,
        "run_index": run_index,
        "trial_index": trial_index,
        "worker_index": worker_index,
        "training": {
            "total_steps": total_steps,
            "steps_per_epoch": steps_per_epoch,
            "torch_threads": torch_threads,
            "device": device,
        },
        "seed_plan": seed_plan.to_dict(),
        "seed_plan_files": {
            name: str((plan_file_dir / name).resolve())
            for name in ("experiment.json", "world.json", "agent.json")
        },
        "omnisafe_run_dir": str(log_dir.resolve()),
        "config_path": None,
        "checkpoint_path": None,
        "checkpoint_sha256": None,
        "evaluations": {"validation": None, "test": None},
        "error": None,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _json_write(evidence_path, evidence)
    stage = "prepare_config"
    try:
        custom_cfgs = _build_config_from_plan(
            family=family,
            algorithm=algorithm,
            difficulty=difficulty,
            forecast_mode=forecast_mode,
            seed_plan=seed_plan,
            plan_file_dir=plan_file_dir,
            log_dir=log_dir,
            run_index=run_index,
            trial_index=trial_index,
            worker_index=worker_index,
            device=device,
            total_steps=total_steps,
            steps_per_epoch=steps_per_epoch,
            torch_threads=torch_threads,
        )
        if algorithm == "sac":
            evidence["training"]["short_run_overrides"] = {
                key: custom_cfgs["algo_cfgs"][key]
                for key in ("start_learning_steps", "update_cycle", "batch_size")
            }
        _json_write(config_path, custom_cfgs)
        evidence["custom_config_sha256"] = _sha256(config_path)
        evidence["status"] = "training"
        _json_write(evidence_path, evidence)

        stage = "train"
        # Importing the package registers the CMDP IDs before OmniSafe builds Agent.
        import environments  # noqa: F401
        from omnisafe import Agent

        env_id = FAMILIES[family][2]
        learn_result = Agent(
            ALGORITHMS[algorithm], env_id, custom_cfgs=custom_cfgs
        ).learn()
        if isinstance(learn_result, (tuple, list)):
            evidence["omnisafe_learn_return"] = [
                float(value) if isinstance(value, (int, float, np.number)) else str(value)
                for value in learn_result
            ]

        stage = "verify_checkpoint"
        checkpoint = _select_checkpoint(log_dir).resolve()
        saved_config = _config_for_checkpoint(checkpoint).resolve()
        saved_cfg = json.loads(saved_config.read_text(encoding="utf-8"))
        saved_algorithm = saved_cfg.get("algo")
        if _algorithm_key(str(saved_algorithm)) != algorithm:
            raise ValueError(
                f"saved checkpoint config algorithm {saved_algorithm!r} does not match {algorithm!r}"
            )
        if forecast_variant is not None:
            _verify_saved_forecast_mode(saved_cfg, forecast_mode)
        payload = _load_torch_checkpoint(checkpoint)
        if "pi" not in payload:
            raise ValueError(f"checkpoint has no OmniSafe policy actor state ('pi'): {checkpoint}")
        if algorithm == "sac":
            algo_cfg = saved_cfg.get("algo_cfgs", {})
            expected = custom_cfgs["algo_cfgs"]
            if (
                algo_cfg.get("start_learning_steps") != expected["start_learning_steps"]
                or algo_cfg.get("update_cycle") != 1
                or algo_cfg.get("batch_size") != expected["batch_size"]
            ):
                raise RuntimeError("saved SAC config does not contain the requested short-run overrides")
            evidence["off_policy_update_evidence"] = _verify_sac_critic_updates(
                log_dir,
                start_learning_steps=expected["start_learning_steps"],
                update_cycle=expected["update_cycle"],
                batch_size=expected["batch_size"],
                steps_per_epoch=steps_per_epoch,
            )
        evidence.update(
            {
                "status": "trained",
                "training_status": "complete",
                "checkpoint_status": "verified",
                "checkpoint_path": str(checkpoint),
                "checkpoint_sha256": _sha256(checkpoint),
                "config_path": str(saved_config),
                "config_sha256": _sha256(saved_config),
                "selected_checkpoint": {
                    "path": str(checkpoint),
                    "sha256": _sha256(checkpoint),
                    "epoch": _epoch_number(checkpoint),
                },
                "checkpoint_selection": {
                    "rule": "latest_saved_epoch",
                    "validation_used_for_selection": False,
                    "test_used_for_selection": False,
                },
            }
        )
        _json_write(evidence_path, evidence)

        if evaluate:
            for split in ("validation", "test"):
                stage = f"evaluate_{split}"
                try:
                    evidence["evaluations"][split] = evaluate_checkpoint(
                        checkpoint,
                        family=family,
                        seed_plan=seed_plan,
                        split=split,
                        difficulty=difficulty,
                        run_index=run_index,
                        trial_index=trial_index,
                        worker_index=worker_index,
                        episode_indices=episode_indices,
                        device=device,
                        algorithm=algorithm,
                        forecast_variant=forecast_variant,
                    )
                except Exception as error:
                    evidence["evaluations"][split] = {
                        "status": "failed",
                        "split": split,
                        "error": {
                            "type": type(error).__name__,
                            "message": str(error),
                            "traceback": traceback.format_exc(),
                        },
                    }
                _json_write(evidence_path, evidence)
        failed_splits = [
            split for split, record in evidence["evaluations"].items()
            if record is not None and record.get("status") != "complete"
        ]
        evidence["status"] = (
            "complete_with_evaluation_failures" if failed_splits else "complete"
        )
        evidence["training_status"] = "complete"
        evidence["evaluation_failures"] = failed_splits
        evidence["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        _json_write(evidence_path, evidence)
        return evidence
    except BaseException as error:
        if evidence.get("checkpoint_status") == "verified":
            evidence["training_status"] = "complete"
            evidence["status"] = (
                "evaluation_interrupted" if stage.startswith("evaluate_")
                else "post_training_failure"
            )
            split = stage.removeprefix("evaluate_")
            if split in evidence["evaluations"] and evidence["evaluations"][split] is None:
                evidence["evaluations"][split] = {
                    "status": "interrupted",
                    "split": split,
                    "error": {"type": type(error).__name__, "message": str(error)},
                }
        else:
            evidence["status"] = "failed"
            evidence["training_status"] = "failed"
        evidence["error"] = {
            "stage": stage,
            "type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
        }
        evidence["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        _json_write(evidence_path, evidence)
        raise


class _FrozenOmniSafePolicy:
    """Actor wrapper that keeps OmniSafe normalization and action scaling frozen."""

    def __init__(self, actor: Any, env: Any, device: torch.device, normalizer: Mapping[str, Any] | None):
        self._actor = actor
        self._device = device
        self._observation_shape = tuple(env.observation_space.shape)
        self._action_shape = tuple(env.action_space.shape)
        self._action_low = np.asarray(env.action_space.low, dtype=np.float32)
        self._action_high = np.asarray(env.action_space.high, dtype=np.float32)
        self._action_dtype = env.action_space.dtype
        self._normalizer = None
        if normalizer is not None:
            required = {"_mean", "_std", "_clip", "_count"}
            if not required.issubset(normalizer):
                raise ValueError("checkpoint observation normalizer is missing frozen statistics")
            self._normalizer = {
                key: torch.as_tensor(normalizer[key], device=device, dtype=torch.float32)
                for key in required
            }

    def act(self, observation: Any, deterministic: bool = True) -> np.ndarray:
        try:
            values = np.asarray(observation, dtype=np.float32)
        except (TypeError, ValueError, OverflowError) as error:
            raise TypeError("observation must be a finite numeric array") from error
        if values.shape != self._observation_shape:
            raise ValueError(
                f"observation shape {values.shape} does not match policy shape "
                f"{self._observation_shape}"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("observation contains non-finite values")
        tensor = torch.as_tensor(values, device=self._device, dtype=torch.float32)
        if self._normalizer is not None and int(self._normalizer["_count"].item()) > 1:
            stats = self._normalizer
            tensor = torch.clamp(
                (tensor - stats["_mean"]) / stats["_std"],
                -stats["_clip"],
                stats["_clip"],
            )
        with torch.inference_mode():
            action = self._actor.predict(tensor, deterministic=bool(deterministic))
        if isinstance(action, torch.Tensor):
            action = action.detach().to("cpu").numpy()
        normalized = np.asarray(action, dtype=np.float32).reshape(self._action_shape)
        if not np.all(np.isfinite(normalized)):
            raise ValueError("OmniSafe actor produced a non-finite action")
        normalized = np.clip(normalized, -1.0, 1.0)
        action = self._action_low + (normalized + 1.0) * 0.5 * (
            self._action_high - self._action_low
        )
        action = np.clip(action, self._action_low, self._action_high)
        return action.astype(self._action_dtype, copy=False)


def _policy_bundle(
    checkpoint: str | Path,
    *,
    requested_algorithm: str | None,
    env: Any,
    device: str,
) -> _FrozenOmniSafePolicy:
    manifest = read_checkpoint_manifest(checkpoint)
    checkpoint_path_value = manifest.get("checkpoint_path")
    if not checkpoint_path_value:
        raise FileNotFoundError("checkpoint manifest has no selected checkpoint_path")
    checkpoint_path = Path(checkpoint_path_value).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"selected checkpoint does not exist: {checkpoint_path}")
    checkpoint_status = manifest.get("checkpoint_status")
    if checkpoint_status not in (None, "verified", "available"):
        raise ValueError(f"checkpoint is not verified as usable (status={checkpoint_status!r})")
    config_path = Path(manifest.get("config_path") or _config_for_checkpoint(checkpoint_path))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config_algorithm = _algorithm_key(str(config.get("algo", manifest.get("omnisafe_algorithm"))))
    if requested_algorithm is not None and config_algorithm != requested_algorithm:
        raise ValueError(
            f"requested {requested_algorithm!r} policy but checkpoint uses {config_algorithm!r}"
        )
    if manifest.get("family") and getattr(env, "family", None):
        if manifest["family"].lower() != str(env.family).lower():
            raise ValueError(
                f"checkpoint family {manifest['family']!r} does not match "
                f"environment family {env.family!r}"
            )
    torch_device = torch.device(device)
    if torch_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"requested inference device {device!r} is unavailable")
    model_cfg = config.get("model_cfgs")
    if not isinstance(model_cfg, Mapping) or not isinstance(model_cfg.get("actor"), Mapping):
        raise ValueError(f"OmniSafe config has no actor model settings: {config_path}")
    actor_cfg = model_cfg["actor"]
    import gymnasium as gym
    from omnisafe.models.actor import ActorBuilder

    actor_space = gym.spaces.Box(
        low=-1.0,
        high=1.0,
        shape=tuple(env.action_space.shape),
        dtype=np.float32,
    )
    builder = ActorBuilder(
        **{
            "obs_space": env.observation_space,
            "act_space": actor_space,
            "hidden_sizes": list(actor_cfg["hidden_sizes"]),
            "activation": actor_cfg["activation"],
            "weight_initialization_mode": model_cfg["weight_initialization_mode"],
            **(
                {"output_activation": actor_cfg["output_activation"]}
                if "output_activation" in actor_cfg
                and "output_activation" in inspect.signature(ActorBuilder.__init__).parameters
                else {}
            ),
        }
    )
    if (
        "output_activation" in actor_cfg
        and "output_activation" not in inspect.signature(ActorBuilder.__init__).parameters
        and actor_cfg["output_activation"] != "relu"
    ):
        raise NotImplementedError(
            "installed OmniSafe ActorBuilder cannot reproduce saved non-default "
            f"output_activation={actor_cfg['output_activation']!r}"
        )
    actor = builder.build_actor(model_cfg["actor_type"])
    payload = _load_torch_checkpoint(checkpoint_path)
    actor_state = payload.get("pi")
    if not isinstance(actor_state, Mapping):
        raise ValueError(f"checkpoint has no policy state mapping under 'pi': {checkpoint_path}")
    actor.load_state_dict(actor_state)
    actor.to(torch_device)
    actor.eval()
    for parameter in actor.parameters():
        parameter.requires_grad_(False)
    normalizer = payload.get("obs_normalizer") if config.get("algo_cfgs", {}).get("obs_normalize") else None
    if config.get("algo_cfgs", {}).get("obs_normalize") and normalizer is None:
        raise ValueError("config enables observation normalization but checkpoint has no statistics")
    return _FrozenOmniSafePolicy(actor, env, torch_device, normalizer)


def make_policy_factory(
    algorithm: str | None,
    checkpoint: str | Path | Mapping[Any, str | Path],
    *,
    device: str = "cpu",
) -> Callable[..., Any]:
    """Return the comparison-runner factory ``factory(env=, run_seed=)``.

    ``checkpoint`` can be one OmniSafe checkpoint/run directory or a mapping
    from family names (or ``(family, run_seed)`` pairs) to checkpoints. The
    mapping form supports one independently trained policy per benchmark family.
    """
    selected_algorithm = None if algorithm is None else _algorithm_key(algorithm)
    cache: dict[tuple[Any, ...], _FrozenOmniSafePolicy] = {}

    def policy_factory(*, env: Any, run_seed: int) -> _FrozenOmniSafePolicy:
        selected = checkpoint
        if isinstance(checkpoint, Mapping):
            family = str(getattr(env, "family", "")).lower()
            selected = checkpoint.get((family, int(run_seed)))
            if selected is None:
                selected = checkpoint.get(family, checkpoint.get(getattr(env, "family", None)))
            if selected is None:
                raise KeyError(f"no checkpoint supplied for family {family!r}")
        selected_path = Path(selected).expanduser().resolve()
        if selected_path.is_dir():
            evidence = _evidence_path(selected_path)
            if evidence is not None:
                manifest = read_checkpoint_manifest(evidence)
                if manifest.get("checkpoint_path"):
                    selected_path = Path(manifest["checkpoint_path"]).resolve()
        signature = (
            str(selected_path), tuple(env.observation_space.shape),
            tuple(env.action_space.shape), tuple(np.asarray(env.action_space.low).reshape(-1)),
            tuple(np.asarray(env.action_space.high).reshape(-1)), device,
        )
        if signature not in cache:
            cache[signature] = _policy_bundle(
                selected_path,
                requested_algorithm=selected_algorithm,
                env=env,
                device=device,
            )
        return cache[signature]

    return policy_factory


def evaluate_checkpoint(
    checkpoint: str | Path,
    *,
    family: str,
    seed_plan: Any,
    split: str = "test",
    difficulty: str = DEFAULT_DIFFICULTY,
    run_index: int = 0,
    trial_index: int = 0,
    worker_index: int = 0,
    episode_indices: Sequence[int] = DEFAULT_EPISODE_INDICES,
    device: str = "cpu",
    algorithm: str | None = None,
    forecast_variant: str | None = None,
) -> dict[str, Any]:
    """Evaluate one frozen checkpoint on a seeded medium validation or test panel."""
    from Benchmarks.run_multiseed_evaluation import evaluate_episode
    from environments.gymnasium_api import FAMILIES
    from environments.seeded_env import make_seeded_gymnasium_env

    family = family.lower()
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}")
    if split not in {"validation", "test"}:
        raise ValueError("split must be 'validation' or 'test'")
    _validate_seed_plan(family, seed_plan)
    if type(run_index) is not int or run_index < 0:
        raise ValueError("run_index must be a non-negative integer")
    episode_indices = _validate_indices(episode_indices, "episode_indices")
    manifest = read_checkpoint_manifest(checkpoint)
    if forecast_variant is None:
        forecast_variant = manifest.get("forecast_variant")
    forecast_variant, forecast_mode = _forecast_variant_settings(forecast_variant)
    chosen_algorithm = algorithm or manifest.get("algorithm")
    policy_factory = make_policy_factory(chosen_algorithm, checkpoint, device=device)
    episodes: list[dict[str, Any]] = []
    for episode_index in episode_indices:
        created: dict[str, Any] = {}

        def env_factory(selected_family: str, *, difficulty: str, seed: int):
            del seed  # evaluate_episode passes this value back to reset as the episode index
            if selected_family.lower() != family:
                raise ValueError("evaluation factory received a different family")
            forecast_kwargs = (
                {} if forecast_mode is None else {"forecast_mode": forecast_mode}
            )
            env = make_seeded_gymnasium_env(
                family,
                difficulty=difficulty,
                seed_plan=seed_plan,
                split=split,
                run_index=run_index,
                trial_index=trial_index,
                worker_index=worker_index,
                episode_indices=episode_indices,
                **forecast_kwargs,
            )
            created["env"] = env
            return env

        with redirect_stdout(StringIO()):
            result = evaluate_episode(
                family,
                run_index,
                episode_index,
                difficulty=difficulty,
                policy="custom",
                env_factory=env_factory,
                policy_factory=policy_factory,
            )
        env = created["env"]
        result["rawdata"]["seed_manifest"] = env.seed_manifest
        episodes.append(result)

    metric_names = tuple(episodes[0]["metrics"])
    aggregate = {
        name: float(np.mean([episode["metrics"][name] for episode in episodes]))
        for name in metric_names
    }
    return {
        "status": "complete",
        "schema_version": 1,
        "family": family,
        "algorithm": _algorithm_key(chosen_algorithm),
        "forecast_variant": forecast_variant,
        "forecast_mode": forecast_mode,
        "checkpoint_path": manifest["checkpoint_path"],
        "checkpoint_sha256": manifest.get("checkpoint_sha256"),
        "difficulty": difficulty,
        "split": split,
        "run_index": run_index,
        "trial_index": trial_index,
        "worker_index": worker_index,
        "episode_indices": list(episode_indices),
        "seed_plan": seed_plan.to_dict(),
        "aggregate_metrics": aggregate,
        "episodes": episodes,
    }


def train_panel(
    *,
    seed_plans: Mapping[str, Any],
    rl_root: str | Path,
    algorithms: Sequence[str] = tuple(ALGORITHMS),
    difficulty: str = DEFAULT_DIFFICULTY,
    forecast_variant: str | None = None,
    run_index: int = 0,
    trial_index: int = 0,
    worker_index: int = 0,
    total_steps: int = 10_000,
    steps_per_epoch: int = 1_000,
    torch_threads: int = 1,
    device: str = "cpu",
    episode_indices: Sequence[int] = DEFAULT_EPISODE_INDICES,
    evaluate: bool = True,
) -> dict[str, Any]:
    """Train the selected algorithms across all nine families, recording each job.

    Plans are injected by the caller. Jobs run sequentially and independently;
    a failed job receives its own evidence and does not prevent later jobs.
    """
    from environments.gymnasium_api import FAMILIES

    families = tuple(FAMILIES)
    normalized_plans = {str(name).lower(): plan for name, plan in seed_plans.items()}
    if set(normalized_plans) != set(families):
        missing = sorted(set(families) - set(normalized_plans))
        extra = sorted(set(normalized_plans) - set(families))
        raise ValueError(f"seed_plans must cover all nine families; missing={missing}, extra={extra}")
    for family in families:
        _validate_seed_plan(family, normalized_plans[family])
    forecast_variant, forecast_mode = _forecast_variant_settings(forecast_variant)
    algorithm_keys = tuple(dict.fromkeys(_algorithm_key(value) for value in algorithms))
    if not algorithm_keys:
        raise ValueError("algorithms must contain at least one supported selector")
    episode_indices = _validate_indices(episode_indices, "episode_indices")
    _validate_training_options(
        run_index=run_index, trial_index=trial_index, worker_index=worker_index,
        total_steps=total_steps, steps_per_epoch=steps_per_epoch,
        torch_threads=torch_threads,
    )
    rl_root = Path(rl_root).expanduser().resolve()
    panel_path = rl_root / f"panel-run-{run_index:03d}.json"
    run_dirs = [
        rl_root / family / algorithm / f"run-{run_index:03d}"
        for family in families for algorithm in algorithm_keys
    ]
    if panel_path.exists():
        raise FileExistsError(f"refusing to overwrite panel manifest: {panel_path}")
    occupied = [str(path) for path in run_dirs if path.exists()]
    if occupied:
        raise FileExistsError(f"refusing to overwrite existing RL run directory: {occupied[0]}")
    rl_root.mkdir(parents=True, exist_ok=True)
    panel: dict[str, Any] = {
        "schema_version": EVIDENCE_SCHEMA_VERSION,
        "status": "running",
        "rl_root": str(rl_root),
        "difficulty": difficulty,
        "forecast_variant": forecast_variant,
        "forecast_mode": forecast_mode,
        "run_index": run_index,
        "algorithms": list(algorithm_keys),
        "families": list(families),
        "episode_indices": list(episode_indices),
        "selected_checkpoint_rule": "latest_saved_epoch; no validation or test selection",
        "seed_plans": {family: normalized_plans[family].to_dict() for family in families},
        "jobs": [],
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _json_write(panel_path, panel)
    for family in families:
        for algorithm in algorithm_keys:
            run_dir = rl_root / family / algorithm / f"run-{run_index:03d}"
            try:
                result = train_policy(
                    family=family,
                    algorithm=algorithm,
                    seed_plan=normalized_plans[family],
                    run_dir=run_dir,
                    difficulty=difficulty,
                    forecast_variant=forecast_variant,
                    run_index=run_index,
                    trial_index=trial_index,
                    worker_index=worker_index,
                    total_steps=total_steps,
                    steps_per_epoch=steps_per_epoch,
                    torch_threads=torch_threads,
                    device=device,
                    episode_indices=episode_indices,
                    evaluate=evaluate,
                )
            except Exception as error:
                evidence_file = run_dir / "evidence.json"
                job_evidence = (
                    json.loads(evidence_file.read_text(encoding="utf-8"))
                    if evidence_file.is_file()
                    else {"status": "failed", "training_status": "failed"}
                )
                job = {
                    "family": family,
                    "algorithm": algorithm,
                    "status": job_evidence.get("status", "failed"),
                    "training_status": job_evidence.get("training_status", "failed"),
                    "run_dir": str(run_dir),
                    "checkpoint_path": job_evidence.get("checkpoint_path"),
                    "error": job_evidence.get("error") or {
                        "type": type(error).__name__, "message": str(error)
                    },
                }
            else:
                job = {
                    "family": family,
                    "algorithm": algorithm,
                    "status": result["status"],
                    "training_status": result["training_status"],
                    "run_dir": str(run_dir),
                    "checkpoint_path": result.get("checkpoint_path"),
                    "checkpoint_status": result.get("checkpoint_status"),
                    "evaluation_failures": result.get("evaluation_failures", []),
                }
            panel["jobs"].append(job)
            _json_write(panel_path, panel)
    failures = [
        job for job in panel["jobs"]
        if job["training_status"] != "complete" or job.get("evaluation_failures")
    ]
    panel["status"] = "completed_with_failures" if failures else "complete"
    panel["failure_count"] = len(failures)
    panel["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    _json_write(panel_path, panel)
    return panel
