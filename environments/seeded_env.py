"""Opt-in episode-indexed seeding for native and formal SafeOR environments.

The privileged seed_manifest is for evaluators; do not forward it to policies.
reset(seed=n) selects episode index n, not a policy seed. Native reset options
are forwarded unchanged and cannot override the seed plan. State snapshots
preserve the seed stream, not simulator state.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
import numbers
import random
import tempfile
import warnings
from contextlib import contextmanager
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

_TOPOLOGY_ATTRIBUTES = (
    "resources", "materials", "reactants", "intermediates", "products",
    "equipments", "task_names", "sources", "demands", "regions", "Buses",
    "generators", "lines",
)
_TOPOLOGY_CONFIG_KEYS = (
    "reactants", "intermediates", "products", "equipments", "tasks",
    "sources", "demands", "regions", "buses", "generators", "lines",
)
_SECRET_INFO_KEYS = (
    "seed", "physical_world", "actual_truth", "future_truth", "forecast_target",
    "forecast_realization", "oracle_snapshot", "seed_manifest",
)


def _json_copy(value: Any) -> Any:
    return json.loads(json.dumps(value, allow_nan=False))


@contextmanager
def _preserve_global_rng_state():
    """Keep episode composition/reset out of learner-global RNG streams."""

    python_state = random.getstate()
    numpy_state = np.random.get_state()
    try:
        import torch
    except ImportError:
        torch = None
    torch_cpu_state = None if torch is None else torch.random.get_rng_state()
    cuda_initialized = bool(
        torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized()
    )
    cuda_states = torch.cuda.get_rng_state_all() if cuda_initialized else None
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        if torch is not None:
            torch.random.set_rng_state(torch_cpu_state)
            if cuda_initialized:
                torch.cuda.set_rng_state_all(cuda_states)


def _json_identity(value: Any) -> Any:
    if hasattr(value, "to_dict") and callable(value.to_dict):
        value = value.to_dict()
    elif dataclasses.is_dataclass(value):
        value = dataclasses.asdict(value)
    elif not isinstance(value, Mapping) and hasattr(value, "__dict__"):
        value = {
            key: item for key, item in vars(value).items()
            if not key.startswith("_") and not callable(item)
        }
    else:
        value = {"type": f"{type(value).__module__}.{type(value).__qualname__}"}
    try:
        return _json_copy(value)
    except (TypeError, ValueError):
        return {"type": f"{type(value).__module__}.{type(value).__qualname__}"}


def _canonical(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return _canonical(value.tolist())
    if isinstance(value, Mapping):
        return tuple((str(key), _canonical(item)) for key, item in value.items())
    if isinstance(value, (tuple, list)):
        return tuple(_canonical(item) for item in value)
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _space_signature(space: Any) -> Any:
    spaces = getattr(space, "spaces", None)
    if isinstance(spaces, Mapping):
        layout = tuple((key, _space_signature(child)) for key, child in spaces.items())
    elif isinstance(spaces, (tuple, list)):
        layout = tuple(_space_signature(child) for child in spaces)
    else:
        layout = None
    return (
        f"{type(space).__module__}.{type(space).__qualname__}",
        tuple(getattr(space, "shape", ()) or ()),
        str(getattr(space, "dtype", "")),
        getattr(space, "n", None),
        _canonical(getattr(space, "nvec", None)),
        _canonical(getattr(space, "start", None)),
        _canonical(getattr(space, "low", None)),
        _canonical(getattr(space, "high", None)),
        layout,
    )


def _observation_schema_signature(space: Any) -> Any:
    """Compare observation type/layout without episode-dependent numeric bounds."""
    spaces = getattr(space, "spaces", None)
    if isinstance(spaces, Mapping):
        layout = tuple(
            (key, _observation_schema_signature(child)) for key, child in spaces.items()
        )
    elif isinstance(spaces, (tuple, list)):
        layout = tuple(_observation_schema_signature(child) for child in spaces)
    else:
        layout = None
    return (
        f"{type(space).__module__}.{type(space).__qualname__}",
        tuple(getattr(space, "shape", ()) or ()),
        str(getattr(space, "dtype", "")),
        getattr(space, "n", None),
        _canonical(getattr(space, "nvec", None)),
        _canonical(getattr(space, "start", None)),
        layout,
    )


def _cohort_observation_space(space: Any) -> gym.spaces.Box:
    if not isinstance(space, gym.spaces.Box) or len(space.shape) != 1:
        raise TypeError("seeded SafeOR observations must use a flat Box space")
    return gym.spaces.Box(
        low=-np.inf, high=np.inf, shape=space.shape, dtype=np.float32
    )


def _native_topology(env: Any) -> tuple[Any, ...]:
    result = []
    for name in _TOPOLOGY_ATTRIBUTES:
        if not hasattr(env, name):
            continue
        value = getattr(env, name)
        if isinstance(value, Mapping):
            signature = tuple(str(key) for key in value)
        elif isinstance(value, (tuple, list)):
            signature = tuple(str(getattr(item, "name", item)) for item in value)
        else:
            continue
        result.append((name, signature))
    return tuple(result)


def _config_topology(config: Mapping[str, Any]) -> tuple[Any, ...]:
    return tuple(
        (key, tuple(str(name) for name in config[key]))
        for key in _TOPOLOGY_CONFIG_KEYS
        if isinstance(config.get(key), Mapping)
    )


def _filter_policy_info(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            key: _filter_policy_info(item)
            for key, item in value.items()
            if not any(token in str(key).lower() for token in _SECRET_INFO_KEYS)
        }
    if isinstance(value, list):
        return [_filter_policy_info(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_filter_policy_info(item) for item in value)
    return value


def _seed_roles(
    seeds: Mapping[str, Any],
    externally_consumed: set[str],
    externally_inactive: Mapping[str, str],
    capabilities: Mapping[str, Any],
) -> dict[str, list[dict[str, str]]]:
    consumed: list[dict[str, str]] = []
    inactive: list[dict[str, str]] = []

    def visit(value: Any, prefix: tuple[str, ...] = ()) -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                visit(item, (*prefix, str(key)))
            return
        role = ".".join(prefix)
        if len(prefix) >= 2 and prefix[0] == "physical_world":
            capability = capabilities.get("physical_world", {}).get(prefix[1], {})
            status = capability.get("status", "unsupported")
            if status == "consumed":
                consumed.append({"role": role, "consumer": "seeded configuration composition"})
            else:
                note = capability.get("note") or f"seed capability is {status}"
                inactive.append({"role": role, "reason": note})
        elif prefix == ("information", "forecast_error"):
            consumed.append({"role": role, "consumer": "native environment reset seed"})
        elif role in externally_consumed:
            consumed.append({"role": role, "consumer": "external training/evaluation runtime"})
        else:
            inactive.append({
                "role": role,
                "reason": externally_inactive.get(
                    role, "not independently consumed by this runtime"
                ),
            })

    visit(seeds)
    return {"consumed": consumed, "inactive": inactive}


def _generate_seeded_config(
    family: str,
    difficulty: str,
    seeds: dict[str, Any],
    base_config: dict[str, Any] | None,
    forecast_kwargs: dict[str, Any],
) -> dict[str, Any]:
    from .seeded_configs import generate_seeded_config

    return generate_seeded_config(
        family, difficulty, seeds=seeds, base_config=base_config, **forecast_kwargs
    )


@dataclass
class _Candidate:
    native: Any
    owned_dir: tempfile.TemporaryDirectory
    config: dict[str, Any]
    episode_index: int
    seeds: dict[str, Any]
    manifest: dict[str, Any]


class _SeedRuntime:
    """Shared seed/config lifecycle for the native and formal wrappers."""

    def __init__(
        self,
        base_env_cls: type,
        env_id: str,
        *,
        family: str,
        difficulty: str,
        seed_plan: Any = None,
        seed_config: dict[str, Any] | None = None,
        base_config_file: str | Path | None = None,
        device: str = "cpu",
        native_kwargs: dict[str, Any] | None = None,
        split: str = "train",
        run_index: int = 0,
        trial_index: int = 0,
        worker_index: int = 0,
        episode_indices: list[int] | tuple[int, ...] | None = None,
    ) -> None:
        from .gymnasium_api import FAMILIES

        family = str(family).lower()
        if family not in FAMILIES:
            raise ValueError(
                f"unsupported seeded family {family!r}; choose one of {tuple(FAMILIES)}"
            )
        if seed_plan is not None and seed_config is not None:
            raise ValueError("pass either seed_plan or seed_config, not both")
        self.base_env_cls = base_env_cls
        self.env_id = env_id
        self.family = family
        self.difficulty = difficulty
        self.device = device
        self.split = str(split)
        self.run_index = _episode_number(run_index)
        self.trial_index = _episode_number(trial_index)
        self.worker_index = _episode_number(worker_index)

        kwargs = dict(native_kwargs or {})
        if base_config_file is None:
            base_config_file = kwargs.pop("config_file", None)
        else:
            kwargs.pop("config_file", None)
        self.base_config_file = (
            None if base_config_file is None else Path(base_config_file).expanduser().resolve()
        )
        self.base_config = None
        if self.base_config_file is not None:
            self.base_config = json.loads(self.base_config_file.read_text(encoding="utf-8"))
            if not isinstance(self.base_config, dict):
                raise ValueError("base configuration must be a JSON object")
        self._base_config_sha256 = (
            None if self.base_config is None else hashlib.sha256(
                json.dumps(
                    self.base_config, sort_keys=True, separators=(",", ":"), allow_nan=False
                ).encode("utf-8")
            ).hexdigest()
        )

        envelope: dict[str, Any] = {}
        if isinstance(seed_config, str):
            seed_config = json.loads(seed_config)
        if isinstance(seed_config, Mapping) and (
            "plan_files" in seed_config or "seed_plan_files" in seed_config
        ):
            envelope = dict(seed_config)
            seed_config = None
        plan_files = kwargs.pop("seed_plan_files", None)
        if plan_files is not None:
            envelope.setdefault("plan_files", plan_files)
        overrides = kwargs.pop("overrides", kwargs.pop("seed_overrides", None))
        if overrides is None:
            overrides = envelope.get("overrides")
        agent = str(kwargs.pop("agent", envelope.get("agent", "random")))
        for key, value in (
            ("split", envelope.get("split")),
            ("run_index", envelope.get("run_index")),
            ("trial_index", envelope.get("trial_index")),
            ("worker_index", envelope.get("worker_index")),
        ):
            if value is not None:
                if key == "split":
                    self.split = str(value)
                elif key == "run_index":
                    self.run_index = _episode_number(value)
                elif key == "trial_index":
                    self.trial_index = _episode_number(value)
                else:
                    self.worker_index = _episode_number(value)
        if seed_plan is None and seed_config is None:
            from .seeding import SeedPlan

            plan_state = envelope.get("plan_state")
            if plan_state is not None:
                seed_plan = SeedPlan.from_state_dict(plan_state)
                if seed_plan.family != family or seed_plan.agent != agent:
                    raise ValueError("materialized seed plan family/agent does not match its envelope")
            else:
                files = envelope.get("plan_files", envelope.get("seed_plan_files", {})) or {}
                seed_plan = SeedPlan.from_files(
                    experiment_file=files.get("experiment_file"),
                    world_file=files.get("world_file"),
                    agent_file=files.get("agent_file"),
                    family=family,
                    agent=agent,
                    overrides=overrides,
                )
        plan_family = getattr(seed_plan, "family", family)
        if str(plan_family).lower() != family:
            raise ValueError(
                f"SeedPlan family {plan_family!r} does not match environment family {family!r}"
            )
        self.seed_plan = seed_plan
        self.static_seed_config = None if seed_config is None else _json_copy(seed_config)
        self._plan_identity = _json_identity(seed_plan) if seed_plan is not None else None
        self._externally_consumed = set(envelope.get("externally_consumed_roles", ()))
        self._externally_inactive = dict(envelope.get("externally_inactive_roles", {}) or {})
        self.episode_indices = self._validate_panel(episode_indices)
        self.panel_cursor = 0
        self.next_index = 0
        self.active = False
        self.closed = False
        self.current: _Candidate | None = None
        self.last_manifest: dict[str, Any] | None = None
        self._carried_log: dict[str, float] = {}
        self._native_kwargs = kwargs
        self._forecast_kwargs = self._make_forecast_kwargs(kwargs)
        initial = self._build_candidate(0, validate=False)
        self.current = initial
        self.last_manifest = copy.deepcopy(initial.manifest)

    @staticmethod
    def _validate_panel(values: Any) -> tuple[int, ...] | None:
        if values is None:
            return None
        panel = tuple(_episode_number(value) for value in values)
        if not panel:
            raise ValueError("episode_indices must contain at least one index")
        return panel

    @staticmethod
    def _make_forecast_kwargs(kwargs: Mapping[str, Any]) -> dict[str, Any]:
        result = {
            key: kwargs[key]
            for key in ("forecast_mode", "forecast_noise_std", "forecast_bias")
            if key in kwargs
        }
        forecast = kwargs.get("forecast")
        if isinstance(forecast, Mapping):
            for source, target in (
                ("mode", "forecast_mode"),
                ("noise_std", "forecast_noise_std"),
                ("bias", "forecast_bias"),
            ):
                if source in forecast and target not in result:
                    result[target] = forecast[source]
        return result

    def _resolve_seeds(self, episode_index: int) -> dict[str, Any]:
        seeds = (
            self.static_seed_config
            if self.seed_plan is None
            else self.seed_plan.resolve(
                split=self.split,
                run_index=self.run_index,
                episode_index=episode_index,
                trial_index=self.trial_index,
                worker_index=self.worker_index,
            )
        )
        if not isinstance(seeds, Mapping):
            raise TypeError("resolved seed configuration must be a nested JSON object")
        return _json_copy(seeds)

    def _manifest(
        self, episode_index: int, seeds: dict[str, Any], config: dict[str, Any]
    ) -> dict[str, Any]:
        from .seeded_configs import seed_capabilities

        capabilities = seed_capabilities(self.family)
        digest = hashlib.sha256(
            json.dumps(
                config, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode("utf-8")
        ).hexdigest()
        return {
            "family": self.family,
            "episode_index": episode_index,
            "seeds": _json_copy(seeds),
            "config_sha256": digest,
            "seed_roles": _seed_roles(
                seeds, self._externally_consumed, self._externally_inactive,
                capabilities,
            ),
            "seed_capabilities": capabilities,
        }

    def _build_candidate(
        self, episode_index: int, *, validate: bool = True
    ) -> _Candidate:
        seeds = self._resolve_seeds(episode_index)
        with _preserve_global_rng_state():
            config = _generate_seeded_config(
                self.family, self.difficulty, seeds, copy.deepcopy(self.base_config),
                dict(self._forecast_kwargs),
            )
        if not isinstance(config, dict):
            raise TypeError("generate_seeded_config must return a JSON object")
        config = _json_copy(config)
        owned_dir = tempfile.TemporaryDirectory(prefix=f"safeor-seeded-{self.family}-")
        native = None
        try:
            path = Path(owned_dir.name) / "config.json"
            path.write_text(json.dumps(config, allow_nan=False), encoding="utf-8")
            with _preserve_global_rng_state():
                native = self.base_env_cls(
                    env_id=self.env_id,
                    config_file=str(path),
                    device=self.device,
                    **self._native_kwargs,
                )
            candidate = _Candidate(
                native=native, owned_dir=owned_dir, config=config,
                episode_index=episode_index, seeds=seeds,
                manifest=self._manifest(episode_index, seeds, config),
            )
            if validate and self.current is not None:
                self._validate_candidate(candidate, self.current)
            return candidate
        except Exception:
            if native is not None:
                try:
                    native.close()
                except Exception:
                    pass
            owned_dir.cleanup()
            raise

    @staticmethod
    def _validate_candidate(candidate: _Candidate, reference: _Candidate) -> None:
        if _space_signature(candidate.native.action_space) != _space_signature(
            reference.native.action_space
        ):
            raise ValueError("seeded reset changed action-space schema or bounds")
        if _observation_schema_signature(candidate.native.observation_space) != (
            _observation_schema_signature(reference.native.observation_space)
        ):
            raise ValueError("seeded reset changed observation-space schema or order")
        old_topology = (_config_topology(reference.config), _native_topology(reference.native))
        new_topology = (_config_topology(candidate.config), _native_topology(candidate.native))
        if new_topology != old_topology:
            raise ValueError("seeded reset changed environment topology or ordering")

    @staticmethod
    def _forecast_reset_seed(seeds: Mapping[str, Any]) -> int:
        information = seeds.get("information", {})
        value = information.get("forecast_error", 0) if isinstance(information, Mapping) else 0
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            raise TypeError("information.forecast_error must be an integer seed")
        return int(value)

    def select_index(self, explicit_seed: Any) -> tuple[int, int]:
        if explicit_seed is not None:
            index = _episode_number(explicit_seed)
            cursor = self.panel_cursor
            if self.episode_indices is not None and index in self.episode_indices:
                cursor = (self.episode_indices.index(index) + 1) % len(self.episode_indices)
            return index, cursor
        if self.episode_indices is not None:
            return self.episode_indices[self.panel_cursor], (
                self.panel_cursor + 1
            ) % len(self.episode_indices)
        return self.next_index, self.panel_cursor

    def dispose_candidate(self, candidate: _Candidate) -> None:
        try:
            candidate.native.close()
        finally:
            candidate.owned_dir.cleanup()

    def commit(
        self,
        candidate: _Candidate,
        *,
        episode_index: int,
        next_cursor: int,
        close_old: Any = None,
    ) -> None:
        old = self.current
        if old is not None:
            self._carry_log(old.native)
            try:
                with _preserve_global_rng_state():
                    old.native.close() if close_old is None else close_old()
            except Exception as error:
                warnings.warn(f"closing the previous seeded environment failed: {error}")
            finally:
                if close_old is None:
                    old.owned_dir.cleanup()
        self.current = candidate
        self.last_manifest = copy.deepcopy(candidate.manifest)
        self.next_index = episode_index + 1
        self.panel_cursor = next_cursor
        self.active = True

    def _carry_log(self, native: Any) -> None:
        values = getattr(native, "env_spec_log", {})
        if not isinstance(values, Mapping):
            return
        for key, value in values.items():
            if hasattr(value, "detach"):
                value = value.detach().cpu().item()
            self._carried_log[key] = self._carried_log.get(key, 0.0) + float(value)

    def env_spec_log(self) -> dict[str, float]:
        result = dict(self._carried_log)
        if self.current is not None:
            values = getattr(self.current.native, "env_spec_log", {})
            if isinstance(values, Mapping):
                for key, value in values.items():
                    if hasattr(value, "detach"):
                        value = value.detach().cpu().item()
                    result[key] = result.get(key, 0.0) + float(value)
        return result

    def clear_env_spec_log(self) -> None:
        for key in self._carried_log:
            self._carried_log[key] = 0.0
        if self.current is not None:
            values = getattr(self.current.native, "env_spec_log", {})
            if isinstance(values, Mapping):
                for key in values:
                    values[key] = 0.0

    def at_boundary(self) -> bool:
        if not self.active or self.current is None:
            return True
        native = self.current.native
        if bool(getattr(native, "terminated", False)) or bool(
            getattr(native, "truncated", False)
        ):
            return True
        horizon, timestep = getattr(native, "T", None), getattr(native, "t", None)
        return horizon is not None and timestep is not None and int(timestep) >= int(horizon)

    def state_dict(self) -> dict[str, Any]:
        if self.seed_plan is not None:
            from .seeding import SeedPlan

            if not isinstance(self.seed_plan, SeedPlan):
                raise RuntimeError(
                    "state restoration requires a replayable SeedPlan; "
                    "custom resolvers are not checkpointed"
                )
            plan_snapshot = self.seed_plan.to_dict()
        else:
            plan_snapshot = None
        return {
            "version": 1,
            "family": self.family,
            "seed_plan_materialized": {
                "seed_plan": copy.deepcopy(plan_snapshot),
                "plan_identity": copy.deepcopy(self._plan_identity),
                "static_seed_config": copy.deepcopy(self.static_seed_config),
                "base_config_sha256": self._base_config_sha256,
                "externally_consumed_roles": sorted(self._externally_consumed),
                "externally_inactive_roles": dict(self._externally_inactive),
                "context": {
                    "split": self.split,
                    "run_index": self.run_index,
                    "trial_index": self.trial_index,
                    "worker_index": self.worker_index,
                    "difficulty": self.difficulty,
                    "env_id": self.env_id,
                },
            },
            "next_index": self.next_index,
            "episode_indices": self.episode_indices,
            "panel_cursor": self.panel_cursor,
            "last_manifest": (
                None if self.last_manifest is None else _json_copy(self.last_manifest)
            ),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if not self.at_boundary():
            raise RuntimeError("seed stream restoration is supported only at episode boundaries")
        if state.get("version") != 1 or state.get("family") != self.family:
            raise ValueError("incompatible seeded environment state")
        saved = state.get("seed_plan_materialized", {})
        current = {
            "seed_plan": (
                None if self.seed_plan is None else self.seed_plan.to_dict()
            ),
            "plan_identity": self._plan_identity,
            "static_seed_config": self.static_seed_config,
            "base_config_sha256": self._base_config_sha256,
            "externally_consumed_roles": sorted(self._externally_consumed),
            "externally_inactive_roles": self._externally_inactive,
            "context": {
                "split": self.split,
                "run_index": self.run_index,
                "trial_index": self.trial_index,
                "worker_index": self.worker_index,
                "difficulty": self.difficulty,
                "env_id": self.env_id,
            },
        }
        if any(saved.get(key) != value for key, value in current.items()):
            raise ValueError(
                "saved state uses a different seed plan, base configuration, or context"
            )
        panel = self._validate_panel(state.get("episode_indices"))
        if panel != self.episode_indices:
            raise ValueError("saved state uses a different episode panel")
        cursor = int(state.get("panel_cursor", 0))
        if panel is not None and not 0 <= cursor < len(panel):
            raise ValueError("saved panel cursor is out of range")
        self.next_index = _episode_number(state.get("next_index"))
        self.panel_cursor = cursor
        manifest = state.get("last_manifest")
        self.last_manifest = None if manifest is None else _json_copy(manifest)

    def close(self, close_current: Any = None) -> None:
        if self.current is not None:
            self._carry_log(self.current.native)
            try:
                with _preserve_global_rng_state():
                    self.current.native.close() if close_current is None else close_current()
            finally:
                if close_current is None:
                    self.current.owned_dir.cleanup()
                self.current = None
        self.active = False
        self.closed = True


def _episode_number(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError("episode index must be an integer")
    index = int(value)
    if index < 0:
        raise ValueError("episode index must be non-negative")
    return index


class SeededNativeEnv:
    """Proxy a native Gym environment, rebuilding it atomically on each reset.

    reset(seed=n) selects an episode index. options are forwarded to native
    reset and cannot override the seed plan. Reset info contains only the
    episode index; resolved seeds are available only through seed_manifest.
    """

    def __init__(
        self,
        base_env_cls: type,
        env_id: str,
        *,
        family: str,
        difficulty: str = "m",
        seed_plan: Any = None,
        seed_config: dict[str, Any] | None = None,
        base_config_file: str | Path | None = None,
        device: str = "cpu",
        **nativekwargs: Any,
    ) -> None:
        panel = nativekwargs.pop("episode_indices", None)
        split = nativekwargs.pop("split", nativekwargs.pop("seed_split", "train"))
        run_index = nativekwargs.pop("run_index", 0)
        trial_index = nativekwargs.pop("trial_index", 0)
        worker_index = nativekwargs.pop("worker_index", 0)
        self._runtime = _SeedRuntime(
            base_env_cls, env_id, family=family, difficulty=difficulty,
            seed_plan=seed_plan, seed_config=seed_config,
            base_config_file=base_config_file, device=device,
            native_kwargs=nativekwargs, split=split, run_index=run_index,
            trial_index=trial_index, worker_index=worker_index,
            episode_indices=panel,
        )
        self._cohort_observation_space = _cohort_observation_space(
            self._runtime.current.native.observation_space
        )

    def __getattr__(self, name: str) -> Any:
        runtime = object.__getattribute__(self, "_runtime")
        if runtime.current is None:
            raise AttributeError(name)
        return getattr(runtime.current.native, name)

    @property
    def seed_manifest(self) -> dict[str, Any] | None:
        manifest = self._runtime.last_manifest
        return None if manifest is None else _json_copy(manifest)

    @property
    def env_spec_log(self) -> dict[str, float]:
        return self._runtime.env_spec_log()

    @property
    def observation_space(self) -> gym.spaces.Box:
        return self._cohort_observation_space

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None):
        runtime = self._runtime
        if runtime.closed:
            raise RuntimeError("cannot reset a closed seeded environment")
        index, cursor = runtime.select_index(seed)
        candidate = runtime._build_candidate(index)
        try:
            with _preserve_global_rng_state():
                observation, _ = candidate.native.reset(
                    seed=runtime._forecast_reset_seed(candidate.seeds), options=options
                )
        except Exception:
            runtime.dispose_candidate(candidate)
            raise
        runtime.commit(candidate, episode_index=index, next_cursor=cursor)
        return observation, {"episode_index": index}

    def step(self, action: Any):
        result = self._runtime.current.native.step(action)
        if isinstance(result, tuple) and len(result) >= 5:
            if bool(result[2]) or bool(result[3]):
                self._runtime.active = False
            if isinstance(result[-1], Mapping):
                result = (*result[:-1], _filter_policy_info(result[-1]))
        return result

    def render(self, *args: Any, **kwargs: Any):
        return self._runtime.current.native.render(*args, **kwargs)

    def spec_log(self, logger: Any) -> None:
        for key, value in self.env_spec_log.items():
            logger.store({key: float(value)})
        self._runtime.clear_env_spec_log()

    def state_dict(self) -> dict[str, Any]:
        """Save seed-stream state; simulator state is intentionally omitted."""

        return self._runtime.state_dict()

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self._runtime.load_state_dict(state)

    def close(self) -> None:
        self._runtime.close()


class SeededGymnasiumEnv(gym.Env):
    """Gymnasium wrapper that rebuilds SafeORGymnasiumEnv around each native."""

    metadata = {"render_modes": ["human"], "render_fps": 1}

    def __init__(
        self,
        family: str,
        *,
        difficulty: str = "m",
        seed_plan: Any = None,
        seed_config: dict[str, Any] | None = None,
        base_config_file: str | Path | None = None,
        split: str = "train",
        run_index: int = 0,
        trial_index: int = 0,
        worker_index: int = 0,
        episode_indices: list[int] | tuple[int, ...] | None = None,
        render_mode: str | None = None,
        cost_limit: float = 0.0,
        numerical_cost_tolerance: float = 1e-5,
        forecast_tool: str | None = None,
        forecast_service: Any = None,
        device: str = "cpu",
        **nativekwargs: Any,
    ) -> None:
        super().__init__()
        from .gymnasium_api import FAMILIES, _load

        family = str(family).lower()
        if family not in FAMILIES:
            raise ValueError(
                f"unsupported seeded family {family!r}; choose one of {tuple(FAMILIES)}"
            )
        directory, class_name, env_id, _ = FAMILIES[family]
        self.family = family
        self.render_mode = render_mode
        self._safe_options = {
            "family": family, "render_mode": render_mode, "cost_limit": cost_limit,
            "numerical_cost_tolerance": numerical_cost_tolerance,
            "forecast_tool": forecast_tool, "forecast_service": forecast_service,
        }
        self._runtime = _SeedRuntime(
            getattr(_load(directory), class_name), env_id,
            family=family, difficulty=difficulty, seed_plan=seed_plan,
            seed_config=seed_config, base_config_file=base_config_file,
            device=device, native_kwargs=nativekwargs, split=split,
            run_index=run_index, trial_index=trial_index,
            worker_index=worker_index, episode_indices=episode_indices,
        )
        with _preserve_global_rng_state():
            self._safe_env = self._safe_wrapper(self._runtime.current)
        self.action_space = self._safe_env.action_space
        self.observation_space = _cohort_observation_space(
            self._safe_env.observation_space
        )

    def _safe_wrapper(self, candidate: _Candidate):
        from .gymnasium_api import SafeORGymnasiumEnv

        with _preserve_global_rng_state():
            return SafeORGymnasiumEnv(
                candidate.native, owned_tempdir=candidate.owned_dir, **self._safe_options
            )

    @property
    def unwrapped(self):
        return self

    @property
    def seed_manifest(self) -> dict[str, Any] | None:
        """Privileged evaluator record, retained after close for audit."""

        manifest = self._runtime.last_manifest
        return None if manifest is None else _json_copy(manifest)

    def __getattr__(self, name: str) -> Any:
        safe_env = object.__getattribute__(self, "__dict__").get("_safe_env")
        if safe_env is None:
            raise AttributeError(name)
        return getattr(safe_env, name)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        runtime = self._runtime
        if runtime.closed:
            raise RuntimeError("cannot reset a closed seeded environment")
        # Initialize Gymnasium's own np_random for EnvChecker/API compliance.
        # World sampling remains driven only by the resolved seed plan below.
        super().reset(seed=seed)
        index, cursor = runtime.select_index(seed)
        candidate = runtime._build_candidate(index)
        safe_candidate = None
        try:
            safe_candidate = self._safe_wrapper(candidate)
            if _space_signature(safe_candidate.action_space) != _space_signature(
                self._safe_env.action_space
            ):
                raise ValueError("seeded reset changed formal action-space schema or bounds")
            if _observation_schema_signature(safe_candidate.observation_space) != (
                _observation_schema_signature(self._safe_env.observation_space)
            ):
                raise ValueError("seeded reset changed formal observation-space schema")
            with _preserve_global_rng_state():
                observation, _ = safe_candidate.reset(
                    seed=runtime._forecast_reset_seed(candidate.seeds), options=options
                )
        except Exception:
            if safe_candidate is None:
                runtime.dispose_candidate(candidate)
            else:
                try:
                    safe_candidate.close()
                except Exception:
                    runtime.dispose_candidate(candidate)
            raise
        old_safe = self._safe_env
        runtime.commit(
            candidate, episode_index=index, next_cursor=cursor, close_old=old_safe.close
        )
        self._safe_env = safe_candidate
        return observation, {"episode_index": index}

    def step(self, action: Any):
        result = self._safe_env.step(action)
        if result[2] or result[3]:
            self._runtime.active = False
        return result

    def render(self):
        return self._safe_env.render()

    def privileged_evaluation_diagnostics(self) -> dict[str, Any]:
        return self._safe_env.privileged_evaluation_diagnostics()

    def state_dict(self) -> dict[str, Any]:
        """Save seed-stream state; simulator state is intentionally omitted."""

        return self._runtime.state_dict()

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self._runtime.load_state_dict(state)

    def close(self) -> None:
        if self._runtime.current is not None:
            self._runtime.close(close_current=self._safe_env.close)
            self._safe_env = None


def make_seeded_gymnasium_env(
    family: str,
    *,
    difficulty: str = "m",
    seed_plan: Any = None,
    seed_config: dict[str, Any] | None = None,
    base_config_file: str | Path | None = None,
    split: str = "train",
    run_index: int = 0,
    trial_index: int = 0,
    worker_index: int = 0,
    episode_indices: list[int] | tuple[int, ...] | None = None,
    **kwargs: Any,
) -> SeededGymnasiumEnv:
    """Build an episode-rebuilding formal Gymnasium environment."""

    return SeededGymnasiumEnv(
        family, difficulty=difficulty, seed_plan=seed_plan, seed_config=seed_config,
        base_config_file=base_config_file, split=split, run_index=run_index,
        trial_index=trial_index, worker_index=worker_index,
        episode_indices=episode_indices, **kwargs,
    )


__all__ = ["SeededNativeEnv", "SeededGymnasiumEnv", "make_seeded_gymnasium_env"]

