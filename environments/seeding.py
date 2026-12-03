"""Categorized, stable seed plans for experiment runs."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import secrets
from collections.abc import Mapping
from pathlib import Path
from typing import Any


_SCHEMA_VERSION = 1
_CATEGORIES = ("learning", "physical_world", "information", "execution")
_ALL_CATEGORIES = ("experiment", *_CATEGORIES)
_AXES = frozenset(("split", "run", "episode", "trial", "worker"))
_FILE_STEM_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{0,127}\Z")
_AXIS_ORDER = ("split", "run", "episode", "trial", "worker")
_MAX_SEED = (1 << 31) - 1
_PAYLOAD_MASK = (1 << 27) - 1
_SPLIT_TAGS = {"train": 4, "validation": 5, "test": 6}


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _keys(value: Mapping[str, Any], *, allowed: set[str], required: set[str], label: str) -> None:
    unknown = set(value) - allowed
    missing = required - set(value)
    if unknown:
        raise ValueError(f"{label} has unknown field(s): {', '.join(sorted(map(str, unknown)))}")
    if missing:
        raise ValueError(f"{label} is missing field(s): {', '.join(sorted(missing))}")


def _name(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or any(ord(character) < 32 or ord(character) == 127 for character in value)
    ):
        raise ValueError(f"{label} must be a valid non-empty name")
    return value


def _file_stem(value: Any, label: str) -> str:
    if not isinstance(value, str) or _FILE_STEM_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{label} must be a valid file name")
    return value


def _seed(value: Any, label: str, *, allow_random: bool) -> int | str:
    if isinstance(value, str) and value == "random":
        if allow_random:
            return value
        raise ValueError(f"{label} must be materialized in a seed plan snapshot")
    if type(value) is not int or not 0 <= value <= _MAX_SEED:
        suffix = " or 'random'" if allow_random else ""
        raise ValueError(f"{label} must be an integer from 0 through {_MAX_SEED}{suffix}")
    return value


def _role_map(value: Any, label: str, *, allow_random: bool) -> dict[str, dict[str, Any]]:
    roles = _mapping(value, label)
    result: dict[str, dict[str, Any]] = {}
    for role, raw_entry in roles.items():
        role = _name(role, f"{label} role")
        entry = _mapping(raw_entry, f"{label}.{role}")
        _keys(entry, allowed={"seed", "vary_by"}, required={"seed", "vary_by"}, label=f"{label}.{role}")
        seed = _seed(entry["seed"], f"{label}.{role}.seed", allow_random=allow_random)
        axes = entry["vary_by"]
        if not isinstance(axes, list):
            raise ValueError(f"{label}.{role}.vary_by must be a list")
        axes = list(axes)
        if any(not isinstance(axis, str) or axis not in _AXES for axis in axes):
            raise ValueError(f"{label}.{role}.vary_by contains an unsupported axis")
        if len(set(axes)) != len(axes):
            raise ValueError(f"{label}.{role}.vary_by cannot contain duplicates")
        axes.sort(key=_AXIS_ORDER.index)
        result[role] = {"seed": seed, "vary_by": list(axes)}
    return result


def _load_json(path: str | Path, label: str) -> dict[str, Any]:
    path = Path(path)
    try:
        with path.open("r", encoding="utf-8") as stream:
            value = json.load(stream)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} is not valid JSON: {path}") from exc
    return dict(_mapping(value, label))


def _materialize(value: int | str) -> int:
    return secrets.randbelow(_MAX_SEED + 1) if value == "random" else value


def _resolve_roles(
    roles: Mapping[str, Mapping[str, Any]],
    *,
    category: str,
    master_seed: int,
    indices: Mapping[str, int | str],
) -> dict[str, int]:
    resolved: dict[str, int] = {}
    for role, entry in roles.items():
        seed = entry["seed"]
        axes = entry["vary_by"]
        if not axes:
            resolved[role] = seed
            continue
        payload = {
            "role": f"{category}.{role}",
            "master_seed": master_seed,
            "seed": seed,
            "axes": [[axis, indices[axis]] for axis in axes],
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        digest = hashlib.sha256(encoded).digest()
        value = int.from_bytes(digest[:4], "big") & _PAYLOAD_MASK
        if "split" in axes:
            # Four low bits reserve distinct tags for train, validation, and test.
            value = (value << 4) | _SPLIT_TAGS.get(indices["split"], 0)
        resolved[role] = value
    return resolved


class SeedPlan:
    """A materialized seed configuration that resolves role seeds on demand."""

    def __init__(
        self,
        *,
        family: str,
        agent: str,
        config: Mapping[str, Any],
        analysis: Mapping[str, Any] | None = None,
    ) -> None:
        self.family = family
        self.agent = agent
        self._config = copy.deepcopy(dict(config))
        self._analysis = copy.deepcopy(dict(analysis or {}))

    @classmethod
    def from_files(
        cls,
        experiment_file: str | Path | None = None,
        world_file: str | Path | None = None,
        agent_file: str | Path | None = None,
        *,
        family: str = "rtn",
        agent: str = "random",
        overrides: Mapping[str, Any] | None = None,
    ) -> "SeedPlan":
        """Load the default experiment, family world, and agent seed files."""
        family = _file_stem(family, "family")
        agent = _file_stem(agent, "agent")
        seed_dir = Path(__file__).resolve().parent / "seed_configs"
        experiment_path = experiment_file if experiment_file is not None else seed_dir / "experiment.json"
        world_path = world_file if world_file is not None else seed_dir / f"{family}.json"
        agent_path = (
            agent_file
            if agent_file is not None
            else Path(__file__).resolve().parent.parent / "algorithms" / "seed_configs" / f"{agent}.json"
        )

        experiment_doc = _load_json(experiment_path, "experiment file")
        world_doc = _load_json(world_path, "world file")
        agent_doc = _load_json(agent_path, "agent file")

        _keys(
            experiment_doc,
            allowed={"schema_version", "experiment", "information", "analysis"},
            required={"schema_version", "experiment", "information"},
            label="experiment file",
        )
        if type(experiment_doc["schema_version"]) is not int or experiment_doc["schema_version"] != _SCHEMA_VERSION:
            raise ValueError(f"experiment file schema_version must be {_SCHEMA_VERSION}")
        experiment_meta = _mapping(experiment_doc["experiment"], "experiment file.experiment")
        _keys(experiment_meta, allowed={"master_seed"}, required={"master_seed"}, label="experiment file.experiment")
        master_seed = _seed(experiment_meta["master_seed"], "experiment.master_seed", allow_random=True)

        _keys(
            world_doc,
            allowed={"schema_version", "family", "physical_world"},
            required={"schema_version", "family", "physical_world"},
            label="world file",
        )
        if type(world_doc["schema_version"]) is not int or world_doc["schema_version"] != _SCHEMA_VERSION:
            raise ValueError(f"world file schema_version must be {_SCHEMA_VERSION}")
        declared_family = _file_stem(world_doc["family"], "world file.family")
        if declared_family != family:
            raise ValueError(f"world file declares family {declared_family!r}, requested {family!r}")

        _keys(
            agent_doc,
            allowed={"agent", "learning", "execution"},
            required={"agent", "learning", "execution"},
            label="agent file",
        )
        declared_agent = _file_stem(agent_doc["agent"], "agent file.agent")
        if declared_agent != agent:
            raise ValueError(f"agent file declares agent {declared_agent!r}, requested {agent!r}")

        config: dict[str, Any] = {
            "experiment": {"master_seed": master_seed},
            "learning": _role_map(agent_doc["learning"], "learning", allow_random=True),
            "physical_world": _role_map(world_doc["physical_world"], "physical_world", allow_random=True),
            "information": _role_map(experiment_doc["information"], "information", allow_random=True),
            "execution": _role_map(agent_doc["execution"], "execution", allow_random=True),
        }
        analysis = _role_map(experiment_doc["analysis"], "analysis", allow_random=True) if "analysis" in experiment_doc else {}
        _apply_overrides(config, analysis, overrides)

        config["experiment"]["master_seed"] = _materialize(config["experiment"]["master_seed"])
        for category in _CATEGORIES:
            for entry in config[category].values():
                entry["seed"] = _materialize(entry["seed"])
        for entry in analysis.values():
            entry["seed"] = _materialize(entry["seed"])
        return cls(family=family, agent=agent, config=config, analysis=analysis)

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "SeedPlan":
        """Restore a fully materialized snapshot without drawing new seeds."""
        state = _mapping(state, "seed plan state")
        allowed = {"schema_version", "family", "agent", *_ALL_CATEGORIES, "analysis"}
        required = {"schema_version", "family", "agent", *_ALL_CATEGORIES}
        _keys(state, allowed=allowed, required=required, label="seed plan state")
        if type(state["schema_version"]) is not int or state["schema_version"] != _SCHEMA_VERSION:
            raise ValueError(f"seed plan state schema_version must be {_SCHEMA_VERSION}")
        family = _file_stem(state["family"], "seed plan state.family")
        agent = _file_stem(state["agent"], "seed plan state.agent")
        experiment = _mapping(state["experiment"], "seed plan state.experiment")
        _keys(experiment, allowed={"master_seed"}, required={"master_seed"}, label="seed plan state.experiment")
        config: dict[str, Any] = {
            "experiment": {
                "master_seed": _seed(experiment["master_seed"], "experiment.master_seed", allow_random=False)
            }
        }
        for category in _CATEGORIES:
            config[category] = _role_map(state[category], category, allow_random=False)
        analysis = _role_map(state.get("analysis", {}), "analysis", allow_random=False)
        return cls(family=family, agent=agent, config=config, analysis=analysis)

    def resolve(
        self,
        *,
        split: str = "train",
        run_index: int = 0,
        episode_index: int = 0,
        trial_index: int = 0,
        worker_index: int = 0,
    ) -> dict[str, dict[str, int]]:
        """Resolve five experiment categories to integer seeds.

        Keep physical_world seeds with evaluator-side environment setup; they must
        not be exposed through agent observations or prompts.
        """
        indices: dict[str, int | str] = {
            "split": _name(split, "split"),
            "run": _index(run_index, "run_index"),
            "episode": _index(episode_index, "episode_index"),
            "trial": _index(trial_index, "trial_index"),
            "worker": _index(worker_index, "worker_index"),
        }
        resolved: dict[str, dict[str, int]] = {
            "experiment": {"master_seed": self._config["experiment"]["master_seed"]}
        }
        for category in _CATEGORIES:
            resolved[category] = _resolve_roles(
                self._config[category],
                category=category,
                master_seed=self._config["experiment"]["master_seed"],
                indices=indices,
            )
        return resolved

    def resolve_analysis(
        self,
        *,
        split: str = "train",
        run_index: int = 0,
        episode_index: int = 0,
        trial_index: int = 0,
        worker_index: int = 0,
    ) -> dict[str, int]:
        """Resolve optional analysis seeds separately from agent input."""
        indices: dict[str, int | str] = {
            "split": _name(split, "split"),
            "run": _index(run_index, "run_index"),
            "episode": _index(episode_index, "episode_index"),
            "trial": _index(trial_index, "trial_index"),
            "worker": _index(worker_index, "worker_index"),
        }
        return _resolve_roles(
            self._analysis,
            category="analysis",
            master_seed=self._config["experiment"]["master_seed"],
            indices=indices,
        )

    @property
    def analysis(self) -> dict[str, dict[str, Any]]:
        return copy.deepcopy(self._analysis)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot with all random entries materialized."""
        result: dict[str, Any] = {
            "schema_version": _SCHEMA_VERSION,
            "family": self.family,
            "agent": self.agent,
        }
        result.update(copy.deepcopy(self._config))
        if self._analysis:
            result["analysis"] = copy.deepcopy(self._analysis)
        return result

    def state_dict(self) -> dict[str, Any]:
        return self.to_dict()


def _index(value: Any, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _apply_overrides(
    config: dict[str, Any],
    analysis: dict[str, Any],
    overrides: Mapping[str, Any] | None,
) -> None:
    if overrides is None:
        return
    overrides = _mapping(overrides, "overrides")
    categories = {*_ALL_CATEGORIES, "analysis"}
    for category, raw_roles in overrides.items():
        if not isinstance(category, str) or category not in categories:
            raise ValueError(f"overrides has unknown category {category!r}")
        roles = _mapping(raw_roles, f"overrides.{category}")
        if category == "experiment":
            _keys(roles, allowed={"master_seed"}, required=set(), label="overrides.experiment")
            if "master_seed" in roles:
                config["experiment"]["master_seed"] = _seed(
                    roles["master_seed"], "overrides.experiment.master_seed", allow_random=True
                )
            continue

        target = analysis if category == "analysis" else config[category]
        for role, raw_entry in roles.items():
            role = _name(role, f"overrides.{category} role")
            if type(raw_entry) is int or (isinstance(raw_entry, str) and raw_entry == "random"):
                patch = {"seed": _seed(raw_entry, f"overrides.{category}.{role}", allow_random=True)}
            else:
                patch = dict(_mapping(raw_entry, f"overrides.{category}.{role}"))
                _keys(patch, allowed={"seed", "vary_by"}, required=set(), label=f"overrides.{category}.{role}")
                if "seed" in patch:
                    patch["seed"] = _seed(
                        patch["seed"], f"overrides.{category}.{role}.seed", allow_random=True
                    )
            current = copy.deepcopy(target.get(role, {"vary_by": []}))
            current.update(patch)
            if "seed" not in current:
                raise ValueError(f"overrides.{category}.{role} must provide a seed")
            if "vary_by" not in current:
                current["vary_by"] = []
            target[role] = _role_map(
                {role: current}, f"overrides.{category}", allow_random=True
            )[role]


class SeedStream:
    """A replayable episode-index cursor over a SeedPlan."""

    def __init__(
        self,
        plan: SeedPlan,
        *,
        split: str = "train",
        run_index: int = 0,
        worker_index: int = 0,
        start_episode: int = 0,
        trial_index: int = 0,
    ) -> None:
        if not isinstance(plan, SeedPlan):
            raise TypeError("plan must be a SeedPlan")
        self.plan = plan
        self.split = _name(split, "split")
        self.run_index = _index(run_index, "run_index")
        self.worker_index = _index(worker_index, "worker_index")
        self.trial_index = _index(trial_index, "trial_index")
        self._episode_index = _index(start_episode, "start_episode")

    @property
    def episode_index(self) -> int:
        return self._episode_index

    def next(self) -> dict[str, dict[str, int]]:
        result = self.plan.resolve(
            split=self.split,
            run_index=self.run_index,
            episode_index=self._episode_index,
            trial_index=self.trial_index,
            worker_index=self.worker_index,
        )
        self._episode_index += 1
        return result

    def __iter__(self) -> "SeedStream":
        return self

    def __next__(self) -> dict[str, dict[str, int]]:
        return self.next()

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": _SCHEMA_VERSION,
            "plan": self.plan.to_dict(),
            "split": self.split,
            "run_index": self.run_index,
            "worker_index": self.worker_index,
            "trial_index": self.trial_index,
            "episode_index": self._episode_index,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        restored = type(self).from_state_dict(state)
        self.__dict__.update(restored.__dict__)

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "SeedStream":
        state = _mapping(state, "seed stream state")
        fields = {
            "schema_version", "plan", "split", "run_index",
            "worker_index", "trial_index", "episode_index",
        }
        _keys(state, allowed=fields, required=fields, label="seed stream state")
        if type(state["schema_version"]) is not int or state["schema_version"] != _SCHEMA_VERSION:
            raise ValueError(f"seed stream state schema_version must be {_SCHEMA_VERSION}")
        return cls(
            SeedPlan.from_state_dict(state["plan"]),
            split=state["split"],
            run_index=state["run_index"],
            worker_index=state["worker_index"],
            trial_index=state["trial_index"],
            start_episode=state["episode_index"],
        )
