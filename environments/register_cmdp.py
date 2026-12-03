from __future__ import annotations

from typing import Any, Dict, Optional, Tuple, Type, List
from pathlib import Path
import random
import torch

import os
import sys
import warnings
import torch

import time
import numpy as np
import gymnasium as gym
from gymnasium.spaces import Box, Dict, Discrete, MultiDiscrete
from gymnasium.utils import seeding
import json
import torch as th
import torch.nn as nn
import torch.nn.functional as F
import os, sys

from omnisafe.envs.core import CMDP

import random
from typing import Any, ClassVar, List, Tuple, Optional
from omnisafe.envs import env_register

import torch as th
import yaml
import os
import numpy as np
from .environments import Env_dict
_PKG_ROOT = Path(__file__).resolve().parent  # .../environments
_CMDP_CLASS_BY_ENV_ID: Dict[str, Type] = {}

    
def package_root() -> Path:
    """Absolute path to the environments package directory."""
    return Path(__file__).resolve().parent


def get_default_config_path(env_id: str) -> Path:
    """
    Return the default config file path (as a Path) for a given env_id.
    """
    dir_name = find_key_by_inner_value(Env_dict, env_id)
    if dir_name is None:
        raise ValueError(
            f"No default config mapping found for env_id='{env_id}'. "
            f"Please pass environment_config_file_path explicitly."
        )

    cfg_name = Env_dict[dir_name][2]
    return package_root() / "envs" / dir_name / cfg_name


def resolve_config_path(env_id: str, config_file: Optional[str | Path] = None) -> Path:
    """
    If config_file is provided, return it as an absolute Path (relative paths resolved from CWD).
    Otherwise return the package default for env_id.
    """
    if config_file is None:
        return get_default_config_path(env_id)
    return Path(config_file).expanduser().resolve()



def _canonical_seed_family(env_id: str) -> str:
    """Map only declared SafeOR IDs to canonical seeded families."""
    from .gymnasium_api import FAMILIES

    for family, (_directory, _class_name, canonical_id, _generator) in FAMILIES.items():
        if env_id == canonical_id:
            return family
    raise ValueError(f"no seeded-family mapping for environment ID {env_id!r}")


def build_and_register_cmdp_env(
    *,
    base_env_cls: Type,                 # e.g., ASUEnv
    wrapper_class_name: str,            # e.g., "ASU_env_safe"
    support_envs: List[str],            # e.g., ["ASU1"]
):
    """
    Dynamically creates and registers an OmniSafe CMDP wrapper around `base_env_cls`.

    Returns:
        The newly created wrapper class (already decorated with @env_register).
    """

    #@env_register
    class _GeneratedCMDP(CMDP):
        _support_envs = support_envs
        need_auto_reset_wrapper = True  
        need_time_limit_wrapper = True  
        num_envs = 1

        def __init__(self, env_id: str, **kwargs: Any) -> None:
            super().__init__(env_id)

            self._device = kwargs.get(
                "device",
                "cuda" if torch.cuda.is_available() else "cpu",
            )

            # Copy before consuming opt-in seed settings so caller config remains intact.
            top_seed_config = kwargs.pop("seed_config", None)
            top_seed_plan = kwargs.pop("seed_plan", None)
            raw_env_init_cfgs = kwargs.get("env_init_cfgs")
            if raw_env_init_cfgs is None:
                env_init_cfgs = {}
                if top_seed_config is None and top_seed_plan is None:
                    env_init_cfgs["config_file"] = resolve_config_path(support_envs[0])
            else:
                env_init_cfgs = dict(raw_env_init_cfgs or {})
            init_seed_config = env_init_cfgs.pop("seed_config", None)
            if top_seed_config is not None and init_seed_config is not None:
                raise ValueError("seed_config must be supplied in one CMDP location only")
            seed_config = top_seed_config if top_seed_config is not None else init_seed_config
            init_seed_plan = env_init_cfgs.pop("seed_plan", None)
            if top_seed_plan is not None and init_seed_plan is not None:
                raise ValueError("seed_plan must be supplied in one CMDP location only")
            seed_plan = top_seed_plan if top_seed_plan is not None else init_seed_plan
            if seed_config is not None or seed_plan is not None:
                from .seeded_env import SeededNativeEnv

                explicit_base = "base_config_file" in env_init_cfgs
                base_config_file = env_init_cfgs.pop("base_config_file", None)
                config_file = env_init_cfgs.pop("config_file", None)
                if not explicit_base:
                    base_config_file = config_file
                device = env_init_cfgs.pop("device", kwargs.get("device", self._device))
                difficulty = env_init_cfgs.pop("difficulty", "m")
                self._env = SeededNativeEnv(
                    base_env_cls,
                    env_id,
                    family=_canonical_seed_family(env_id),
                    seed_plan=seed_plan,
                    seed_config=seed_config,
                    base_config_file=base_config_file,
                    device=device,
                    difficulty=difficulty,
                    **env_init_cfgs,
                )
            else:
                self._env = base_env_cls(env_id=env_id, **env_init_cfgs)

            self._action_space = self._env.action_space
            self._observation_space = self._env.observation_space

        def reset(
            self,
            seed: Optional[int] = None,
            options: Optional[Dict[str, Any]] = None,
        ) -> Tuple[torch.Tensor, Dict[str, Any]]:
            obs, info = self._env.reset(seed=seed, options=options)
            return torch.as_tensor(obs, dtype=torch.float32, device=self._device), info

        def step(
            self,
            action: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
            # gym env expects numpy
            obs, _, terminated, truncated, info = self._env.step(
                action.detach().cpu().numpy()
            )

            # You said your env stores these on self._env
            cost = self._env.cost
            reward = self._env.reward

            obs, reward, cost, terminated, truncated = (
                torch.as_tensor(x, dtype=torch.float32, device=self._device)
                for x in (obs, reward, cost, terminated, truncated)
            )

            # Return empty dict to match your current behavior
            return obs, reward, cost, terminated, truncated, {}

        @property
        def max_episode_steps(self) -> Optional[int]:
            return getattr(self._env, "T", None)

        def render(self) -> Any:
            return self._env.render()

        def close(self) -> None:
            self._env.close()

        def set_seed(self, seed: int) -> None:
            random.seed(seed)

        def spec_log(self, logger: "Logger") -> None:
            if (
                hasattr(type(self._env), "seed_manifest")
                and callable(getattr(type(self._env), "spec_log", None))
            ):
                self._env.spec_log(logger)
                return
            for key, value in self.env_spec_log.items():
                logger.store({key: float(value)})
                self.env_spec_log[key] = 0.0

        @property
        def seed_manifest(self):
            return getattr(self._env, "seed_manifest", None)

        @property
        def env_spec_log(self):
            return self._env.env_spec_log

    # Make the class show up with your chosen name in logs/debugging
    _GeneratedCMDP.__name__ = wrapper_class_name
    _GeneratedCMDP.__qualname__ = wrapper_class_name
    _GeneratedCMDP.__module__ = __name__
    registered_class = env_register(_GeneratedCMDP)
    for _eid in support_envs:
        _CMDP_CLASS_BY_ENV_ID[_eid] = registered_class
    return registered_class

def find_key_by_inner_value(dictionary, g):
    for key, value in dictionary.items():
        if len(value) > 1 and isinstance(value[1], list):
            if g in value[1]:
                return key
    return None
def safeor_make(env_id: str, config_file: str | None = None, **kwargs):
    """
    Instantiate the registered CMDP wrapper for env_id, passing config_file down
    into base env via env_init_cfgs.
    """
    try:
        cmdp_cls = _CMDP_CLASS_BY_ENV_ID[env_id]
    except KeyError as e:
        raise ValueError(
            f"No CMDP registered for env_id='{env_id}'. "
            f"Did you import environments (or otherwise call build_and_register_cmdp_env) first?"
        ) from e
    env_init_cfgs = kwargs.get("env_init_cfgs", {}) or {}
    seeded_opt_in = (
        kwargs.get("seed_config") is not None
        or kwargs.get("seed_plan") is not None
        or "seed_config" in env_init_cfgs
        or "seed_plan" in env_init_cfgs
    )
    if config_file is None and not seeded_opt_in:
        dir_name = find_key_by_inner_value(Env_dict,env_id)
        if dir_name is None:
            raise ValueError(
                f"No default config mapping found for env_id='{env_id}'. "
                f"Please pass config_file explicitly."
            )

        # Env_dict[dir_name] is like [a, [b, c], d] -> take d as the filename
        cfg_name = Env_dict[dir_name][2]
        config_file = str(_PKG_ROOT / "envs" / dir_name / cfg_name)
    env_init_cfgs = dict(kwargs.pop("env_init_cfgs", {}) or {})
    if config_file is not None:
        env_init_cfgs = {"config_file": config_file, **env_init_cfgs}

    return cmdp_cls(env_id=env_id, env_init_cfgs=env_init_cfgs, **kwargs)
