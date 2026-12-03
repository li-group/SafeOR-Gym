import os
import sys
from .environments import Env_dict
import importlib
from pathlib import Path
from typing import Optional
current_dir_name = os.path.dirname(os.path.abspath(__file__))
try:
    from .register_cmdp import (
        build_and_register_cmdp_env, safeor_make, find_key_by_inner_value,
        resolve_config_path, get_default_config_path,
    )
except ModuleNotFoundError as error:
    if not error.name.startswith("omnisafe"):
        raise
    build_and_register_cmdp_env = None

    def safeor_make(*_args, **_kwargs):
        raise ImportError("OmniSafe is required for safeor_make; use make_gymnasium_env or multiagent instead")

if build_and_register_cmdp_env is not None:
    for dir_name in Env_dict:
        path = os.path.join(current_dir_name, "envs", dir_name)
        # Legacy environments import a top-level module named ``utils``.
        # Preserve any caller's module (for example, the Grid utils module
        # loaded before importing environments.penalties) and make sure each
        # family resolves its own utils while it is registered.
        missing_utils = object()
        previous_utils = sys.modules.pop("utils", missing_utils)
        sys.path.insert(0, path)
        try:
            module = importlib.import_module(f"{__name__}.envs.{dir_name}.gym_env")
            gym_env_class = getattr(module, Env_dict[dir_name][0])
            build_and_register_cmdp_env(
                base_env_cls=gym_env_class,
                wrapper_class_name=Env_dict[dir_name][0] + '_safe',
                support_envs=Env_dict[dir_name][1],
            )
        finally:
            sys.path.remove(path)
            sys.modules.pop('utils', None)
            if previous_utils is not missing_utils:
                sys.modules['utils'] = previous_utils

def optimal_simulation_actions(env,solver,tee: bool = True, raise_on_infeasible: bool = True):
    if build_and_register_cmdp_env is None:
        raise ImportError("OmniSafe is required for optimal_simulation_actions")
    env_gym = env._env
    env_id = env_gym.env_id
    dir_name = find_key_by_inner_value(Env_dict,env_id)
    path = os.path.join(current_dir_name, "envs", dir_name)
    sys.path.insert(0, path)
    try:
        module = importlib.import_module(f"{__name__}.envs.{dir_name}.full_space_opt")
        func = getattr(module, 'optimal_simulation')
        return func(env_gym,solver,tee, raise_on_infeasible)
    finally:
        sys.path.remove(path)
        sys.modules.pop('utils', None)


# Formal Gymnasium environments are registered under the ``SafeOR/`` namespace.
from .gymnasium_api import make_gymnasium_env, register_gymnasium_environments
from .tensor_env import TensorEnvSpec, TorchVectorEnv, make_tensor_env, make_tensor_spec

register_gymnasium_environments()

__all__ = [
    "Env_dict",
    "make_gymnasium_env",
    "make_tensor_env",
    "make_tensor_spec",
    "TensorEnvSpec",
    "TorchVectorEnv",
    "optimal_simulation_actions",
    "register_gymnasium_environments",
    "safeor_make",
]
    
    
    
