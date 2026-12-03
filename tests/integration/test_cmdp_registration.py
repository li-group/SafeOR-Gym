"""Isolated canonical CMDP registration and wrapper contract checks.

OmniSafe is optional for SafeOR-Gym development, and the Windows test setup
does not install it.  The subprocess below installs a small registration/API
double before importing the canonical world package. These checks cover the
repository integration contract; they do not exercise OmniSafe training.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import textwrap


REPO_ROOT = Path(__file__).resolve().parents[2]


ISOLATED_CHECK = textwrap.dedent(
    r"""
    import ast
    import hashlib
    import json
    import math
    import sys
    import tempfile
    import types
    from pathlib import Path

    import numpy as np
    import torch
    from gymnasium.spaces import Box


    # Mirror OmniSafe's import surface and per-environment registration hook.
    # The test intentionally overwrites any installed OmniSafe in this child,
    # before importing environments.
    omnisafe_registry = {}
    registration_calls = []

    def package(name):
        module = types.ModuleType(name)
        module.__path__ = []
        module.__codex_test_double__ = True
        sys.modules[name] = module
        return module

    omnisafe = package("omnisafe")
    omnisafe_envs = package("omnisafe.envs")
    omnisafe_core = types.ModuleType("omnisafe.envs.core")
    omnisafe_typing = types.ModuleType("omnisafe.typing")
    omnisafe_common = package("omnisafe.common")
    omnisafe_logger = types.ModuleType("omnisafe.common.logger")

    class CMDP:
        def __init__(self, env_id=None):
            self.env_id = env_id

        @property
        def action_space(self):
            return self._action_space

        @property
        def observation_space(self):
            return self._observation_space

    class Logger:
        def store(self, *_args, **_kwargs):
            return None

    def env_register(cls):
        for registered_id in getattr(cls, "_support_envs", ()):
            omnisafe_registry[registered_id] = cls
            registration_calls.append((registered_id, cls))
        return cls

    def env_unregister(env_id):
        omnisafe_registry.pop(env_id, None)

    omnisafe_core.CMDP = CMDP
    omnisafe_core.env_register = env_register
    omnisafe_core.env_unregister = env_unregister
    omnisafe_envs.CMDP = CMDP
    omnisafe_envs.env_register = env_register
    omnisafe_envs.env_unregister = env_unregister
    omnisafe_typing.OmnisafeSpace = object
    omnisafe_typing.DEVICE_CPU = torch.device("cpu")
    omnisafe_logger.Logger = Logger
    omnisafe.envs = omnisafe_envs
    omnisafe.typing = omnisafe_typing
    omnisafe.common = omnisafe_common
    omnisafe_envs.core = omnisafe_core
    omnisafe_common.logger = omnisafe_logger
    sys.modules.update({
        "omnisafe.envs.core": omnisafe_core,
        "omnisafe.typing": omnisafe_typing,
        "omnisafe.common.logger": omnisafe_logger,
    })

    # Reproduce importing a standalone Grid environment before its shared
    # penalty helper triggers package initialization. The eager legacy
    # registration pass must not bind Grid's top-level ``utils`` module into
    # another family (notably ASU).
    import importlib.util
    grid_directory = (
        Path.cwd()
        / "environments"
        / "envs"
        / "Grid Integrated Energy Storage (GridStorageEnv)"
    )
    grid_path = grid_directory / "gym_env.py"
    sys.path.insert(0, str(grid_directory))
    grid_spec = importlib.util.spec_from_file_location(
        "grid_import_isolation_probe", grid_path
    )
    grid_probe = importlib.util.module_from_spec(grid_spec)
    sys.modules[grid_spec.name] = grid_probe
    grid_spec.loader.exec_module(grid_probe)
    sys.path.remove(str(grid_directory))
    grid_utils = sys.modules["utils"]
    assert Path(grid_utils.__file__).resolve() == (grid_directory / "utils.py").resolve()

    import environments
    from environments.config_generators import (
        GTEPConfigGenerator,
        RTNConfigGenerator,
        STNConfigGenerator,
        UnitCommitmentConfigGenerator,
    )
    import environments.register_cmdp as current_registration

    # Python 3.12 added ast.FunctionDef.type_params.  Omit that optional field
    # recursively so this pinned legacy baseline is portable to Python 3.10+
    # (the project minimum), without invoking Git at test runtime.
    # Baseline: 9f580a3ffbf17fc238c731e42a513fbd67023c8d, original
    # SafeOR_Gym/register_cmdp.py with the namespace replaced by environments.
    # build_and_register_cmdp_env and safeor_make intentionally gained seeded
    # opt-in behavior. This integration check and
    # tests/seeding/test_seeded_runtime.py cover their updated contract, so
    # keep AST pins only for the unchanged path helpers.
    registration_baseline_ast_sha256 = {
        "get_default_config_path": "8167e50edb051984f1b9194638b7764ef7e649baf8fe840d8f5a998d92947b7a",
        "resolve_config_path": "9442a581e73600fbeca4b015dd7cb6880200649fa2ded6d8316508b01259046c",
    }
    current_source = Path(current_registration.__file__).read_text(encoding="utf-8")

    def canonical_ast(node):
        if isinstance(node, ast.AST):
            fields = (
                (field, canonical_ast(value))
                for field, value in ast.iter_fields(node)
                if field != "type_params"
            )
            return (node.__class__.__name__, tuple(fields))
        if isinstance(node, list):
            return tuple(canonical_ast(value) for value in node)
        return node

    def selected_function_hashes(source):
        module = ast.parse(source)
        selected_names = {
            "resolve_config_path",
            "get_default_config_path",
        }
        return {
            node.name: hashlib.sha256(repr(canonical_ast(node)).encode("utf-8")).hexdigest()
            for node in module.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name in selected_names
        }

    assert selected_function_hashes(current_source) == registration_baseline_ast_sha256

    # Nine canonical IDs are defined by the nine environment families.  Keep
    # their additional supported aliases registered as well.
    defaults = [details[1][0] for details in environments.Env_dict.values()]
    supported = {
        env_id
        for details in environments.Env_dict.values()
        for env_id in details[1]
    }
    assert len(environments.Env_dict) == 9
    assert len(defaults) == len(set(defaults)) == 9
    assert set(current_registration._CMDP_CLASS_BY_ENV_ID) == supported
    assert set(omnisafe_registry) == supported
    for env_id in supported:
        assert omnisafe_registry[env_id] is current_registration._CMDP_CLASS_BY_ENV_ID[env_id]
        assert omnisafe_registry[env_id].__mro__[1] is CMDP

    # The canonical package exports the registration helpers directly.
    assert environments.safeor_make is current_registration.safeor_make
    assert environments.get_default_config_path is current_registration.get_default_config_path
    assert environments.resolve_config_path is current_registration.resolve_config_path

    for directory, (class_name, family_ids, config_name) in environments.Env_dict.items():
        env_id = family_ids[0]
        path = current_registration.get_default_config_path(env_id)
        assert path.is_absolute() and path.is_file(), (env_id, path)
        assert path.parent.name == directory
        assert path.parent.parent.name == "envs"
        assert path.name == config_name
        assert current_registration.resolve_config_path(env_id) == path

    # The isolated package import leaves no cross-family top-level `utils`
    # module cached between environment imports.
    assert sys.modules.get("utils") is grid_utils

    def as_float(value):
        if torch.is_tensor(value):
            return float(value.detach().cpu().item())
        return float(np.asarray(value).item())

    def assert_tensor(value, shape):
        assert isinstance(value, torch.Tensor)
        assert value.dtype is torch.float32
        assert value.device.type == "cpu"
        assert tuple(value.shape) == tuple(shape)
        assert torch.isfinite(value).all().item()

    generated_families = (
        ("rtn-v0", RTNConfigGenerator, environments.safeor_make),
        ("stn-v0", STNConfigGenerator, environments.safeor_make),
        ("Capacity-Expansion", GTEPConfigGenerator, environments.safeor_make),
    )
    with tempfile.TemporaryDirectory(prefix="safeor-cmdp-registration-") as temp_dir:
        for env_id, generator_class, make in generated_families:
            config = generator_class(difficulty="xxs", seed=431).generate_config()
            config_path = Path(temp_dir) / f"{env_id.replace('/', '-')}.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")

            env = make(
                env_id,
                config_file=str(config_path),
                device="cpu",
            )
            try:
                assert env._device == "cpu"
                assert env._env.config_file == str(config_path)
                assert env.max_episode_steps == 3

                reset_result = env.reset(seed=19)
                assert isinstance(reset_result, tuple) and len(reset_result) == 2
                observation, reset_info = reset_result
                assert_tensor(observation, env.observation_space.shape)
                assert isinstance(reset_info, dict)

                for _ in range(3):
                    action = torch.zeros(env.action_space.shape, dtype=torch.float32)
                    result = env.step(action)
                    assert isinstance(result, tuple) and len(result) == 6
                    next_observation, reward, cost, terminated, truncated, info = result

                    assert_tensor(next_observation, env.observation_space.shape)
                    assert_tensor(reward, ())
                    assert_tensor(cost, ())
                    assert_tensor(terminated, ())
                    assert_tensor(truncated, ())
                    assert isinstance(info, dict)
                    assert math.isclose(reward.item(), as_float(env._env.reward), rel_tol=1e-6, abs_tol=1e-6)
                    assert math.isclose(cost.item(), as_float(env._env.cost), rel_tol=1e-6, abs_tol=1e-6)
            finally:
                env.close()

        # Unit Commitment must honor the same config_file key as all families.
        uc_config = UnitCommitmentConfigGenerator(difficulty="xxs", seed=431).generate_config(
            env_id="UC-v0",
        )
        uc_config_path = Path(temp_dir) / "unit-commitment-xxs.json"
        uc_config_path.write_text(json.dumps(uc_config), encoding="utf-8")
        assert uc_config["common"]["T"] == 3

        config_file_only = environments.safeor_make(
            "UC-v0",
            config_file=str(uc_config_path),
            device="cpu",
        )
        try:
            assert config_file_only._env.T == 3
            assert config_file_only._env.config_file == str(uc_config_path)
            assert config_file_only._env.num_gen == uc_config["common"]["num_gen"]
        finally:
            config_file_only.close()

        explicit_config_file = environments.safeor_make(
            "UC-v0",
            device="cpu",
            env_init_cfgs={"config_file": str(uc_config_path)},
        )
        try:
            assert explicit_config_file._env.T == 3
            assert explicit_config_file._env.num_gen == uc_config["common"]["num_gen"]
        finally:
            explicit_config_file.close()

    # Distinct sentinels prove that reward and cost come from the base CMDP
    # fields, rather than being reconstructed from the penalized Gym reward.
    class SentinelEnv:
        def __init__(self, env_id, **kwargs):
            self.env_id = env_id
            self.action_space = Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
            self.observation_space = Box(-10.0, 10.0, shape=(3,), dtype=np.float32)
            self.env_spec_log = {}
            self.reward = np.float32(12.5)
            self.cost = np.float32(3.25)
            self.received_config = kwargs
            self.received_action = None

        def reset(self, seed=None, options=None):
            return np.array([1.0, 2.0, 3.0], dtype=np.float32), {"seed": seed}

        def step(self, action):
            self.received_action = action
            self.reward = np.float32(12.5)
            self.cost = np.float32(3.25)
            return (
                np.array([4.0, 5.0, 6.0], dtype=np.float32),
                np.float32(-900.0),
                np.bool_(False),
                np.bool_(True),
                {"native_info": "intentionally discarded by wrapper"},
            )

        def close(self):
            pass

    SentinelCMDP = current_registration.build_and_register_cmdp_env(
        base_env_cls=SentinelEnv,
        wrapper_class_name="SentinelCMDP",
        # build_and_register_cmdp_env eagerly evaluates the default config
        # expression even when env_init_cfgs is present; use a mapped ID.
        support_envs=["Capacity-Expansion"],
    )
    sentinel = SentinelCMDP(env_id="Capacity-Expansion", device="cpu")
    reset_obs, reset_info = sentinel.reset(seed=7)
    assert_tensor(reset_obs, (3,))
    assert reset_obs.tolist() == [1.0, 2.0, 3.0]
    assert reset_info == {"seed": 7}
    sentinel_result = sentinel.step(torch.tensor([0.25, -0.5], dtype=torch.float32))
    assert isinstance(sentinel_result, tuple) and len(sentinel_result) == 6
    obs, reward, cost, terminated, truncated, info = sentinel_result
    assert_tensor(obs, (3,))
    assert_tensor(reward, ())
    assert_tensor(cost, ())
    assert_tensor(terminated, ())
    assert_tensor(truncated, ())
    assert reward.item() == 12.5
    assert cost.item() == 3.25
    assert terminated.item() == 0.0
    assert truncated.item() == 1.0
    assert info == {}
    assert np.array_equal(sentinel._env.received_action, np.array([0.25, -0.5], dtype=np.float32))
    sentinel.close()

    print("CMDP registration and wrapper contract checks passed")
    """
)


def test_cmdp_registration_contract_in_isolated_subprocess() -> None:
    """Load the world package only after installing the OmniSafe test double."""

    child_env = os.environ.copy()
    child_env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", ISOLATED_CHECK],
        cwd=REPO_ROOT,
        env=child_env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, (
        "isolated CMDP integration check failed\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )
    assert "CMDP registration and wrapper contract checks passed" in result.stdout
