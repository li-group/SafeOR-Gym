"""Fresh-process checks for legacy ``utils`` isolation during package import."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]


_IMPORT_CHECK = textwrap.dedent(
    r"""
    import importlib
    import importlib.util
    import sys
    import types
    from pathlib import Path

    # Keep CMDP registration enabled without requiring OmniSafe in test runs.
    registry = {}
    omnisafe = types.ModuleType("omnisafe")
    omnisafe.__path__ = []
    omnisafe_envs = types.ModuleType("omnisafe.envs")
    omnisafe_envs.__path__ = []
    omnisafe_core = types.ModuleType("omnisafe.envs.core")
    omnisafe_typing = types.ModuleType("omnisafe.typing")
    omnisafe_common = types.ModuleType("omnisafe.common")
    omnisafe_common.__path__ = []
    omnisafe_logger = types.ModuleType("omnisafe.common.logger")

    class CMDP:
        pass

    def env_register(cls):
        for env_id in getattr(cls, "_support_envs", ()):
            registry[env_id] = cls
        return cls

    omnisafe_core.CMDP = CMDP
    omnisafe_core.env_register = env_register
    omnisafe_envs.env_register = env_register
    omnisafe_envs.core = omnisafe_core
    omnisafe_typing.OmnisafeSpace = object
    omnisafe_logger.Logger = type("Logger", (), {})
    omnisafe.envs = omnisafe_envs
    omnisafe.common = omnisafe_common
    omnisafe_common.logger = omnisafe_logger
    sys.modules.update(
        {
            "omnisafe": omnisafe,
            "omnisafe.envs": omnisafe_envs,
            "omnisafe.envs.core": omnisafe_core,
            "omnisafe.typing": omnisafe_typing,
            "omnisafe.common": omnisafe_common,
            "omnisafe.common.logger": omnisafe_logger,
        }
    )

    root = Path.cwd()
    family_directories = {
        "Grid": "Grid Integrated Energy Storage (GridStorageEnv)",
        "ASU": "Production Scheduling in Air Separation Unit (ASUEnv)",
    }
    caller_family = sys.argv[1]
    caller_directory = root / "environments" / "envs" / family_directories[caller_family]

    # Preload one family's unqualified helper, then import its native module.
    # That native module imports environments.penalties, triggering the eager
    # package registration pass while the caller's ``utils`` is live.
    utils_spec = importlib.util.spec_from_file_location("utils", caller_directory / "utils.py")
    caller_utils = importlib.util.module_from_spec(utils_spec)
    sys.modules["utils"] = caller_utils
    utils_spec.loader.exec_module(caller_utils)
    sys.path.insert(0, str(caller_directory))
    probe_spec = importlib.util.spec_from_file_location(
        f"{caller_family.lower()}_import_isolation_probe",
        caller_directory / "gym_env.py",
    )
    probe = importlib.util.module_from_spec(probe_spec)
    sys.modules[probe_spec.name] = probe
    probe_spec.loader.exec_module(probe)
    sys.path.remove(str(caller_directory))

    assert sys.modules.get("utils") is caller_utils
    import environments
    assert sys.modules.get("utils") is caller_utils
    assert set(registry) == {
        env_id
        for details in environments.Env_dict.values()
        for env_id in details[1]
    }

    other_family = "ASU" if caller_family == "Grid" else "Grid"
    other_directory = family_directories[other_family]
    other_module = importlib.import_module(
        f"environments.envs.{other_directory}.gym_env"
    )
    if caller_family == "Grid":
        assert probe.assign_env_config.__globals__ is caller_utils.__dict__
        assert other_module.decode_action.__globals__ is not caller_utils.__dict__
        assert other_module.load_config.__globals__ is other_module.decode_action.__globals__
    else:
        assert probe.decode_action.__globals__ is caller_utils.__dict__
        assert other_module.assign_env_config.__globals__ is not caller_utils.__dict__
        assert (
            other_module.flatten_and_track_mappings.__globals__
            is other_module.assign_env_config.__globals__
        )

    assert sys.modules.get("utils") is caller_utils
    """
)


@pytest.mark.parametrize("caller_family", ["Grid", "ASU"])
def test_eager_registration_isolates_legacy_utils_in_both_import_orders(
    caller_family: str,
) -> None:
    child_env = os.environ.copy()
    child_env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", _IMPORT_CHECK, caller_family],
        cwd=REPO_ROOT,
        env=child_env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, (
        f"{caller_family}-first import-isolation check failed\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )
