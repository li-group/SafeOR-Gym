"""Shared support for solver-free environment tests."""

from __future__ import annotations

import importlib.util
import sys
import types
from contextlib import contextmanager
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
ENV_ROOT = REPO_ROOT / "environments" / "envs"
FIXTURE_ROOT = Path(__file__).resolve().parent / "fixtures"


def _install_omnisafe_stubs():
    if importlib.util.find_spec("omnisafe") is not None:
        return
    modules = {name: types.ModuleType(name) for name in (
        "omnisafe", "omnisafe.typing", "omnisafe.common",
        "omnisafe.common.logger", "omnisafe.envs", "omnisafe.envs.core",
    )}

    class Logger:
        def store(self, *_args, **_kwargs):
            return None

    class CMDP:
        def __init__(self, env_id=None):
            self.env_id = env_id

    def env_register(cls):
        return cls

    modules["omnisafe.typing"].OmnisafeSpace = object
    modules["omnisafe.common.logger"].Logger = Logger
    for name in ("omnisafe.envs", "omnisafe.envs.core"):
        modules[name].CMDP = CMDP
        modules[name].env_register = env_register
    sys.modules.update(modules)


_install_omnisafe_stubs()


@contextmanager
def environment_import_path(directory_name):
    env_dir = ENV_ROOT / directory_name
    sentinel = object()
    prior_utils = sys.modules.pop("utils", sentinel)
    sys.path.insert(0, str(env_dir))
    try:
        yield env_dir
    finally:
        if str(env_dir) in sys.path:
            sys.path.remove(str(env_dir))
        sys.modules.pop("utils", None)
        if prior_utils is not sentinel:
            sys.modules["utils"] = prior_utils


def load_environment_module(directory_name, module_name="gym_env"):
    unique = "safeor_test_" + "_".join(directory_name.replace("(", "_").replace(")", "_").split())
    unique += f"_{module_name}"
    with environment_import_path(directory_name) as env_dir:
        spec = importlib.util.spec_from_file_location(unique, env_dir / f"{module_name}.py")
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load {module_name} from {env_dir}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[unique] = module
        spec.loader.exec_module(module)
        return module


@pytest.fixture(scope="session")
def repo_root():
    return REPO_ROOT


@pytest.fixture(scope="session")
def fixture_root():
    return FIXTURE_ROOT
