"""Load solver modules from the canonical ``environments/envs`` package."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType


_ENVIRONMENT_ROOT = Path(__file__).resolve().parents[1] / "environments" / "envs"
_ENVIRONMENT_DIRECTORIES = {
    "asu": "Production Scheduling in Air Separation Unit (ASUEnv)",
    "blending": "Multiperiod Blending Problem(BlendingEnv)",
    "gasu": "Integrated scheduling and maintenance (SchedMaintEnv)",
}


def environment_asset_path(family: str, filename: str) -> Path:
    """Return a canonical asset path for a named physical environment."""

    try:
        directory = _ENVIRONMENT_DIRECTORIES[family]
    except KeyError as error:
        raise ValueError(f"no canonical environment asset directory for {family!r}") from error
    return _ENVIRONMENT_ROOT / directory / filename


def load_environment_module(family: str, filename: str, module_name: str) -> ModuleType:
    """Load a standalone environment helper from its canonical asset path."""

    cached = sys.modules.get(module_name)
    if cached is not None:
        return cached
    path = environment_asset_path(family, filename)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load environment helper from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    return module


__all__ = ["environment_asset_path", "load_environment_module"]
