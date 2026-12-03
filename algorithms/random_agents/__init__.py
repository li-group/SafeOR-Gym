"""Reproducible random policies and transition diagnostics."""

from importlib import import_module as _import_module

from .base import EnvironmentRandomAgent, RandomAgent
from .diagnostics import TransitionRecord, as_float, as_numpy, run_random_agent

_FAMILY_MODULES = {
    "ASURandomAgent": "asu_agent",
    "BlendingRandomAgent": "blending_agent",
    "GASURandomAgent": "gasu_agent",
    "GTEPRandomAgent": "gtep_agent",
    "GridStorageRandomAgent": "grid_storage_agent",
    "RTNRandomAgent": "rtn_agent",
    "STNRandomAgent": "stn_agent",
    "SupplyChainRandomAgent": "supply_chain_agent",
    "UnitCommitmentRandomAgent": "unit_commitment_agent",
}


def __getattr__(name: str):
    module_name = _FAMILY_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(_import_module(f".{module_name}", __name__), name)
    globals()[name] = value
    return value


__all__ = [
    "RandomAgent",
    "EnvironmentRandomAgent",
    "TransitionRecord",
    "as_float",
    "as_numpy",
    "run_random_agent",
    *_FAMILY_MODULES,
]
