"""Inference adapters for externally trained reinforcement-learning policies."""

from importlib import import_module as _import_module

from .base import RLAgent, RLAgentBase, RLPolicyUnavailableError

_FAMILY_MODULES = {
    "ASURLAgent": "asu_agent",
    "BlendingRLAgent": "blending_agent",
    "GASURLAgent": "gasu_agent",
    "GTEPRLAgent": "gtep_agent",
    "GridStorageRLAgent": "grid_storage_agent",
    "RTNRLAgent": "rtn_agent",
    "STNRLAgent": "stn_agent",
    "SupplyChainRLAgent": "supply_chain_agent",
    "UnitCommitmentRLAgent": "unit_commitment_agent",
}


def __getattr__(name: str):
    module_name = _FAMILY_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(_import_module(f".{module_name}", __name__), name)
    globals()[name] = value
    return value


__all__ = ["RLAgent", "RLAgentBase", "RLPolicyUnavailableError", *_FAMILY_MODULES]
