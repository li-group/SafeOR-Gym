"""Greedy policies and environment-specific greedy agents."""

from importlib import import_module as _import_module

from .base import ActionEvaluator, CandidateFactory, GreedyAgent, GreedyAgentBase

_FAMILY_MODULES = {
    "ASUGreedyAgent": "asu_agent",
    "BlendingGreedyAgent": "blending_agent",
    "GASUGreedyAgent": "gasu_agent",
    "GTEPGreedyAgent": "gtep_agent",
    "GridStorageGreedyAgent": "grid_storage_agent",
    "RTNGreedyAgent": "rtn_agent",
    "STNGreedyAgent": "stn_agent",
    "SupplyChainGreedyAgent": "supply_chain_agent",
    "UnitCommitmentGreedyAgent": "unit_commitment_agent",
}


def __getattr__(name: str):
    module_name = _FAMILY_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(_import_module(f".{module_name}", __name__), name)
    globals()[name] = value
    return value


__all__ = [
    "ActionEvaluator",
    "CandidateFactory",
    "GreedyAgent",
    "GreedyAgentBase",
    *_FAMILY_MODULES,
]
