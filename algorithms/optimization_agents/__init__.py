"""Optimization policies and solver adapters."""

from importlib import import_module as _import_module

from .base import (
    ActionExtractor,
    OptimizationAgent,
    OptimizationAgentBase,
    OptimizationResult,
    SolveCallback,
)

_FAMILY_MODULES = {
    "ASUOptimizationAgent": "asu_agent",
    "ASURollingOptimizationAgent": "asu_agent",
    "BlendingOptimizationAgent": "blending_agent",
    "BlendingRollingOptimizationAgent": "blending_agent",
    "GASUOptimizationAgent": "gasu_agent",
    "GASURollingOptimizationAgent": "gasu_agent",
    "GTEPOptimizationAgent": "gtep_agent",
    "GridStorageOptimizationAgent": "grid_storage_agent",
    "RTNOptimizationAgent": "rtn_agent",
    "STNOptimizationAgent": "stn_agent",
    "SupplyChainOptimizationAgent": "supply_chain_agent",
    "UnitCommitmentOptimizationAgent": "unit_commitment_agent",
}


def __getattr__(name: str):
    module_name = _FAMILY_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(_import_module(f".{module_name}", __name__), name)
    globals()[name] = value
    return value


__all__ = [
    "ActionExtractor",
    "OptimizationAgent",
    "OptimizationAgentBase",
    "OptimizationResult",
    "SolveCallback",
    *_FAMILY_MODULES,
]
