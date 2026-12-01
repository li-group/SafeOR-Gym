"""Provider-neutral language-model policies."""

from importlib import import_module as _import_module

from .base import LLMAgent, LLMAgentBase, LLMBackend, PromptBuilder

_FAMILY_MODULES = {
    "ASULLMAgent": "asu_agent",
    "BlendingLLMAgent": "blending_agent",
    "GASULLMAgent": "gasu_agent",
    "GTEPLLMAgent": "gtep_agent",
    "GridStorageLLMAgent": "grid_storage_agent",
    "RTNLLMAgent": "rtn_agent",
    "STNLLMAgent": "stn_agent",
    "SupplyChainLLMAgent": "supply_chain_agent",
    "UnitCommitmentLLMAgent": "unit_commitment_agent",
}

_PHYSICAL_UNIT_EXPORTS = {
    "ActionCoordinate",
    "PHYSICAL_UNIT_LLM_FAMILIES",
    "PhysicalUnitLLMPolicyAdapter",
    "action_spec_from_environment",
    "build_physical_unit_policy_prompt",
    "diagnose_rtn_action_feasibility",
    "physical_action_to_native_action",
}


def __getattr__(name: str):
    if name in _PHYSICAL_UNIT_EXPORTS:
        value = getattr(_import_module(".physical_unit", __name__), name)
        globals()[name] = value
        return value
    module_name = _FAMILY_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(_import_module(f".{module_name}", __name__), name)
    globals()[name] = value
    return value


__all__ = [
    "LLMAgent",
    "LLMAgentBase",
    "LLMBackend",
    "PromptBuilder",
    *_FAMILY_MODULES,
    *_PHYSICAL_UNIT_EXPORTS,
]
