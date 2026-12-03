"""Environment-specific adapters for binding existing policies."""

from __future__ import annotations

from typing import Any

from .environment_base import (
    EnvironmentAgentAdapter,
    _ASUFamily,
    _BlendingFamily,
    _GASUFamily,
    _GTEPFamily,
    _GridStorageFamily,
    _RTNFamily,
    _STNFamily,
    _SupplyChainFamily,
    _UnitCommitmentFamily,
)


class ASUAgentAdapter(_ASUFamily, EnvironmentAgentAdapter):
    """Composable ASU adapter for an existing policy."""

    adapter_kind = "bound_policy"


class GASUAgentAdapter(_GASUFamily, EnvironmentAgentAdapter):
    """Composable GASU adapter for an existing policy."""

    adapter_kind = "bound_policy"


class BlendingAgentAdapter(_BlendingFamily, EnvironmentAgentAdapter):
    """Composable blending adapter for an existing policy."""

    adapter_kind = "bound_policy"


class GTEPAgentAdapter(_GTEPFamily, EnvironmentAgentAdapter):
    """Composable GTEP adapter for an existing policy."""

    adapter_kind = "bound_policy"


class GridStorageAgentAdapter(_GridStorageFamily, EnvironmentAgentAdapter):
    """Composable grid-storage adapter for an existing policy."""

    adapter_kind = "bound_policy"


class UnitCommitmentAgentAdapter(_UnitCommitmentFamily, EnvironmentAgentAdapter):
    """Composable unit-commitment adapter for an existing policy."""

    adapter_kind = "bound_policy"


class RTNAgentAdapter(_RTNFamily, EnvironmentAgentAdapter):
    """Composable RTN adapter for an existing policy."""

    adapter_kind = "bound_policy"


class STNAgentAdapter(_STNFamily, EnvironmentAgentAdapter):
    """Composable STN adapter for an existing policy."""

    adapter_kind = "bound_policy"


class SupplyChainAgentAdapter(_SupplyChainFamily, EnvironmentAgentAdapter):
    """Composable supply-chain adapter for an existing policy."""

    adapter_kind = "bound_policy"


def adapt_asu_agent(env: Any, agent: Any) -> ASUAgentAdapter:
    return ASUAgentAdapter(env, agent)


def adapt_gasu_agent(env: Any, agent: Any) -> GASUAgentAdapter:
    return GASUAgentAdapter(env, agent)


def adapt_blending_agent(env: Any, agent: Any) -> BlendingAgentAdapter:
    return BlendingAgentAdapter(env, agent)


def adapt_gtep_agent(env: Any, agent: Any) -> GTEPAgentAdapter:
    return GTEPAgentAdapter(env, agent)


def adapt_grid_storage_agent(env: Any, agent: Any) -> GridStorageAgentAdapter:
    return GridStorageAgentAdapter(env, agent)


def adapt_unit_commitment_agent(env: Any, agent: Any) -> UnitCommitmentAgentAdapter:
    return UnitCommitmentAgentAdapter(env, agent)


def adapt_rtn_agent(env: Any, agent: Any) -> RTNAgentAdapter:
    return RTNAgentAdapter(env, agent)


def adapt_stn_agent(env: Any, agent: Any) -> STNAgentAdapter:
    return STNAgentAdapter(env, agent)


def adapt_supply_chain_agent(env: Any, agent: Any) -> SupplyChainAgentAdapter:
    return SupplyChainAgentAdapter(env, agent)


__all__ = [
    "ASUAgentAdapter",
    "BlendingAgentAdapter",
    "GASUAgentAdapter",
    "GTEPAgentAdapter",
    "GridStorageAgentAdapter",
    "RTNAgentAdapter",
    "STNAgentAdapter",
    "SupplyChainAgentAdapter",
    "UnitCommitmentAgentAdapter",
    "adapt_asu_agent",
    "adapt_blending_agent",
    "adapt_gasu_agent",
    "adapt_gtep_agent",
    "adapt_grid_storage_agent",
    "adapt_rtn_agent",
    "adapt_stn_agent",
    "adapt_supply_chain_agent",
    "adapt_unit_commitment_agent",
]
