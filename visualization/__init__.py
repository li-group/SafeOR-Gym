"""Unified, solver-free visualizations for every SafeOR-Gym environment."""

from __future__ import annotations

from typing import Any, Callable, Dict

from .energy import plot_generation_expansion, plot_grid_storage, plot_unit_commitment
from .network import plot_rtn, plot_stn, plot_supply_chain
from .process import plot_asu, plot_blending, plot_gasu
from .rollout import record_rollout


Renderer = Callable[..., Any]

RENDERERS: Dict[str, Renderer] = {
    "asu": plot_asu,
    "gtep": plot_generation_expansion,
    "grid": plot_grid_storage,
    "gasu": plot_gasu,
    "supply_chain": plot_supply_chain,
    "blending": plot_blending,
    "rtn": plot_rtn,
    "stn": plot_stn,
    "uc": plot_unit_commitment,
}

_ALIASES = {
    "production_scheduling_in_air_separation_unit_asuenv": "asu",
    "generation_and_transmission_expansion_planning_gtepenv": "gtep",
    "grid_integrated_energy_storage_gridstorageenv": "grid",
    "integrated_scheduling_and_maintenance_schedmaintenv": "gasu",
    "multi_echelon_supply_chain_invmgmtenv": "supply_chain",
    "multiperiod_blending_problem_blendingenv": "blending",
    "resource_task_network": "rtn",
    "state_task_network": "stn",
    "unitcommitment": "uc",
    "unit_commitment": "uc",
    "capacity_expansion": "gtep",
    "asu1": "asu",
    "battery_v0": "grid",
    "gasu_v0": "gasu",
    "gasu_v1": "gasu",
    "supplychain_v0": "supply_chain",
    "blending_simple": "blending",
    "rtn_v0": "rtn",
    "stn_v0": "stn",
    "uc_v0": "uc",
    "uc_v1": "uc",
}


def _normalize_kind(kind: str) -> str:
    cleaned = "".join(
        character.lower() if character.isalnum() else " " for character in kind
    )
    normalized = "_".join(cleaned.split())
    return _ALIASES.get(normalized, normalized)


def plot_environment(kind: str, data: Any = None, **kwargs: Any) -> Any:
    """Render a state or trajectory through one entry point.

    ``kind`` accepts a short key, a full repository environment name, or a
    registered environment id. ``data`` may be a live environment, a state
    mapping, or the dictionary returned by :func:`record_rollout`.
    """

    key = _normalize_kind(kind)
    try:
        renderer = RENDERERS[key]
    except KeyError as error:
        choices = ", ".join(RENDERERS)
        raise ValueError(
            f"Unknown environment kind {kind!r}; choose one of: {choices}"
        ) from error
    return renderer(data, **kwargs)


__all__ = [
    "RENDERERS",
    "plot_environment",
    "record_rollout",
    "plot_asu",
    "plot_generation_expansion",
    "plot_grid_storage",
    "plot_gasu",
    "plot_supply_chain",
    "plot_blending",
    "plot_rtn",
    "plot_stn",
    "plot_unit_commitment",
]
