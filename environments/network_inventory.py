"""Shared inventory-boundary and terminal-disposal helpers for native networks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from environments.penalties import NETWORK_INVENTORY_ATOL, validate_penalty_threshold


def parse_product_disposal_costs(
    products: Mapping[str, Mapping[str, Any]],
) -> dict[str, float]:
    """Return a validated disposal rate for every product, defaulting to zero."""

    disposal_costs: dict[str, float] = {}
    for product, product_config in products.items():
        raw_cost = product_config.get("disposal_cost", 0.0)
        try:
            disposal_costs[product] = validate_penalty_threshold(raw_cost)
        except ValueError as exc:
            raise ValueError(
                f"products.{product}.disposal_cost must be a finite, nonnegative number"
            ) from exc
    return disposal_costs


def snap_network_inventory_roundoff(
    inventory: np.ndarray,
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    reactant_indices: Sequence[int],
) -> np.ndarray:
    """Snap tiny out-of-bound nonreactant residues, preserving all other stock."""

    nonreactant = np.ones(inventory.shape, dtype=bool)
    if len(reactant_indices) > 0:
        nonreactant[np.asarray(reactant_indices, dtype=np.intp)] = False

    below = nonreactant & (inventory < lower_bounds)
    snap_below = below & ((lower_bounds - inventory) <= NETWORK_INVENTORY_ATOL)
    above = nonreactant & (inventory > upper_bounds)
    snap_above = above & ((inventory - upper_bounds) <= NETWORK_INVENTORY_ATOL)
    inventory[snap_below] = lower_bounds[snap_below]
    inventory[snap_above] = upper_bounds[snap_above]
    return inventory


def terminal_product_disposal_cost(
    inventory: np.ndarray,
    resources: Sequence[str],
    product_disposal_costs: Mapping[str, float],
    delayed_production_queue: Mapping[int, Sequence[tuple[str, float]]],
    horizon: int,
) -> float:
    """Price on-hand finished goods and finished goods still due after horizon."""

    resource_indices = {resource: index for index, resource in enumerate(resources)}
    total_cost = 0.0
    for product, unit_cost in product_disposal_costs.items():
        if unit_cost <= 0.0:
            continue
        quantity = max(float(inventory[resource_indices[product]]), 0.0)
        for delivery_time, deliveries in delayed_production_queue.items():
            if delivery_time <= horizon:
                continue
            quantity += sum(
                max(float(amount), 0.0)
                for resource, amount in deliveries
                if resource == product
            )
        total_cost += unit_cost * quantity
    return total_cost


__all__ = [
    "parse_product_disposal_costs",
    "snap_network_inventory_roundoff",
    "terminal_product_disposal_cost",
]
