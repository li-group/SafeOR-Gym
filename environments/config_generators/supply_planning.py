"""Harder medium supply-chain cases for lead-time planning experiments."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

import numpy as np


_CASE_PEAKS = {
    "staged_peaks": (4, 8),
    "late_shift": (6, 10),
}
_DEMAND_PER_PEAK = 10.0


def make_supply_planning_config(base: Mapping[str, Any], case: str) -> dict[str, Any]:
    """Copy a generated supply config into a low-stock intermittent-demand case.

    Demand profiles use zero-demand periods between two ten-unit events. The
    exact profile is visible through the generated deterministic forecast, so
    orders must be released early enough to cover the network's positive lead
    times. The input generated config is left untouched.
    """

    try:
        peak_periods = _CASE_PEAKS[case]
    except (KeyError, TypeError) as error:
        raise ValueError(
            f"unknown supply planning case {case!r}; choose from {tuple(_CASE_PEAKS)}"
        ) from error

    config = deepcopy(dict(base))
    try:
        env = config["env_init_cfgs"]
        horizon = int(env["T"])
        initial_inventory = env["initial_inv"]
        capacities = env["inv_capacity"]
        demand_parameters = env["demand_parameters"]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("base config is not a generated supply-chain config") from error

    if horizon <= max(peak_periods):
        raise ValueError("supply planning case requires a horizon covering both demand peaks")
    if not isinstance(initial_inventory, Mapping) or not isinstance(capacities, Mapping):
        raise ValueError("supply-chain inventory and capacity fields must be mappings")
    demand_seed = demand_parameters.get("seed")
    if demand_seed is None:
        demand_seed = config.get("seed", 0)
    generator = np.random.default_rng(demand_seed)

    market_count = int(env["num_markets"])
    retailer_stop = market_count + int(env["num_retailers"])
    distributor_stop = retailer_stop + int(env["num_distributors"])
    producer_stop = distributor_stop + int(env["num_producers"])
    for configured_node in tuple(initial_inventory):
        node = int(configured_node)
        if not market_count <= node < producer_stop:
            continue
        if node < retailer_stop:
            stock_fraction = 0.01
        elif node < distributor_stop:
            stock_fraction = 0.006
        else:
            stock_fraction = 0.005
        capacity = float(capacities.get(configured_node, capacities.get(node, 0.0)))
        utilization = float(initial_inventory[configured_node]) / capacity if capacity > 0 else 0.0
        seed_variation = 0.9 + 0.2 * float(np.clip(utilization, 0, 1))
        initial_inventory[configured_node] = min(
            2.0, stock_fraction * capacity * seed_variation
        )

    profile = [0.0] * horizon
    for period in peak_periods:
        profile[period] = _DEMAND_PER_PEAK * float(generator.uniform(0.95, 1.05))
    demand_parameters["profile"] = profile
    demand_parameters["mean"] = sum(profile) / horizon
    demand_parameters["std"] = 0.0

    return config


__all__ = ["make_supply_planning_config"]
