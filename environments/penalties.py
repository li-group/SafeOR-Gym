"""Shared validation for configured operating charges and safety deadbands."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


# Numerical feasibility tolerance in native network inventory units.
NETWORK_INVENTORY_ATOL = 1e-5

# Float32 power and stored-energy residuals, before applying monetary or safety weights.
ENERGY_ROUNDOFF_ATOL = 1e-5


_UNSET = object()


def validate_penalty_threshold(value: Any) -> float:
    """Return a finite, nonnegative penalty threshold or raise ``ValueError``."""

    if isinstance(value, (bool, np.bool_)):
        raise ValueError("penalty_threshold must be a finite nonnegative number")
    try:
        threshold = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("penalty_threshold must be a finite nonnegative number") from exc
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("penalty_threshold must be a finite nonnegative number")
    return threshold


def surplus_charge_from_config(config: Mapping[str, Any]) -> float:
    """Return the optional per-unit operating charge from a native config."""
    try:
        return validate_penalty_threshold(config.get("surplus_charge", 0.0))
    except ValueError as exc:
        raise ValueError("surplus_charge must be a finite nonnegative number") from exc


def penalty_threshold_from_config(
    config: Mapping[str, Any] | None,
    explicit: Any = _UNSET,
) -> float:
    """Resolve a threshold using explicit > root > env_init_cfgs > benchmark precedence.

    The ``benchmark`` candidate may be at the root or under ``env_init_cfgs``.
    Missing values default to zero. Every selected value is validated.
    """

    if explicit is not _UNSET:
        return validate_penalty_threshold(explicit)
    if not isinstance(config, Mapping):
        return 0.0

    candidates: list[Mapping[str, Any]] = [config]
    env_config = config.get("env_init_cfgs")
    if isinstance(env_config, Mapping):
        candidates.append(env_config)
    for parent in (env_config, config):
        if isinstance(parent, Mapping):
            benchmark = parent.get("benchmark")
            if isinstance(benchmark, Mapping):
                candidates.append(benchmark)

    for candidate in candidates:
        if "penalty_threshold" in candidate:
            return validate_penalty_threshold(candidate["penalty_threshold"])
    return 0.0


def threshold_violation(magnitude: Any, threshold: Any) -> float | np.ndarray:
    """Keep full positive violation magnitudes strictly above the deadband.

    This gates penalty calculation only; callers must still perform the same
    physical repair, clipping, or state transition as before.
    """

    threshold_value = validate_penalty_threshold(threshold)
    values = np.asarray(magnitude, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("violation magnitude must be finite")
    gated = np.where((values > 0.0) & (values > threshold_value), values, 0.0)
    if gated.ndim == 0:
        return float(gated)
    return gated


__all__ = [
    "penalty_threshold_from_config",
    "surplus_charge_from_config",
    "threshold_violation",
    "validate_penalty_threshold",
]
