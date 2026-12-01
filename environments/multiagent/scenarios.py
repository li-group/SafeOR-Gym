"""Seeded demand regimes for the forecaster/controller benchmark."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


HISTORY = 56
WINDOW = 10


@dataclass(frozen=True)
class DemandScenario:
    # Only the evaluator and simulator should hold this complete trajectory.
    series: np.ndarray  # (retailer routes, HISTORY + episode horizon)
    regime: str
    seed: int


def generate_scenario(
    seed: int,
    *,
    routes: int,
    horizon: int,
    regime: str = "mixed",
) -> DemandScenario:
    """Generate separate historical and episode demand from one seeded process."""

    if routes < 1 or horizon < 1:
        raise ValueError("routes and horizon must be positive")
    if regime not in {"trend", "seasonal", "peak", "mixed"}:
        raise ValueError("unknown demand regime")
    rng = np.random.default_rng(seed)
    length = HISTORY + horizon
    time = np.arange(length, dtype=np.float64)
    series = np.empty((routes, length), dtype=np.float32)
    for route in range(routes):
        base = 4.0 + 0.4 * route + rng.uniform(-0.3, 0.3)
        slope = rng.choice([-1.0, 1.0]) * rng.uniform(0.015, 0.045)
        trend = slope * (time - HISTORY) if regime in {"trend", "mixed"} else 0.0
        phase = rng.uniform(0.0, 2.0 * np.pi)
        seasonal = 1.1 * np.sin(2.0 * np.pi * time / 7.0 + phase) if regime in {"seasonal", "mixed"} else 0.0
        peak = np.zeros(length, dtype=np.float64)
        if regime in {"peak", "mixed"}:
            center = HISTORY + min(max(4, horizon // 2), horizon - 1)
            peak += rng.uniform(3.0, 5.0) * np.exp(-0.5 * ((time - center) / 1.8) ** 2)
        series[route] = np.maximum(0.0, base + trend + seasonal + peak + rng.normal(0.0, 0.15, length))
    return DemandScenario(series=series, regime=regime, seed=int(seed))


def split_seed(split: str, index: int) -> int:
    """Nonoverlapping, stable train/validation/test seed namespaces."""

    offsets = {"train": 10_000, "validation": 1_000_000, "test": 2_000_000}
    if split not in offsets or index < 0 or index >= 100_000:
        raise ValueError("invalid split or index")
    return offsets[split] + index


__all__ = ["DemandScenario", "HISTORY", "WINDOW", "generate_scenario", "split_seed"]
