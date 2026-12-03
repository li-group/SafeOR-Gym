"""Shared utilities for full-trajectory process oracles."""

from __future__ import annotations

from typing import Any

import numpy as np
import pyomo.environ as pyo


def global_solver(solver: Any, *, nonconvex: bool = False) -> Any:
    """Build a Gurobi solver configured to close its global optimality gap."""

    if not isinstance(solver, str):
        return solver
    opt = pyo.SolverFactory(solver)
    if opt is None:
        return opt
    if solver.lower().startswith("gurobi"):
        opt.options["MIPGap"] = 0.0
        opt.options["MIPGapAbs"] = 0.0
        if nonconvex:
            opt.options["NonConvex"] = 2
    return opt


def finite_array(values: Any, name: str, *, ndim: int | None = None) -> np.ndarray:
    """Convert exogenous data to finite float64 values with a useful error."""

    array = np.asarray(values, dtype=np.float64)
    if (ndim is not None and array.ndim != ndim) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite {ndim or 'numeric'}-dimensional array.")
    return array


def time_major_vector(values: Any, name: str) -> np.ndarray:
    """Read one time-major signal, allowing a singleton feature axis only."""

    array = finite_array(values, name)
    if array.ndim == 1:
        return array
    if array.ndim == 2 and array.shape[1] == 1:
        return array[:, 0]
    raise ValueError(
        f"{name} must be a time-major vector (T,) or singleton-column array (T, 1)."
    )


def scalar(mapping: Any, key: Any, default: float = 0.0) -> float:
    """Read an optional numerical mapping entry as a Python float."""

    return float(mapping.get(key, default))


def exogenous_series(env: Any, *names: str) -> dict[str, np.ndarray]:
    """Copy named episode truth arrays when the environment exposes them."""

    source = next(
        (
            getattr(env, name)
            for name in (
                "_episode_exogenous",
                "exogenous_data",
                "_exogenous_data",
                "episode_exogenous_data",
            )
            if getattr(env, name, None) is not None
        ),
        None,
    )
    if source is None or not callable(getattr(source, "oracle_snapshot", None)):
        return {}
    snapshot = source.oracle_snapshot()
    return {
        name: np.array(snapshot[name], copy=True)
        for name in names
        if name in snapshot
    }


def has_episode_exogenous(env: Any) -> bool:
    """Whether the environment has a private, episode-fixed truth holder."""

    return any(
        getattr(env, name, None) is not None
        for name in (
            "_episode_exogenous",
            "exogenous_data",
            "_exogenous_data",
            "episode_exogenous_data",
        )
    )


__all__ = [
    "exogenous_series",
    "finite_array",
    "global_solver",
    "has_episode_exogenous",
    "scalar",
    "time_major_vector",
]
