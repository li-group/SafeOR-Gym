"""Episode-fixed exogenous data and isolated, named random streams."""

from __future__ import annotations

from hashlib import blake2b
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np


def episode_rng(seed: int | None, channel: str) -> np.random.Generator:
    """Return a local generator for one named stream within an episode.

    A channel's stream is stable for a given seed and independent of draws from
    every other channel. Use names such as ``"truth:demand"`` and
    ``"forecast:demand"`` so changing forecast sampling cannot alter realized
    episode data.
    """

    if not isinstance(channel, str) or not channel.strip():
        raise ValueError("channel must be a non-empty string")
    digest = blake2b(channel.encode("utf-8"), digest_size=16).digest()
    spawn_key = tuple(
        int.from_bytes(digest[offset : offset + 4], "little")
        for offset in range(0, len(digest), 4)
    )
    sequence = np.random.SeedSequence(
        None if seed is None else int(seed), spawn_key=spawn_key
    )
    return np.random.default_rng(sequence)


class EpisodeExogenousData:
    """Immutable named time series realized once for a single episode.

    ``series`` maps names to arrays whose first axis is time. Every series is
    copied on construction and must have the same positive time length. Values
    returned by :meth:`at` are read-only views. Simulator-internal ``series``
    and the explicitly privileged :meth:`oracle_snapshot` expose full truth;
    neither belongs in a policy-facing observation or evaluation interface.
    Read-only storage is not an access-control sandbox.
    """

    def __init__(
        self,
        series: Mapping[str, Any],
        *,
        seed: int | None = None,
    ) -> None:
        if not isinstance(series, Mapping) or not series:
            raise ValueError("series must be a non-empty mapping")

        stored: dict[str, np.ndarray] = {}
        horizon: int | None = None
        for name, values in series.items():
            if not isinstance(name, str) or not name:
                raise ValueError("series names must be non-empty strings")
            array = np.asarray(values)
            if array.ndim == 0:
                raise ValueError(f"series {name!r} must have a time axis")
            if array.dtype.hasobject:
                raise TypeError(f"series {name!r} must use a non-object dtype")
            if horizon is None:
                horizon = int(array.shape[0])
                if horizon < 1:
                    raise ValueError("series must contain at least one time step")
            elif array.shape[0] != horizon:
                raise ValueError("all series must have the same time length")

            copied = np.array(array, copy=True, order="C")
            # A bytes-backed array cannot have write access re-enabled by a
            # caller, unlike an owning array with only write=False set.
            immutable = np.frombuffer(copied.tobytes(), dtype=copied.dtype).reshape(
                copied.shape
            )
            stored[name] = immutable

        self._series = MappingProxyType(stored)
        self._horizon = int(horizon)
        self._seed = None if seed is None else int(seed)

    @property
    def horizon(self) -> int:
        """Number of time steps in this episode."""

        return self._horizon

    @property
    def names(self) -> tuple[str, ...]:
        """Names of the immutable stored series."""

        return tuple(self._series)

    @property
    def series(self) -> Mapping[str, np.ndarray]:
        """Read-only mapping of read-only full episode arrays."""

        return self._series

    def at(self, t: int) -> dict[str, Any]:
        """Return named values at zero-based time ``t``."""

        index = int(t)
        if index < 0 or index >= self._horizon:
            raise IndexError(f"time index {index} outside [0, {self._horizon})")
        return {name: values[index] for name, values in self._series.items()}

    def oracle_snapshot(self) -> dict[str, np.ndarray]:
        """ORACLE ONLY: return independent, writable copies of all truth arrays."""

        return {name: values.copy() for name, values in self._series.items()}

    def rng(self, channel: str) -> np.random.Generator:
        """Return this episode's local generator for a named random stream."""

        return episode_rng(self._seed, channel)


__all__ = ["EpisodeExogenousData", "episode_rng"]
