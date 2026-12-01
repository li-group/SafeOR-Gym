"""Common xxs-to-xxl scaling contract used by every environment family."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union


@dataclass(frozen=True)
class DifficultySpec:
    name: str
    episode_horizon: int
    exact_lookahead: int
    uncertain_lookahead: int
    profile_scale: float

    @property
    def forecast_horizon(self) -> int:
        return self.exact_lookahead + self.uncertain_lookahead


DIFFICULTIES: Dict[str, DifficultySpec] = {
    "xxs": DifficultySpec("xxs", 3, 3, 0, 0.25),
    "xs": DifficultySpec("xs", 3, 1, 0, 0.50),
    "s": DifficultySpec("s", 5, 1, 1, 0.75),
    "m": DifficultySpec("m", 12, 1, 3, 1.00),
    "l": DifficultySpec("l", 24, 1, 5, 1.25),
    "xl": DifficultySpec("xl", 48, 1, 11, 1.50),
    "xxl": DifficultySpec("xxl", 168, 1, 23, 2.00),
}


def get_difficulty(name: str) -> DifficultySpec:
    try:
        return DIFFICULTIES[name.lower()]
    except KeyError as error:
        raise ValueError(
            f"unknown difficulty {name!r}; choose one of {tuple(DIFFICULTIES)}"
        ) from error


class BaseConfigGenerator(ABC):
    """Common interface for environment-specific benchmark generators.

    Instances retain the difficulty and seed defaults.  Each generation
    method can override them for one call, which keeps the adapters convenient
    both as configured objects and as stateless call-throughs to the existing
    generator functions.
    """

    def __init__(
        self,
        difficulty: Union[str, DifficultySpec] = "m",
        seed: Optional[int] = 0,
    ) -> None:
        self.difficulty = (
            difficulty if isinstance(difficulty, DifficultySpec) else get_difficulty(difficulty)
        )
        self.seed = seed

    def _resolve_generation(
        self,
        difficulty: Optional[Union[str, DifficultySpec]],
        seed: Optional[int],
    ) -> Tuple[DifficultySpec, Optional[int]]:
        resolved_difficulty = self.difficulty if difficulty is None else difficulty
        spec = (
            resolved_difficulty
            if isinstance(resolved_difficulty, DifficultySpec)
            else get_difficulty(resolved_difficulty)
        )
        return spec, self.seed if seed is None else seed

    @abstractmethod
    def generate_config(
        self,
        difficulty: Optional[Union[str, DifficultySpec]] = None,
        *,
        seed: Optional[int] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Generate one environment configuration."""

    @abstractmethod
    def generate_external_time_series(
        self,
        difficulty: Optional[Union[str, DifficultySpec]] = None,
        *,
        seed: Optional[int] = None,
        **kwargs: Any,
    ) -> Any:
        """Generate this environment's seeded external time-series data."""

    @abstractmethod
    def generate_initial_point(
        self,
        difficulty: Optional[Union[str, DifficultySpec]] = None,
        *,
        seed: Optional[int] = None,
        **kwargs: Any,
    ) -> Any:
        """Generate a seeded initial state or point for this environment."""


__all__ = [
    "BaseConfigGenerator",
    "DIFFICULTIES",
    "DifficultySpec",
    "get_difficulty",
]
