"""Grid-storage-specific reproducible random policy."""

from ..environment_base import _GridStorageFamily
from .base import EnvironmentRandomAgent


class GridStorageRandomAgent(_GridStorageFamily, EnvironmentRandomAgent):
    """Random action policy validated against the grid-storage action contract."""

    policy_family = "random"


__all__ = ["GridStorageRandomAgent"]
