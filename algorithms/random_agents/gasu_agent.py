"""GASU-specific reproducible random policy."""

from ..environment_base import _GASUFamily
from .base import EnvironmentRandomAgent


class GASURandomAgent(_GASUFamily, EnvironmentRandomAgent):
    """Random action policy validated against the GASU action contract."""

    policy_family = "random"


__all__ = ["GASURandomAgent"]
