"""GTEP-specific reproducible random policy."""

from ..environment_base import _GTEPFamily
from .base import EnvironmentRandomAgent


class GTEPRandomAgent(_GTEPFamily, EnvironmentRandomAgent):
    """Random action policy validated against the GTEP action contract."""

    policy_family = "random"


__all__ = ["GTEPRandomAgent"]
