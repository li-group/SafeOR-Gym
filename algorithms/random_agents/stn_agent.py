"""STN-specific reproducible random policy."""

from ..environment_base import _STNFamily
from .base import EnvironmentRandomAgent


class STNRandomAgent(_STNFamily, EnvironmentRandomAgent):
    """Random action policy validated against the STN action contract."""

    policy_family = "random"


__all__ = ["STNRandomAgent"]
