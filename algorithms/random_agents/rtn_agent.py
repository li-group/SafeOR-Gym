"""RTN-specific reproducible random policy."""

from ..environment_base import _RTNFamily
from .base import EnvironmentRandomAgent


class RTNRandomAgent(_RTNFamily, EnvironmentRandomAgent):
    """Random action policy validated against the RTN action contract."""

    policy_family = "random"


__all__ = ["RTNRandomAgent"]
