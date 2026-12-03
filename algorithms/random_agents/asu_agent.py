"""ASU-specific reproducible random policy."""

from ..environment_base import _ASUFamily
from .base import EnvironmentRandomAgent


class ASURandomAgent(_ASUFamily, EnvironmentRandomAgent):
    """Random action policy validated against the ASU action contract."""

    policy_family = "random"


__all__ = ["ASURandomAgent"]
