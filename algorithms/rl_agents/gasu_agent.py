"""GASU-specific adapter for an externally trained RL policy."""

from ..environment_base import EnvironmentRLAgent, _GASUFamily


class GASURLAgent(_GASUFamily, EnvironmentRLAgent):
    """GASU RL inference adapter requiring a supplied trained policy."""

    policy_family = "rl"


__all__ = ["GASURLAgent"]
