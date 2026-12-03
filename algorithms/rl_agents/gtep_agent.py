"""GTEP-specific adapter for an externally trained RL policy."""

from ..environment_base import EnvironmentRLAgent, _GTEPFamily


class GTEPRLAgent(_GTEPFamily, EnvironmentRLAgent):
    """GTEP RL inference adapter requiring a supplied trained policy."""

    policy_family = "rl"


__all__ = ["GTEPRLAgent"]
