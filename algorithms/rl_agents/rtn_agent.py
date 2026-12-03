"""RTN-specific adapter for an externally trained RL policy."""

from ..environment_base import EnvironmentRLAgent, _RTNFamily


class RTNRLAgent(_RTNFamily, EnvironmentRLAgent):
    """RTN RL inference adapter requiring a supplied trained policy."""

    policy_family = "rl"


__all__ = ["RTNRLAgent"]
