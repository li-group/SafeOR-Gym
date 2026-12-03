"""STN-specific adapter for an externally trained RL policy."""

from ..environment_base import EnvironmentRLAgent, _STNFamily


class STNRLAgent(_STNFamily, EnvironmentRLAgent):
    """STN RL inference adapter requiring a supplied trained policy."""

    policy_family = "rl"


__all__ = ["STNRLAgent"]
