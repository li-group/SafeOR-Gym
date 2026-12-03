"""ASU-specific adapter for an externally trained RL policy."""

from ..environment_base import EnvironmentRLAgent, _ASUFamily


class ASURLAgent(_ASUFamily, EnvironmentRLAgent):
    """ASU RL inference adapter requiring a supplied trained policy."""

    policy_family = "rl"


__all__ = ["ASURLAgent"]
