"""Blending-specific adapter for an externally trained RL policy."""

from ..environment_base import EnvironmentRLAgent, _BlendingFamily


class BlendingRLAgent(_BlendingFamily, EnvironmentRLAgent):
    """Blending RL inference adapter requiring a supplied trained policy."""

    policy_family = "rl"


__all__ = ["BlendingRLAgent"]
