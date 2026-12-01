"""Unit-commitment-specific adapter for an externally trained RL policy."""

from ..environment_base import EnvironmentRLAgent, _UnitCommitmentFamily


class UnitCommitmentRLAgent(_UnitCommitmentFamily, EnvironmentRLAgent):
    """Unit-commitment RL inference adapter requiring a supplied trained policy."""

    policy_family = "rl"


__all__ = ["UnitCommitmentRLAgent"]
