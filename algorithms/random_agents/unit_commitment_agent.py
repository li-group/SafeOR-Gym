"""Unit-commitment-specific reproducible random policy."""

from ..environment_base import _UnitCommitmentFamily
from .base import EnvironmentRandomAgent


class UnitCommitmentRandomAgent(_UnitCommitmentFamily, EnvironmentRandomAgent):
    """Random action policy validated against the unit-commitment action contract."""

    policy_family = "random"


__all__ = ["UnitCommitmentRandomAgent"]
