"""Blending-specific reproducible random policy."""

from ..environment_base import _BlendingFamily
from .base import EnvironmentRandomAgent


class BlendingRandomAgent(_BlendingFamily, EnvironmentRandomAgent):
    """Random action policy validated against the blending action contract."""

    policy_family = "random"


__all__ = ["BlendingRandomAgent"]
