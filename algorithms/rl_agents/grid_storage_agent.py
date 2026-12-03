"""Grid-storage-specific adapter for an externally trained RL policy."""

from ..environment_base import EnvironmentRLAgent, _GridStorageFamily


class GridStorageRLAgent(_GridStorageFamily, EnvironmentRLAgent):
    """Grid-storage RL inference adapter requiring a supplied trained policy."""

    policy_family = "rl"


__all__ = ["GridStorageRLAgent"]
