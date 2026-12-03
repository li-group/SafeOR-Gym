"""Supply-chain-specific adapter for an externally trained RL policy."""

from ..environment_base import EnvironmentRLAgent, _SupplyChainFamily


class SupplyChainRLAgent(_SupplyChainFamily, EnvironmentRLAgent):
    """Supply-chain RL inference adapter requiring a supplied trained policy."""

    policy_family = "rl"


__all__ = ["SupplyChainRLAgent"]
