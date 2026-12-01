"""Supply-chain-specific reproducible random policy."""

from ..environment_base import _SupplyChainFamily
from .base import EnvironmentRandomAgent


class SupplyChainRandomAgent(_SupplyChainFamily, EnvironmentRandomAgent):
    """Random action policy validated against the supply-chain action contract."""

    policy_family = "random"


__all__ = ["SupplyChainRandomAgent"]
