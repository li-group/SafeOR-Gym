"""Supply-chain optimization adapter requiring a caller-supplied solver."""

from ..environment_base import EnvironmentOptimizationAgent, _SupplyChainFamily


class SupplyChainOptimizationAgent(_SupplyChainFamily, EnvironmentOptimizationAgent):
    """Supply-chain optimization adapter requiring a solver callback."""

    policy_family = "optimization"


__all__ = ["SupplyChainOptimizationAgent"]
