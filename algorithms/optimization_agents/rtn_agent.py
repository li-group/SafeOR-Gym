"""RTN optimization adapter requiring a caller-supplied solve callback."""

from ..environment_base import EnvironmentOptimizationAgent, _RTNFamily


class RTNOptimizationAgent(_RTNFamily, EnvironmentOptimizationAgent):
    """RTN optimization adapter requiring a caller-supplied solver bridge."""

    policy_family = "optimization"


__all__ = ["RTNOptimizationAgent"]
