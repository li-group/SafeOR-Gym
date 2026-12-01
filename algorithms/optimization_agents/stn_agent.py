"""STN optimization adapter requiring a caller-supplied solve callback."""

from ..environment_base import EnvironmentOptimizationAgent, _STNFamily


class STNOptimizationAgent(_STNFamily, EnvironmentOptimizationAgent):
    """STN optimization adapter requiring a caller-supplied solver bridge."""

    policy_family = "optimization"


__all__ = ["STNOptimizationAgent"]
