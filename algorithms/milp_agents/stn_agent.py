"""Live-state MILP oracle for the State Task Network environment."""

from .base import MILPCapabilities
from .network_common import ResourceNetworkMILPAgent


class STNMILPAgent(ResourceNetworkMILPAgent):
    """Optimize equipment-indexed STN batches and resource-specific delays."""

    family = "stn"
    capabilities = MILPCapabilities(
        family="stn",
        supported=True,
        problem_class="MILP",
        uses_actual_future_timeseries=True,
        upper_bound_certified=False,
        reason=(
            "Uses live inventory and pending deliveries with copied actual demand and "
            "utility prices, equipment-indexed actions, and output-specific processing "
            "times. The native sanitized reward-cost metric is reported explicitly."
        ),
    )


__all__ = ["STNMILPAgent"]
