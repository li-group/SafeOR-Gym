"""Live-state MILP oracle for the Resource Task Network environment."""

from .base import MILPCapabilities
from .network_common import ResourceNetworkMILPAgent


class RTNMILPAgent(ResourceNetworkMILPAgent):
    """Optimize RTN task batches using actual remaining demand and prices."""

    family = "rtn"
    capabilities = MILPCapabilities(
        family="rtn",
        supported=True,
        problem_class="MILP",
        uses_actual_future_timeseries=True,
        upper_bound_certified=False,
        reason=(
            "Uses live inventory and pending deliveries with copied actual demand and "
            "utility prices. Positive minimum batches remain mandatory whenever the "
            "native action encoding cannot represent idle; no unrestricted-return bound is claimed."
        ),
    )


__all__ = ["RTNMILPAgent"]
