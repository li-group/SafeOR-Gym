"""Native-equivalent pure-Torch batched RTN environment."""

from environments.batched_network_common import ProcessNetworkBatchedEnv


class BatchedEnv(ProcessNetworkBatchedEnv):
    family = "rtn"
