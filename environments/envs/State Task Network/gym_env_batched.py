"""Native-equivalent pure-Torch batched STN environment."""

from environments.batched_network_common import ProcessNetworkBatchedEnv


class BatchedEnv(ProcessNetworkBatchedEnv):
    family = "stn"
