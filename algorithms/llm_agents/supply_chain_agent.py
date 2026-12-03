"""Supply-chain-specific language-model action adapter."""

from ..environment_base import EnvironmentLLMAgent, _SupplyChainFamily


class SupplyChainLLMAgent(_SupplyChainFamily, EnvironmentLLMAgent):
    """Supply-chain LLM adapter requiring a caller-supplied backend."""

    policy_family = "llm"


__all__ = ["SupplyChainLLMAgent"]
