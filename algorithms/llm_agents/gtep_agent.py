"""GTEP-specific language-model action adapter."""

from ..environment_base import EnvironmentLLMAgent, _GTEPFamily


class GTEPLLMAgent(_GTEPFamily, EnvironmentLLMAgent):
    """GTEP LLM adapter requiring a caller-supplied backend."""

    policy_family = "llm"


__all__ = ["GTEPLLMAgent"]
