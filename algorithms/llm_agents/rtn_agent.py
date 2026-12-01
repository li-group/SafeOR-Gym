"""RTN-specific language-model action adapter."""

from ..environment_base import EnvironmentLLMAgent, _RTNFamily


class RTNLLMAgent(_RTNFamily, EnvironmentLLMAgent):
    """RTN LLM adapter requiring a caller-supplied backend."""

    policy_family = "llm"


__all__ = ["RTNLLMAgent"]
