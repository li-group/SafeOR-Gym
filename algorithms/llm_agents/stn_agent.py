"""STN-specific language-model action adapter."""

from ..environment_base import EnvironmentLLMAgent, _STNFamily


class STNLLMAgent(_STNFamily, EnvironmentLLMAgent):
    """STN LLM adapter requiring a caller-supplied backend."""

    policy_family = "llm"


__all__ = ["STNLLMAgent"]
