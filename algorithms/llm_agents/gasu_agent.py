"""GASU-specific language-model action adapter."""

from ..environment_base import EnvironmentLLMAgent, _GASUFamily


class GASULLMAgent(_GASUFamily, EnvironmentLLMAgent):
    """GASU LLM adapter requiring a caller-supplied backend."""

    policy_family = "llm"


__all__ = ["GASULLMAgent"]
