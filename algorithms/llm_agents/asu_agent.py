"""ASU-specific language-model action adapter."""

from ..environment_base import EnvironmentLLMAgent, _ASUFamily


class ASULLMAgent(_ASUFamily, EnvironmentLLMAgent):
    """ASU LLM adapter requiring a caller-supplied backend."""

    policy_family = "llm"


__all__ = ["ASULLMAgent"]
