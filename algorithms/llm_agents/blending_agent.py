"""Blending-specific language-model action adapter."""

from ..environment_base import EnvironmentLLMAgent, _BlendingFamily


class BlendingLLMAgent(_BlendingFamily, EnvironmentLLMAgent):
    """Blending LLM adapter requiring a caller-supplied backend."""

    policy_family = "llm"


__all__ = ["BlendingLLMAgent"]
