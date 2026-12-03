"""Unit-commitment-specific language-model action adapter."""

from ..environment_base import EnvironmentLLMAgent, _UnitCommitmentFamily


class UnitCommitmentLLMAgent(_UnitCommitmentFamily, EnvironmentLLMAgent):
    """Unit-commitment LLM adapter requiring a caller-supplied backend."""

    policy_family = "llm"


__all__ = ["UnitCommitmentLLMAgent"]
