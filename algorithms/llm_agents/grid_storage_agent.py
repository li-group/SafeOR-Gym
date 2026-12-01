"""Grid-storage-specific language-model action adapter."""

from ..environment_base import EnvironmentLLMAgent, _GridStorageFamily


class GridStorageLLMAgent(_GridStorageFamily, EnvironmentLLMAgent):
    """Grid-storage LLM adapter requiring a caller-supplied backend."""

    policy_family = "llm"


__all__ = ["GridStorageLLMAgent"]
