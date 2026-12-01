"""Shared base classes for caller-supplied language-model policies."""

from __future__ import annotations

import json
from abc import abstractmethod
from numbers import Integral
from typing import Any, Callable, Mapping, Optional

import numpy as np

from ..base import AgentBase
from ..forecast_tools import ForecastToolSession


LLMBackend = Callable[[str], Any]
PromptBuilder = Callable[[Any], str]


class LLMAgentBase(AgentBase):
    """Provider-neutral language-model policy contract."""

    @abstractmethod
    def build_policy_prompt(self, observation: Any) -> str:
        """Encode an observation and action contract as a prompt."""

    @abstractmethod
    def query_language_model(self, prompt: str) -> Any:
        """Query a caller-supplied language-model backend."""

    @abstractmethod
    def decode_language_response(self, response: Any) -> Any:
        """Parse a backend response into a proposed action."""

    @abstractmethod
    def validate_language_action(self, action: Any) -> Any:
        """Validate and convert a parsed action to the environment format."""

    def act(self, observation: Any) -> Any:
        prompt = self.build_policy_prompt(observation)
        action = self._query_action_with_forecast_tools(prompt)
        return self.validate_language_action(action)

    def _configure_forecast_tools(
        self,
        forecast_tools: Optional[ForecastToolSession],
        *,
        max_tool_rounds: int,
        tool_budget: int,
    ) -> None:
        if forecast_tools is not None and not isinstance(
            forecast_tools, ForecastToolSession
        ):
            raise TypeError("forecast_tools must be a ForecastToolSession or None")
        if isinstance(max_tool_rounds, bool) or not isinstance(max_tool_rounds, Integral):
            raise ValueError("max_tool_rounds must be a non-negative integer")
        if max_tool_rounds < 0:
            raise ValueError("max_tool_rounds must be a non-negative integer")
        if isinstance(tool_budget, bool) or not isinstance(tool_budget, Integral):
            raise ValueError("tool_budget must be a non-negative integer")
        if tool_budget < 0:
            raise ValueError("tool_budget must be a non-negative integer")
        self.forecast_tools = forecast_tools
        self.max_tool_rounds = int(max_tool_rounds)
        self.tool_budget = int(tool_budget)

    def _query_action_with_forecast_tools(self, prompt: str) -> Any:
        """Run the common bounded tool loop used by every LLM agent family."""

        session = getattr(self, "forecast_tools", None)
        if session is None:
            # Keep the established one-call backend contract byte-for-byte in
            # the ordinary (tools disabled) path.
            return self.decode_language_response(self.query_language_model(prompt))

        models = session.available_models()
        tool_prompt = (
            prompt
            + "\nForecast tool: request forecasts with JSON "
            + '{"forecast_calls":[{"model":"<registered model>"}]}. '
            + "You may request multiple registered models in one call. The tool "
            + "uses trusted forecast history and accepts no history or other "
            + "arguments from you. After receiving results, request another "
            + "forecast or return the final JSON {\"action\":[...]}. "
            + "Registered models: "
            + json.dumps(models, separators=(",", ":"))
        )
        current_prompt = tool_prompt
        rounds = 0
        calls_used = 0
        accumulated_results = []

        while True:
            response = self.query_language_model(current_prompt)
            if isinstance(response, str):
                try:
                    response = json.loads(response)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        "LLM tool-enabled response must be a JSON object"
                    ) from error
            if not isinstance(response, Mapping):
                raise ValueError(
                    "LLM tool-enabled response must be a mapping containing "
                    "'forecast_calls' or 'action'"
                )

            if "forecast_calls" not in response:
                if "action" not in response:
                    raise ValueError(
                        "LLM response must contain 'forecast_calls' or a final 'action'"
                    )
                return self.decode_language_response(response)

            if set(response) != {"forecast_calls"}:
                raise ValueError(
                    "a forecast tool response must contain only 'forecast_calls'"
                )
            if rounds >= self.max_tool_rounds:
                raise ValueError(
                    "forecast tool round limit exceeded "
                    f"(max_tool_rounds={self.max_tool_rounds})"
                )
            forecast_calls = response["forecast_calls"]
            call_count = session.validate_calls(forecast_calls)
            if calls_used + call_count > self.tool_budget:
                raise ValueError(
                    "forecast tool budget exceeded "
                    f"(tool_budget={self.tool_budget}, calls_used={calls_used}, "
                    f"requested={call_count})"
                )

            results = session.run_calls(forecast_calls)
            rounds += 1
            calls_used += call_count
            accumulated_results.extend(results)
            current_prompt = (
                tool_prompt
                + "\nStructured forecast tool results (complete forecast windows "
                + "and metadata):\n"
                + json.dumps(
                    {"forecast_results": accumulated_results},
                    separators=(",", ":"),
                )
                + "\nReturn another forecast_calls object or the final "
                + '{"action":[...]} object.'
            )


class LLMAgent(LLMAgentBase):
    """Use a supplied text backend as a policy for a bounded action space."""

    def __init__(
        self,
        action_space: Any,
        backend: LLMBackend,
        *,
        prompt_builder: Optional[PromptBuilder] = None,
        forecast_tools: Optional[ForecastToolSession] = None,
        max_tool_rounds: int = 2,
        tool_budget: int = 4,
    ) -> None:
        self.action_space = action_space
        self.backend = backend
        self.prompt_builder = prompt_builder or self._default_prompt
        self._configure_forecast_tools(
            forecast_tools,
            max_tool_rounds=max_tool_rounds,
            tool_budget=tool_budget,
        )

    def _default_prompt(self, observation: Any) -> str:
        low = np.asarray(self.action_space.low).tolist()
        high = np.asarray(self.action_space.high).tolist()
        if hasattr(observation, "detach"):
            observation = observation.detach().cpu().numpy()
        payload = {
            "observation": np.asarray(observation).tolist(),
            "action_low": low,
            "action_high": high,
        }
        return (
            "Choose one feasible action for this constrained optimization "
            'environment. Return JSON only as {"action": [...]}.'
            "\n"
            + json.dumps(payload, separators=(",", ":"))
        )

    @staticmethod
    def _decode(response: Any) -> Any:
        if isinstance(response, str):
            response = json.loads(response)
        if isinstance(response, Mapping):
            if "action" not in response:
                raise ValueError("LLM response mapping must contain 'action'")
            response = response["action"]
        return response

    def build_policy_prompt(self, observation: Any) -> str:
        return self.prompt_builder(observation)

    def query_language_model(self, prompt: str) -> Any:
        return self.backend(prompt)

    def decode_language_response(self, response: Any) -> Any:
        return self._decode(response)

    def validate_language_action(self, action: Any) -> np.ndarray:
        action = np.asarray(action, dtype=self.action_space.dtype)
        if action.shape != self.action_space.shape:
            raise ValueError(
                f"LLM action shape {action.shape} does not match {self.action_space.shape}"
            )
        if not np.all(np.isfinite(action)):
            raise ValueError("LLM action must contain only finite values")
        return np.clip(action, self.action_space.low, self.action_space.high)


__all__ = ["LLMAgent", "LLMAgentBase", "LLMBackend", "PromptBuilder"]
