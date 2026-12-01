"""Provider-neutral access to registered forecast models for LLM agents.

Forecast requests come only from a trusted context provider. LLM responses may
select registered model names, but cannot provide or replace forecast history.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable, Mapping, Optional

from environments.forecast_tools import ForecastRequest, ForecastResult, ForecastService


ForecastContextProvider = Callable[[], ForecastRequest]


@dataclass(frozen=True)
class ForecastToolSession:
    """A bounded agent-facing view of a forecast service.

    ``context_provider`` must return the core immutable ``ForecastRequest``.
    LLM responses may select model names, but cannot provide or replace request
    data.
    """

    service: ForecastService
    context_provider: ForecastContextProvider
    allowed_models: Optional[tuple[str, ...]] = None

    def __post_init__(self) -> None:
        if not isinstance(self.service, ForecastService):
            raise TypeError("service must be a ForecastService")
        if not callable(self.context_provider):
            raise TypeError("context_provider must be callable")
        if self.allowed_models is not None:
            names = tuple(self.allowed_models)
            if not names or any(not isinstance(name, str) or not name for name in names):
                raise ValueError("allowed_models must contain non-empty model names")
            if len(set(names)) != len(names):
                raise ValueError("allowed_models must not contain duplicates")
            object.__setattr__(self, "allowed_models", names)

    def with_context_provider(
        self, context_provider: ForecastContextProvider
    ) -> "ForecastToolSession":
        """Return a session using a caller-selected trusted request source."""

        return replace(self, context_provider=context_provider)

    def with_fixed_model(self, model: str) -> "ForecastToolSession":
        """Restrict this session to one model chosen by the user or factory."""

        if not isinstance(model, str) or not model:
            raise ValueError("forecast_tool must be a non-empty registered model name")
        available = self.available_models()
        if model not in available:
            raise ValueError(
                f"unknown forecast model {model!r}; available models: "
                f"{', '.join(available) or '(none)'}"
            )
        return replace(self, allowed_models=(model,))

    def available_models(self) -> list[str]:
        """Return registered names in service order, filtered by policy."""

        names = self.service.available_models()
        if isinstance(names, Mapping):
            names = names.keys()
        if isinstance(names, (str, bytes)):
            raise TypeError("available_models() must return a sequence of names")
        try:
            normalized = list(names)
        except TypeError as error:
            raise TypeError("available_models() must return an iterable of names") from error
        if any(not isinstance(name, str) or not name for name in normalized):
            raise TypeError("available_models() returned an invalid model name")
        if len(set(normalized)) != len(normalized):
            raise ValueError("available_models() returned duplicate model names")
        if self.allowed_models is not None:
            unknown = [name for name in self.allowed_models if name not in normalized]
            if unknown:
                raise ValueError(
                    "configured forecast model is not registered: "
                    + ", ".join(unknown)
                )
            normalized = [name for name in normalized if name in self.allowed_models]
        return normalized

    @staticmethod
    def validate_calls(calls: Any) -> int:
        """Validate the constrained model-selection payload and return its size."""

        if not isinstance(calls, list) or not calls:
            raise ValueError("forecast_calls must be a non-empty list")
        for index, call in enumerate(calls):
            if not isinstance(call, Mapping) or set(call) != {"model"}:
                raise ValueError(
                    f"forecast_calls[{index}] must contain only a 'model' name"
                )
            if not isinstance(call["model"], str) or not call["model"]:
                raise ValueError(
                    f"forecast_calls[{index}].model must be a non-empty string"
                )
        return len(calls)

    def run_calls(self, calls: Any) -> list[dict[str, Any]]:
        """Run a batch of validated model calls against one trusted request."""

        self.validate_calls(calls)
        available = self.available_models()
        requested = [call["model"] for call in calls]
        unknown = [model for model in requested if model not in available]
        if unknown:
            raise ValueError(
                f"unknown forecast model {unknown[0]!r}; available models: "
                f"{', '.join(available) or '(none)'}"
            )

        try:
            request = self.context_provider()
        except Exception as error:
            raise RuntimeError(f"forecast context provider failed: {error}") from error
        if not isinstance(request, ForecastRequest):
            raise TypeError(
                "forecast context provider must return a ForecastRequest"
            )
        results = []
        for model in requested:
            result = self.service.forecast(model, request)
            if not isinstance(result, ForecastResult):
                raise TypeError("forecast service must return a ForecastResult")
            results.append({"model": model, "result": result.to_dict()})
        return results


__all__ = ["ForecastContextProvider", "ForecastToolSession"]
