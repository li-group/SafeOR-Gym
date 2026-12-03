"""Shared validation and policy factories for environment-bound agents."""

from __future__ import annotations

import json
from abc import abstractmethod
from typing import Any, Callable, Iterable, Optional

import gymnasium.spaces as spaces
import numpy as np

from .base import AgentBase, action_from
from .forecast_tools import ForecastToolSession
from .greedy_agents.base import GreedyAgent, GreedyAgentBase
from .llm_agents.base import LLMAgent, LLMAgentBase
from .optimization_agents.base import OptimizationAgent, OptimizationAgentBase
from .rl_agents.base import RLAgent


def _as_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


class EnvironmentAgentMixin:
    """Shared Gym-space encoding, domain validation, and prompt construction.

    Observation encoding follows the environment's declared Gymnasium space.
    Action validation checks the family-specific vector length, finite values,
    and coordinate-wise Box bounds. Coupled operational constraints remain the
    responsibility of the environment or the supplied policy/model.
    """

    family: str

    def _initialize_environment(self, env: Any) -> None:
        self.public_env = env
        self.env = getattr(env, "legacy_env", env)
        self.action_space = getattr(env, "action_space", getattr(self.env, "action_space", None))
        if not isinstance(self.action_space, spaces.Box):
            raise NotImplementedError(
                f"{self.family} adapter requires a Gymnasium Box action space"
            )
        expected = self.expected_action_shape()
        if tuple(self.action_space.shape) != expected:
            raise ValueError(
                f"{self.family} action space has shape {self.action_space.shape}; "
                f"the environment adapter expects {expected}"
            )

    @abstractmethod
    def expected_action_shape(self) -> tuple[int, ...]:
        """Return the action vector shape implied by this environment family."""

    @abstractmethod
    def action_schema(self) -> list[str]:
        """Describe coordinates in the native action-vector order."""

    def encode_observation(self, observation: Any) -> np.ndarray:
        observation_space = getattr(
            self.public_env,
            "observation_space",
            getattr(self.env, "observation_space", None),
        )
        if observation_space is None:
            raise TypeError(f"{self.family} environment has no observation_space")
        native = _as_numpy(observation)
        try:
            encoded = spaces.flatten(observation_space, native)
            expected_size = spaces.flatdim(observation_space)
        except (TypeError, ValueError, KeyError) as error:
            raise ValueError(
                f"could not encode observation using the {self.family} Gymnasium space"
            ) from error
        encoded = np.asarray(encoded, dtype=np.float32).reshape(-1)
        if encoded.shape != (expected_size,):
            raise ValueError(
                f"encoded {self.family} observation has shape {encoded.shape}; "
                f"expected ({expected_size},)"
            )
        if not np.all(np.isfinite(encoded)):
            raise ValueError(f"{self.family} observation must contain finite values")
        return encoded

    def validate_action(self, action: Any) -> Any:
        values = _as_numpy(action).astype(self.action_space.dtype, copy=False)
        expected = self.expected_action_shape()
        if values.shape != expected:
            raise ValueError(
                f"{self.family} action shape {values.shape} does not match {expected}"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{self.family} action must contain only finite values")

        low = np.asarray(self.action_space.low)
        high = np.asarray(self.action_space.high)
        tolerance = np.finfo(np.result_type(values.dtype, np.float32)).eps * 8
        if np.any(values < low - tolerance) or np.any(values > high + tolerance):
            raise ValueError(f"{self.family} action is outside the action-space bounds")
        bounded = np.clip(values, low, high).astype(self.action_space.dtype, copy=False)
        if hasattr(action, "detach"):
            import torch

            return torch.as_tensor(bounded, dtype=action.dtype, device=action.device)
        return bounded

    def _llm_prompt(self, observation: Any) -> str:
        low = np.asarray(self.action_space.low).tolist()
        high = np.asarray(self.action_space.high).tolist()
        payload = {
            "environment": self.family,
            "observation_encoding": "Gymnasium space flattening order",
            "observation": self.encode_observation(observation).tolist(),
            "action_shape": list(self.expected_action_shape()),
            "action_coordinates": self.action_schema(),
            "action_low": low,
            "action_high": high,
        }
        return (
            "Return JSON only as {\"action\": [...]} with one numeric value per "
            "action coordinate and values inside the supplied coordinate bounds. "
            "Only vector shape and coordinate bounds are checked by this adapter; "
            "coupled operational constraints may require a separate model.\n"
            + json.dumps(payload, separators=(",", ":"))
        )

class EnvironmentAgentAdapter(EnvironmentAgentMixin, AgentBase):
    """Bind a prebuilt policy to one environment's action contract."""

    def __init__(self, env: Any, agent: Any = None) -> None:
        self._initialize_environment(env)
        self.agent = agent

    def act(self, observation: Any) -> Any:
        if self.agent is None:
            raise RuntimeError(f"{self.family} adapter has no policy bound to it")
        return self.validate_action(action_from(self.agent, observation))

    def bind(self, agent: Any) -> "EnvironmentAgentAdapter":
        """Return a new adapter with ``agent`` attached."""

        return type(self)(self.public_env, agent)

    def make_greedy_agent(
        self,
        candidates: Callable[[Any], Iterable[Any]],
        evaluator: Callable[[Any, Any], float],
        *,
        tie_tolerance: float = 1e-12,
    ) -> "EnvironmentAgentAdapter":
        return self.bind(
            GreedyAgent(candidates, evaluator, tie_tolerance=tie_tolerance)
        )

    def make_optimization_agent(
        self,
        solve: Callable[[Any], Any],
        *,
        extract_action: Optional[Callable[[Any], Any]] = None,
    ) -> "EnvironmentAgentAdapter":
        return self.bind(OptimizationAgent(solve, extract_action=extract_action))

    def make_llm_agent(
        self,
        backend: Callable[[str], Any],
        *,
        prompt_builder: Optional[Callable[[Any], str]] = None,
        forecast_tools: Optional[ForecastToolSession] = None,
        forecast_tool: Optional[str] = None,
        max_tool_rounds: int = 2,
        tool_budget: int = 4,
    ) -> "EnvironmentAgentAdapter":
        if not callable(backend):
            raise TypeError("an LLM backend callable must be supplied")
        llm_prompt = prompt_builder or self._llm_prompt
        public_provider = getattr(self.public_env, "forecast_request", None)
        service = getattr(self.public_env, "forecast_service", None)
        if service is None:
            service = getattr(self.env, "forecast_service", None)
        if forecast_tools is None and service is not None and callable(public_provider):
            forecast_tools = ForecastToolSession(service, public_provider)
        elif forecast_tools is not None and callable(public_provider):
            forecast_tools = forecast_tools.with_context_provider(public_provider)
        if forecast_tool is not None:
            if forecast_tools is None:
                raise ValueError(
                    "forecast_tool requires a forecast service and a trusted "
                    "public forecast_request provider"
                )
            forecast_tools = forecast_tools.with_fixed_model(forecast_tool)
        return self.bind(
            LLMAgent(
                self.action_space,
                backend,
                prompt_builder=llm_prompt,
                forecast_tools=forecast_tools,
                max_tool_rounds=max_tool_rounds,
                tool_budget=tool_budget,
            )
        )

    def make_rl_agent(
        self,
        policy: Any = None,
        *,
        deterministic: bool = True,
        clip_actions: bool = True,
    ) -> "EnvironmentAgentAdapter":
        rl_agent = RLAgent(
            self.action_space,
            policy,
            observation_encoder=self.encode_observation,
            deterministic=deterministic,
            clip_actions=clip_actions,
        )
        return self.bind(rl_agent)


class EnvironmentGreedyAgent(GreedyAgentBase, EnvironmentAgentMixin):
    """Greedy policy whose candidate scores are supplied by the caller."""

    def __init__(
        self,
        env: Any,
        candidates: Callable[[Any], Iterable[Any]],
        evaluator: Callable[[Any, Any], float],
        *,
        tie_tolerance: float = 1e-12,
    ) -> None:
        self._initialize_environment(env)
        GreedyAgentBase.__init__(self, tie_tolerance=tie_tolerance)
        self.candidates = candidates
        self.evaluator = evaluator

    def candidate_actions(self, observation: Any) -> Iterable[Any]:
        return self.candidates(observation)

    def score_candidate(self, observation: Any, action: Any) -> float:
        return float(self.evaluator(observation, action))

    def act(self, observation: Any) -> Any:
        return self.validate_action(GreedyAgentBase.act(self, observation))


class EnvironmentOptimizationAgent(OptimizationAgentBase, EnvironmentAgentMixin):
    """Receding-horizon policy requiring a caller-supplied solver callback."""

    def __init__(
        self,
        env: Any,
        solve: Callable[[Any], Any],
        *,
        extract_action: Optional[Callable[[Any], Any]] = None,
    ) -> None:
        self._initialize_environment(env)
        OptimizationAgentBase.__init__(self)
        self.solve = solve
        self.extract_action = extract_action

    def solve_problem(self, observation: Any) -> Any:
        return self.solve(observation)

    def extract_optimization_action(self, result: Any) -> Any:
        if self.extract_action is not None:
            action = self.extract_action(result)
        else:
            action = OptimizationAgent._default_extract(result)
        return self.validate_action(action)


class EnvironmentLLMAgent(LLMAgentBase, EnvironmentAgentMixin):
    """LLM policy requiring a caller-supplied backend and family-aware prompt."""

    def __init__(
        self,
        env: Any,
        backend: Callable[[str], Any],
        *,
        prompt_builder: Optional[Callable[[Any], str]] = None,
        forecast_tools: Optional[ForecastToolSession] = None,
        forecast_tool: Optional[str] = None,
        context_provider: Optional[Callable[[], Any]] = None,
        forecast_service: Any = None,
        max_tool_rounds: int = 2,
        tool_budget: int = 4,
    ) -> None:
        if not callable(backend):
            raise TypeError("an LLM backend callable must be supplied")
        self._initialize_environment(env)
        self.backend = backend
        self.prompt_builder = prompt_builder or self._llm_prompt
        # The normalized public wrapper is the trusted source of safe forecast
        # context. Never discover or pass the underlying native environment's
        # forecast_request method to a model.
        public_provider = getattr(self.public_env, "forecast_request", None)
        if callable(public_provider):
            context_provider = public_provider
        if forecast_tools is None:
            public_service = getattr(self.public_env, "forecast_service", None)
            if public_service is None:
                public_service = getattr(self.env, "forecast_service", None)
            if public_service is None:
                public_service = forecast_service
            if public_service is not None and callable(context_provider):
                forecast_tools = ForecastToolSession(
                    public_service, context_provider
                )
        elif callable(context_provider):
            forecast_tools = forecast_tools.with_context_provider(context_provider)
        if forecast_tool is not None:
            if forecast_tools is None:
                raise ValueError(
                    "forecast_tool requires a forecast service and a trusted "
                    "public forecast_request provider"
                )
            forecast_tools = forecast_tools.with_fixed_model(forecast_tool)
        self._configure_forecast_tools(
            forecast_tools,
            max_tool_rounds=max_tool_rounds,
            tool_budget=tool_budget,
        )

    def build_policy_prompt(self, observation: Any) -> str:
        return self.prompt_builder(observation)

    def query_language_model(self, prompt: str) -> Any:
        return self.backend(prompt)

    def decode_language_response(self, response: Any) -> Any:
        return LLMAgent._decode(response)

    def validate_language_action(self, action: Any) -> np.ndarray:
        values = np.asarray(action, dtype=self.action_space.dtype)
        expected = self.expected_action_shape()
        if values.shape != expected:
            raise ValueError(
                f"LLM action shape {values.shape} does not match {expected}"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("LLM action must contain only finite values")
        bounded = np.clip(values, self.action_space.low, self.action_space.high)
        return self.validate_action(bounded)


class EnvironmentRLAgent(RLAgent, EnvironmentAgentMixin):
    """Inference adapter requiring an externally trained and supplied policy."""

    def __init__(
        self,
        env: Any,
        policy: Any = None,
        *,
        deterministic: bool = True,
        clip_actions: bool = True,
    ) -> None:
        self._initialize_environment(env)
        RLAgent.__init__(
            self,
            self.action_space,
            policy,
            observation_encoder=self.encode_observation,
            deterministic=deterministic,
            clip_actions=clip_actions,
        )

    def validate_rl_action(self, action: Any) -> np.ndarray:
        bounded = RLAgent.validate_rl_action(self, action)
        return self.validate_action(bounded)


__all__ = [
    "_ASUFamily",
    "_BlendingFamily",
    "_GASUFamily",
    "_GTEPFamily",
    "_GridStorageFamily",
    "_RTNFamily",
    "_STNFamily",
    "_SupplyChainFamily",
    "_UnitCommitmentFamily",
    "EnvironmentAgentAdapter",
    "EnvironmentAgentMixin",
    "EnvironmentGreedyAgent",
    "EnvironmentLLMAgent",
    "EnvironmentOptimizationAgent",
    "EnvironmentRLAgent",
]


class _ASUFamily:
    family = "asu"

    def expected_action_shape(self) -> tuple[int, ...]:
        return (int(self.env.row_liqprod),)

    def action_schema(self) -> list[str]:
        points = getattr(self.env, "extreme_points_liqp", None)
        if points is None:
            return [
                f"liquid_product_extreme_point[{index}]"
                for index in range(int(self.env.row_liqprod))
            ]
        return [
            f"liquid_product_extreme_point[{index}]={np.asarray(point).tolist()}"
            for index, point in enumerate(points)
        ]


class _GASUFamily:
    family = "gasu"

    def expected_action_shape(self) -> tuple[int, ...]:
        return (2 * len(self.env.compressors) + 1,)

    def action_schema(self) -> list[str]:
        compressors = list(self.env.compressors)
        return (
            [f"maintenance[{name}]" for name in compressors]
            + [f"production_fraction[{name}]" for name in compressors]
            + ["external_purchase_fraction"]
        )


class _BlendingFamily:
    family = "blending"

    def expected_action_shape(self) -> tuple[int, ...]:
        return (len(self.env.mapping_act),)

    def action_schema(self) -> list[str]:
        return [f"mapping_act[{index}]={path!r}" for index, path in self.env.mapping_act]


class _GTEPFamily:
    family = "gtep"

    def expected_action_shape(self) -> tuple[int, ...]:
        return (len(self.env.mapping_act),)

    def action_schema(self) -> list[str]:
        return [f"mapping_act[{index}]={path!r}" for index, path in self.env.mapping_act]


class _GridStorageFamily:
    family = "grid_storage"

    def expected_action_shape(self) -> tuple[int, ...]:
        return (int(self.env.G) + 3 * int(self.env.N) + max(int(self.env.N) - 1, 0),)

    def action_schema(self) -> list[str]:
        generators = list(getattr(self.env, "Generators", range(int(self.env.G))))
        buses = list(getattr(self.env, "Buses", range(int(self.env.N))))
        return (
            [f"generation[{generator}]" for generator in generators]
            + [f"charge[{bus}]" for bus in buses]
            + [f"discharge[{bus}]" for bus in buses]
            + [f"load_shed[{bus}]" for bus in buses]
            + [f"phase_angle[{bus}]" for bus in buses[1:]]
        )


class _UnitCommitmentFamily:
    family = "unit_commitment"

    def expected_action_shape(self) -> tuple[int, ...]:
        raw_space = getattr(self.env, "raw_action_space", None)
        if raw_space is not None:
            return (int(spaces.flatdim(raw_space)),)
        generators = int(self.env.num_gen)
        env_id = str(getattr(self.env, "env_id", "UC-v1")).lower()
        angle_count = max(int(self.env.num_bus) - 1, 0) if env_id.endswith("v1") else 0
        return (2 * generators + angle_count,)

    def action_schema(self) -> list[str]:
        raw_space = getattr(self.env, "raw_action_space", None)
        subspaces = getattr(raw_space, "spaces", None)
        if subspaces is not None:
            schema = []
            for name, subspace in subspaces.items():
                size = int(spaces.flatdim(subspace))
                schema.extend(f"{name}[{index}]" for index in range(size))
            return schema

        generators = int(self.env.num_gen)
        env_id = str(getattr(self.env, "env_id", "UC-v1")).lower()
        schema = (
            [f"commitment[{index}]" for index in range(generators)]
            + [f"generation[{index}]" for index in range(generators)]
        )
        if env_id.endswith("v1"):
            schema.extend(
                f"phase_angle[{index}]" for index in range(max(int(self.env.num_bus) - 1, 0))
            )
        return schema


class _RTNFamily:
    family = "rtn"

    def expected_action_shape(self) -> tuple[int, ...]:
        return (int(self.env.num_tasks),)

    def action_schema(self) -> list[str]:
        return [f"task_batch[{name}]" for name in self.env.task_names]


class _STNFamily:
    family = "stn"

    def expected_action_shape(self) -> tuple[int, ...]:
        return (int(self.env.num_tasks) * len(self.env.equipments),)

    def action_schema(self) -> list[str]:
        return [
            f"task_batch[{task},{equipment}]"
            for task in self.env.task_names
            for equipment in self.env.equipments
        ]


class _SupplyChainFamily:
    family = "supply_chain"

    def expected_action_shape(self) -> tuple[int, ...]:
        return (len(self.env.reordering_routes),)

    def action_schema(self) -> list[str]:
        return [
            f"reordering_route[{index}]={route!r}"
            for index, route in enumerate(self.env.reordering_routes)
        ]
