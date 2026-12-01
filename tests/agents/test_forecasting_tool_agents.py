"""Focused contracts for the bounded forecast-tool conversation path."""

from __future__ import annotations

import json
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

from algorithms.environment_adapters import ASUAgentAdapter
from algorithms.forecast_tools import ForecastToolSession
from algorithms.llm_agents.asu_agent import ASULLMAgent
from algorithms.llm_agents.base import LLMAgent, LLMAgentBase
from algorithms.llm_agents.blending_agent import BlendingLLMAgent
from algorithms.llm_agents.gasu_agent import GASULLMAgent
from algorithms.llm_agents.gtep_agent import GTEPLLMAgent
from algorithms.llm_agents.grid_storage_agent import GridStorageLLMAgent
from algorithms.llm_agents.rtn_agent import RTNLLMAgent
from algorithms.llm_agents.stn_agent import STNLLMAgent
from algorithms.llm_agents.supply_chain_agent import SupplyChainLLMAgent
from algorithms.llm_agents.unit_commitment_agent import UnitCommitmentLLMAgent
from environments.forecast_tools import ForecastRequest, ForecastResult, ForecastService


class LearnedSpy:
    def __init__(self, value):
        self.value = value
        self.histories = []

    def predict(self, history, future_horizon):
        values = np.asarray(history)
        self.histories.append(values.copy())
        return np.full((future_horizon, values.shape[1]), self.value)


class RecordingForecastService(ForecastService):
    def __init__(self):
        self.calls = []
        self.results = []
        self.models = {
            "arima": LearnedSpy(10.0),
            "sarima": LearnedSpy(20.0),
        }
        super().__init__(self.models)

    def forecast(self, name, request: ForecastRequest) -> ForecastResult:
        self.calls.append((name, request))
        result = super().forecast(name, request)
        self.results.append(result)
        return result


def _request(history=None):
    if history is None:
        history = np.array([[1.0, 101.0], [2.0, 102.0]], dtype=np.float64)
    return ForecastRequest(np.asarray(history), issue_time=2, horizon=3)


def _session(service=None, provider=None, *, allowed_models=None):
    service = service or RecordingForecastService()
    provider = provider or _request
    return ForecastToolSession(service, provider, allowed_models=allowed_models), service


def _tool_agent(backend, session, *, action_size=2, **kwargs):
    action_space = gym.spaces.Box(-1.0, 1.0, shape=(action_size,), dtype=np.float32)
    return LLMAgent(
        action_space,
        backend,
        prompt_builder=lambda _observation: "Choose an action.",
        forecast_tools=session,
        **kwargs,
    )


def _prompt_forecast_results(prompt):
    marker = "\nStructured forecast tool results (complete forecast windows and metadata):\n"
    encoded = prompt.split(marker, 1)[1].splitlines()[0]
    return json.loads(encoded)["forecast_results"]


def test_multiple_models_use_only_trusted_history_and_return_full_results():
    session, service = _session()
    prompts = []

    def backend(prompt):
        prompts.append(prompt)
        if len(prompts) == 1:
            return {"forecast_calls": [{"model": "arima"}, {"model": "sarima"}]}
        if len(prompts) == 2:
            assert '"forecast_results"' in prompt
            assert '"model_name":"arima"' in prompt
            assert '"model_name":"sarima"' in prompt
            assert '"model_used":"arima"' in prompt
            assert '"status":"ok"' in prompt
            assert '"window":[[2.0,102.0],[10.0,10.0]' in prompt
            assert '"window":[[2.0,102.0],[20.0,20.0]' in prompt
            return {"action": [0.25, -0.5]}
        raise AssertionError("the conversation should need exactly one tool turn")

    agent = _tool_agent(backend, session, max_tool_rounds=1, tool_budget=2)
    selected = agent.act(np.array([0.0]))

    np.testing.assert_allclose(selected, [0.25, -0.5])
    assert [name for name, _request in service.calls] == ["arima", "sarima"]
    assert all(isinstance(result, ForecastResult) for result in service.results)
    assert service.calls[0][1] is service.calls[1][1]
    for _name, request in service.calls:
        np.testing.assert_array_equal(request.history, _request().history)
        assert request.issue_time == 2
        assert request.horizon == 3
    for model in service.models.values():
        assert model.histories
        for history in model.histories:
            assert history.ndim == 2
            assert history.shape[1] == 2
            assert history.shape[0] <= 2
            np.testing.assert_array_equal(history, _request().history[: len(history)])
    assert len(prompts) == 2


def test_forecast_results_accumulate_across_multiple_tool_rounds():
    session, service = _session()
    prompts = []
    replies = iter(
        [
            {"forecast_calls": [{"model": "arima"}]},
            {"forecast_calls": [{"model": "sarima"}]},
            {"action": [0.0, 0.5]},
        ]
    )

    def backend(prompt):
        prompts.append(prompt)
        return next(replies)

    agent = _tool_agent(
        backend, session, max_tool_rounds=2, tool_budget=2
    )

    np.testing.assert_allclose(agent.act(np.array([0.0])), [0.0, 0.5])
    first_round = _prompt_forecast_results(prompts[1])
    second_round = _prompt_forecast_results(prompts[2])
    assert [item["model"] for item in first_round] == ["arima"]
    assert [item["model"] for item in second_round] == ["arima", "sarima"]
    assert [name for name, _request in service.calls] == ["arima", "sarima"]


def test_llm_cannot_override_history_or_pass_extra_tool_arguments():
    session, service = _session()
    agent = _tool_agent(
        lambda _prompt: {
            "forecast_calls": [
                {"model": "arima", "history": [[999.0, 999.0]]}
            ]
        },
        session,
    )

    with pytest.raises(ValueError, match="only a 'model'"):
        agent.act(np.array([0.0]))
    assert service.calls == []


def test_context_provider_must_return_the_core_forecast_request():
    session, service = _session(
        provider=lambda: {
            "history": [[1.0]],
            "issue_time": 0,
            "horizon": 1,
        }
    )
    agent = _tool_agent(
        lambda _prompt: {"forecast_calls": [{"model": "arima"}]}, session
    )

    with pytest.raises(TypeError, match="must return a ForecastRequest"):
        agent.act(np.array([0.0]))
    assert service.calls == []


@pytest.mark.parametrize(
    "response,match",
    [
        ({"forecast_calls": "arima"}, "non-empty list"),
        ({"forecast_calls": [{"name": "arima"}]}, "only a 'model'"),
        ({"forecast_calls": [{"model": "missing"}]}, "unknown forecast model"),
        ({}, "must contain 'forecast_calls' or a final 'action'"),
    ],
)
def test_invalid_tool_calls_unknown_models_and_missing_action_are_clear(response, match):
    session, service = _session()
    agent = _tool_agent(lambda _prompt: response, session)

    with pytest.raises(ValueError, match=match):
        agent.act(np.array([0.0]))
    assert service.calls == []


def test_tool_budget_is_checked_before_any_model_runs():
    session, service = _session()
    agent = _tool_agent(
        lambda _prompt: {
            "forecast_calls": [{"model": "arima"}, {"model": "sarima"}]
        },
        session,
        tool_budget=1,
    )

    with pytest.raises(ValueError, match="forecast tool budget exceeded"):
        agent.act(np.array([0.0]))
    assert service.calls == []


def test_terminal_forecast_context_provider_error_is_reported():
    service = RecordingForecastService()

    def terminal_provider():
        raise RuntimeError("episode is complete")

    session, _service = _session(service, terminal_provider)
    agent = _tool_agent(
        lambda _prompt: {"forecast_calls": [{"model": "arima"}]}, session
    )

    with pytest.raises(RuntimeError, match="forecast context provider failed: episode is complete"):
        agent.act(np.array([0.0]))
    assert service.calls == []


def test_round_limit_allows_results_then_rejects_another_tool_turn():
    session, service = _session()
    replies = iter(
        [
            {"forecast_calls": [{"model": "arima"}]},
            {"forecast_calls": [{"model": "sarima"}]},
        ]
    )
    agent = _tool_agent(
        lambda _prompt: next(replies),
        session,
        max_tool_rounds=1,
        tool_budget=2,
    )

    with pytest.raises(ValueError, match="round limit exceeded"):
        agent.act(np.array([0.0]))
    assert [name for name, _request in service.calls] == ["arima"]


def test_final_action_keeps_existing_shape_validation():
    session, _service = _session()
    agent = _tool_agent(
        lambda _prompt: {"action": [0.0]}, session, action_size=2
    )

    with pytest.raises(ValueError, match="shape"):
        agent.act(np.array([0.0]))


def test_legacy_backend_contract_still_makes_one_call_without_tools():
    prompts = []

    def backend(prompt):
        prompts.append(prompt)
        return json.dumps({"action": [0.5, -0.25]})

    agent = LLMAgent(
        gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32),
        backend,
        prompt_builder=lambda _observation: "legacy prompt",
    )

    np.testing.assert_allclose(agent.act(np.array([0.0])), [0.5, -0.25])
    assert prompts == ["legacy prompt"]


def test_environment_agent_prefers_safe_public_forecast_request():
    service = RecordingForecastService()
    trusted = _request(np.array([[3.0, 30.0]], dtype=np.float64))
    native = SimpleNamespace(
        action_space=gym.spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32),
        row_liqprod=1,
        forecast_request=lambda: pytest.fail("native truth provider was accessed"),
    )
    public_env = SimpleNamespace(
        legacy_env=native,
        action_space=native.action_space,
        observation_space=gym.spaces.Box(-100.0, 100.0, shape=(1,), dtype=np.float32),
        forecast_request=lambda: trusted,
    )
    session, _unused_service = _session(
        service,
        provider=lambda: pytest.fail("session provider should be replaced by wrapper"),
    )
    agent = ASULLMAgent(
        public_env,
        lambda _prompt: {"forecast_calls": [{"model": "arima"}]}
        if not service.calls
        else {"action": [0.5]},
        forecast_tools=session,
        max_tool_rounds=1,
        tool_budget=1,
    )

    np.testing.assert_allclose(agent.act(np.array([0.0])), [0.5])
    np.testing.assert_array_equal(service.calls[0][1].history, trusted.history)


def test_environment_factory_can_fix_one_forecast_model():
    service = RecordingForecastService()
    trusted = _request(np.array([[4.0, 40.0]], dtype=np.float64))
    action_space = gym.spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32)
    native = SimpleNamespace(action_space=action_space, row_liqprod=1)
    public_env = SimpleNamespace(
        legacy_env=native,
        action_space=action_space,
        observation_space=gym.spaces.Box(-100.0, 100.0, shape=(1,), dtype=np.float32),
        forecast_request=lambda: trusted,
        forecast_service=service,
    )
    adapter = ASUAgentAdapter(public_env)
    prompts = []

    def backend(prompt):
        prompts.append(prompt)
        if len(prompts) == 1:
            assert 'Registered models: ["arima"]' in prompt
            return {"forecast_calls": [{"model": "arima"}]}
        return {"action": [0.5]}

    llm_adapter = adapter.make_llm_agent(
        backend,
        forecast_tool="arima",
        max_tool_rounds=1,
        tool_budget=1,
    )

    np.testing.assert_allclose(llm_adapter.act(np.array([0.0])), [0.5])
    assert [name for name, _request in service.calls] == ["arima"]
    np.testing.assert_array_equal(service.calls[0][1].history, trusted.history)


def test_all_nine_environment_llm_classes_inherit_the_generic_tool_workflow():
    environment_agents = (
        ASULLMAgent,
        BlendingLLMAgent,
        GASULLMAgent,
        GTEPLLMAgent,
        GridStorageLLMAgent,
        RTNLLMAgent,
        STNLLMAgent,
        SupplyChainLLMAgent,
        UnitCommitmentLLMAgent,
    )

    assert LLMAgent.act is LLMAgentBase.act
    assert all(agent_type.act is LLMAgentBase.act for agent_type in environment_agents)
