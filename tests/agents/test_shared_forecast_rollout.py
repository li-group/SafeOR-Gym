"""Exercise a real environment and registry through a scripted LLM backend."""

import json

import numpy as np

from algorithms.forecast_tools import ForecastToolSession
from algorithms.llm_agents.rtn_agent import RTNLLMAgent
from environments.forecast_tools import ForecastService
from environments.gymnasium_api import make_gymnasium_env


def test_rtn_llm_queries_multiple_models_before_physical_step():
    service = ForecastService()
    env = make_gymnasium_env(
        "rtn", difficulty="s", seed=7,
        forecast_tool="persistence", forecast_service=service,
    )
    try:
        observation, _ = env.reset(seed=7)
        request = env.forecast_request()
        calls = []
        expected_action = env.action_space.low.copy()

        def backend(prompt):
            calls.append(prompt)
            if len(calls) == 1:
                return {"forecast_calls": [{"model": "gaussian"}, {"model": "arima"}]}
            result_text = prompt.split("and metadata):\n", 1)[1].split("\nReturn", 1)[0]
            results = json.loads(result_text)["forecast_results"]
            assert [item["model"] for item in results] == ["gaussian", "arima"]
            for item in results:
                result = item["result"]
                assert result["issue_time"] == request.issue_time
                np.testing.assert_array_equal(result["window"][0], request.history[-1])
                assert np.asarray(result["window"]).shape == (request.horizon, request.history.shape[1])
            assert results[1]["result"]["status"] == "fallback"
            return {"action": expected_action.tolist()}

        agent = RTNLLMAgent(
            env, backend,
            forecast_tools=ForecastToolSession(service, env.forecast_request),
            max_tool_rounds=1, tool_budget=2,
        )
        action = agent.act(observation)
        assert env.forecast_request().issue_time == request.issue_time
        np.testing.assert_array_equal(action, expected_action)
        next_observation, reward, terminated, truncated, info = env.step(action)
        assert np.isfinite(next_observation).all()
        assert np.isfinite(reward)
        assert "forecast_realization" not in info
        if not (terminated or truncated):
            assert env.forecast_request().issue_time == request.issue_time + 1
    finally:
        env.close()
