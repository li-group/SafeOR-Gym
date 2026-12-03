import io
import json
from types import SimpleNamespace

import numpy as np
from pyomo.environ import Var
import pytest

from Benchmarks import run_stage2_comparison as comparison
from algorithms.optimization_agents.rolling import resource_network_lp_action
from algorithms.llm_agents import qwen_agent
from algorithms.milp_agents import base as oracle_base
from environments.gymnasium_api import make_gymnasium_env


@pytest.mark.parametrize("family", ("rtn", "stn"))
@pytest.mark.parametrize("variant", ("deterministic", "stochastic"))
def test_periodic_reference_replays_and_reports_service_cost(tmp_path, family, variant):
    output = tmp_path / family
    args = SimpleNamespace(
        family=family, forecast_variant=variant, policies=["periodic"],
        rl_root=None, output=output, episodes=1, solver="gurobi_direct",
        solve_seconds=10, model="Qwen/Qwen3.5-9B",
    )
    assert comparison.run(args) == 0
    episode = json.loads((output / "episodes.jsonl").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    actions = [step["action"] for step in episode["decisions"]]
    task_2_coordinate = 1 if family == "rtn" else 4
    assert len(actions) == 12
    assert [a[0] for a in actions] == [1.0] * 12
    assert [a[task_2_coordinate] for a in actions] == [1.0, -1.0] * 6
    metrics = summary["families"][family]["periodic"]["metrics"]
    assert metrics["raw_cost"]["mean"] == 0.0
    assert metrics["unmet_demand_penalty"]["mean"] == 0.0


def test_qwen_client_uses_the_job_local_port(monkeypatch):
    monkeypatch.setenv("SAFEOR_QWEN_PORT", "19372")

    def endpoint(request, timeout):
        assert request.full_url == "http://127.0.0.1:19372/v1/chat/completions"
        return io.StringIO('{"choices": [{"message": {"content": "{}"}}]}')

    monkeypatch.setattr(qwen_agent, "urlopen", endpoint)
    assert qwen_agent.qwen_backend("qwen", 7, 1)("prompt") == "{}"


@pytest.mark.parametrize("family", ("rtn", "stn"))
def test_lp_projection_keeps_a_fractional_start_batch_and_drops_busy_equipment(family, monkeypatch):
    second = 1 if family == "rtn" else 4
    with make_gymnasium_env(family, difficulty="m", forecast_mode="deterministic") as env:
        env.reset(seed=0)
        start_task_two = env.action_space.low.copy()
        start_task_two[second] = env.action_space.high[second]
        observation, *_ = env.step(start_task_two)
        solver = SimpleNamespace(last_solve={"status": "ok"})

        def supply_relaxed_solution(model, _solver, **_kwargs):
            for variable in model.component_data_objects(Var):
                if variable.value is None:
                    variable.set_value(0, skip_validation=True)
            for coordinate in (0, second):
                model.start[coordinate, 0].set_value(0.25, skip_validation=True)
                model.batch[coordinate, 0].set_value(2.0)

        monkeypatch.setattr(oracle_base, "solve_to_global_optimality", supply_relaxed_solution)
        action = resource_network_lp_action(family, env, observation, solver)

        assert action[0] > env.action_space.low[0]
        np.testing.assert_array_equal(action[1:], env.action_space.low[1:])
        assert solver.last_solve["executable_first_batches"][0] == pytest.approx(2.0)
        assert solver.last_solve["executable_first_batches"][second] == 0.0
        assert solver.last_solve["repair_fallback"] is None
        _, _, _, _, info = env.step(action)
        assert info["cost"] == 0.0
