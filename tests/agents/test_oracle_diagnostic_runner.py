"""Focused tests for the reusable privileged oracle replay runner."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from Benchmarks import run_oracle_diagnostics as runner
from environments.gymnasium_api import FAMILIES


class _Box:
    def __init__(self):
        self.low = np.array([-1.0], dtype=np.float32)
        self.high = np.array([1.0], dtype=np.float32)
        self.shape = (1,)
        self.dtype = np.dtype(np.float32)


class _ReplayEnv:
    def __init__(self):
        self.action_space = _Box()
        self.index = 0
        self.actions = []
        self.closed = False

    def reset(self, *, seed=None):
        self.seed = seed
        self.index = 0
        return np.array([0.0], dtype=np.float32), {}

    def step(self, action):
        rewards = (4.0, -2.0, 3.0)
        costs = (0.0, 1.0, 0.5)
        self.actions.append(np.asarray(action).copy())
        reward = rewards[self.index]
        cost = costs[self.index]
        self.index += 1
        terminated = self.index == len(rewards)
        observation = np.array([self.index], dtype=np.float32)
        return observation, reward, terminated, False, {"cost": cost}

    def privileged_evaluation_diagnostics(self):
        return {"privileged": True, "evaluator_only": 17}

    def close(self):
        self.closed = True


class _FakeAgent:
    instances = []
    capabilities = SimpleNamespace(
        family="unit_commitment",
        supported=True,
        problem_class="MILP",
        uses_actual_future_timeseries=True,
        upper_bound_certified=False,
        reason="Tiny test domain.",
    )

    def __init__(self, env):
        self.env = env
        self.solve_calls = 0
        self.instances.append(self)
        self.plan = np.array([[0.1], [0.2], [0.3]], dtype=np.float32)

    def capability_report(self):
        return self.capabilities

    def solve(self):
        self.solve_calls += 1
        return SimpleNamespace(
            plan=self.plan,
            to_report=lambda: {
                "family": "unit_commitment",
                "action": [0.1],
                "plan": self.plan.tolist(),
                "objective_value": -5.0,
                "objective_sense": "minimize",
                "objective_metric": "operating_cost",
                "safety_budget": 0.0,
                "problem_class": "MILP",
                "upper_bound_certified": False,
                "snapshot": {"family": "unit_commitment", "horizon": 3, "data": {"limit": 10}},
                "metrics": {
                    "predicted_reward": 5.0,
                    "predicted_cost": 1.5,
                    "predicted_return": 3.5,
                },
            },
        )


def test_runner_registers_every_canonical_world():
    assert tuple(runner.FAMILY_AGENT_TYPES) == tuple(FAMILIES)


def test_replays_full_plan_once_and_accounts_for_raw_and_penalized_values():
    env = _ReplayEnv()
    _FakeAgent.instances.clear()
    seen_kwargs = {}

    def make_env(family, **kwargs):
        seen_kwargs.update(family=family, **kwargs)
        return env

    row = runner.run_family_diagnostic(
        "unit_commitment",
        difficulty="xxs",
        seed=7,
        env_factory=make_env,
        agent_types={"unit_commitment": _FakeAgent},
    )

    assert row["status"] == "passed"
    assert seen_kwargs == {
        "family": "unit_commitment",
        "difficulty": "xxs",
        "seed": 7,
        "forecast_mode": "deterministic",
        "device": "cpu",
    }
    assert env.seed == 7
    assert env.closed
    assert _FakeAgent.instances[0].solve_calls == 1
    replay = row["replay"]
    assert replay["actual"] == {
        "raw_reward": 5.0,
        "cost": 1.5,
        "penalized_return": 3.5,
    }
    assert [step["penalized_return"] for step in replay["steps"]] == [4.0, -3.0, 2.5]
    assert [step["cumulative_penalized_return"] for step in replay["steps"]] == [4.0, 1.0, 3.5]
    assert len(replay["steps"]) == 3
    assert replay["final_observation"] == [3.0]
    assert replay["comparisons"]["model_objective_sign"]["predicted_from_metric"] == -5.0
    assert replay["comparisons"]["model_objective_sign"]["status"] == "matched"
    assert replay["diagnostics_privileged"] is True
    assert replay["diagnostics"]["evaluator_only"] == 17
    assert row["oracle"]["objective_metric"] == "operating_cost"
    assert row["oracle"]["safety_budget"] == 0.0
    assert row["oracle"]["problem_class"] == "MILP"
    assert row["oracle"]["model_report_privileged"] is True
    assert row["oracle"]["domain_limits"]["planning_domain"] == "Tiny test domain."
    assert row["oracle"]["domain_limits"]["instance_snapshot"]["data"]["limit"] == 10
    assert row["upper_bound_certified"] is False


def test_solver_failure_is_an_error_record_not_a_pass():
    env = _ReplayEnv()

    class UnavailableAgent(_FakeAgent):
        def solve(self):
            raise RuntimeError("Solver gurobi is unavailable.")

    row = runner.run_family_diagnostic(
        "unit_commitment",
        env_factory=lambda *_args, **_kwargs: env,
        agent_types={"unit_commitment": UnavailableAgent},
    )

    assert row["status"] == "error"
    assert row["error"]["type"] == "RuntimeError"
    assert "unavailable" in row["error"]["message"]
    assert "replay" not in row
    assert env.closed


def test_json_output_refuses_replacement_without_opt_in(tmp_path):
    output = tmp_path / "oracle-report.json"
    original = '{"keep": true}\n'
    output.write_text(original, encoding="utf-8")

    with pytest.raises(FileExistsError):
        runner.save_json_report({"replacement": True}, output)

    assert output.read_text(encoding="utf-8") == original
    runner.save_json_report({"replacement": True}, output, overwrite=True)
    assert json.loads(output.read_text(encoding="utf-8")) == {"replacement": True}


def test_real_unit_commitment_smoke_when_gurobi_is_available():
    import pyomo.environ as pyo

    if not pyo.SolverFactory("gurobi").available(exception_flag=False):
        pytest.skip("Gurobi is not installed in this test environment")

    report = runner.run_diagnostics("unit_commitment", difficulty="xxs", seed=7)
    assert report["summary"]["status"] == "passed"
    assert report["runs"][0]["replay"]["comparisons"]["raw_reward"]["status"] == "matched"
    assert report["runs"][0]["replay"]["comparisons"]["cost"]["status"] == "matched"
