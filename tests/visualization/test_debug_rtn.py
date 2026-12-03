"""Tests for the explicit CPU RTN debug runner."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import numpy as np
import pytest

from environments.config_generators.network import generate_rtn_config
from visualization import debug_rtn


def _decoder_env():
    return SimpleNamespace(
        resources=["raw", "product"],
        pending_resources=["product", "machine"],
        products=["product"],
        exogenous_series_layout={"utility_prices": ("power",)},
        T=3,
        forecast_horizon=2,
        max_tau=2,
    )


def test_decode_observation_uses_named_blocks_and_keeps_windows_separate():
    native = _decoder_env()
    observation = np.array(
        [
            11.0,
            12.0,  # inventory
            1.0,
            2.0,
            3.0,
            4.0,  # pending: delivery offset, then pending resource
            -21.0,
            -22.0,
            -23.0,  # demand block, one product per period
            100.0,
            101.0,  # utility forecast block
        ],
        dtype=np.float32,
    )

    decoded = debug_rtn._decode_observation(observation, native, period=1)
    observation[:] = 999.0

    assert decoded["t"] == 1
    assert decoded["inventory"] == {"raw": 11.0, "product": 12.0}
    assert decoded["pending"] == {
        "product @ t+1": 1.0,
        "machine @ t+1": 2.0,
        "product @ t+2": 3.0,
        "machine @ t+2": 4.0,
    }
    assert decoded["forecast"] == {"product": -21.0}
    assert decoded["demand"] == {"product": -21.0}
    assert decoded["visible_demand_window"] == {"product": [-21.0, -22.0]}
    assert decoded["visible_utility_window"] == {"power": [100.0, 101.0]}


def test_terminal_decode_does_not_turn_padding_into_realized_demand():
    decoded = debug_rtn._decode_observation(
        np.zeros(2 + 4 + 3 + 2, dtype=np.float32), _decoder_env(), period=3
    )

    assert decoded["visible_demand_window"] == {"product": []}
    assert decoded["visible_utility_window"] == {"power": []}
    assert decoded["forecast"] == {}
    assert decoded["demand"] == {}


def test_default_run_matches_fixed_reference_and_saves_artifacts(tmp_path, monkeypatch):
    environments = []
    sanitizer_calls = []
    real_factory = debug_rtn.make_gymnasium_env

    def counting_factory(family, *args, **kwargs):
        env = real_factory(family, *args, **kwargs)
        native = env.legacy_env
        original = native.sanitize_action

        def counted_sanitizer(action):
            sanitizer_calls.append(np.array(action, copy=True))
            return original(action)

        native.sanitize_action = counted_sanitizer
        environments.append((env, native))
        return env

    monkeypatch.setattr(debug_rtn, "make_gymnasium_env", counting_factory)
    output_dir = tmp_path / "rtn-debug"
    result = debug_rtn.run_debug_rtn(output_dir=output_dir)

    assert result["steps_completed"] == 3
    assert len(sanitizer_calls) == 3  # The native sanitizer ran once per env.step.
    assert len(environments) == 1
    assert environments[0][1].t == 3
    trace = json.loads((output_dir / "trace.json").read_text(encoding="utf-8"))
    assert trace["metadata"]["reset_seed"] == 17
    assert trace["metadata"]["agent_seed"] == 42
    assert trace["metadata"]["episode_horizon"] == 3
    assert trace["metadata"]["forecast_horizon"] == 3

    np.testing.assert_allclose(
        [step["raw_action"][0] for step in trace["steps"]],
        [0.5479121208190918, -0.12224312126636505, 0.7171958684921265],
        rtol=0,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        trace["rewards"],
        [9.428747198989395, 10.903141947289615, 9.547450392883901],
        rtol=0,
        atol=1e-7,
    )
    assert trace["costs"] == pytest.approx([0.0, 0.0, 0.0])
    assert [step["reward_minus_cost"] for step in trace["steps"]] == pytest.approx(
        trace["rewards"]
    )
    assert trace["states"][-1]["inventory"] == pytest.approx(
        {
            "raw_1": 69.96084594726562,
            "product_1": 34.307586669921875,
            "equipment_1": 1.0,
        }
    )
    assert [
        len(state["visible_demand_window"]["product_1"])
        for state in trace["states"]
    ] == [3, 2, 1, 0]
    assert all(
        state["classification"] == "privileged_offline_physical_state"
        for state in trace["privileged_physical_states"]
    )
    assert all(
        step["actual_sanitized_action_by_task"] is not None
        for step in trace["steps"]
    )

    # After-arrivals states have already transferred due-now product/equipment
    # into inventory. The offline auditor must not find hidden due-now entries.
    t1_physical = trace["privileged_physical_states"][1]
    queue_diagnostic = t1_physical["queue_layout_diagnostic"]
    assert queue_diagnostic["due_now_by_resource"] == {}
    assert queue_diagnostic["due_now_omitted_from_agent_pending_layout"] is False
    assert sum(abs(value) for value in trace["states"][1]["pending"].values()) <= 1e-8
    assert all(
        abs(value) <= 1e-8
        for state in trace["privileged_queue_auditor_states"]
        for label, value in state["pending"].items()
        if "@ due_now" in label
    )
    for state in trace["states"][1:]:
        assert state["inventory"]["equipment_1"] == pytest.approx(1.0)
    assert trace["states"][1]["inventory"]["product_1"] == pytest.approx(
        38.46674346923828 + 4.28402042388916 - 4.95383882522583
    )

    for index in range(4):
        image_path = output_dir / f"step_{index:03d}.png"
        assert image_path.is_file() and image_path.stat().st_size > 0
    for name in ("summary.png", "auditor_summary.png", "config.json", "console.txt"):
        assert (output_dir / name).is_file()
    console = (output_dir / "console.txt").read_text(encoding="utf-8")
    assert "s_0 before a_0; exact D_0 is demand-window slot 0" in console
    assert "negative values represent withdrawals" in console
    assert "raw operating reward" in console
    assert "WARNING — due-now RTN queue entries are outside the agent pending layout" not in console
    assert "slots in the agent observation start at t+1" in console
    assert "actual_sanitized_native_action_by_task" in console

    summary_before = (output_dir / "summary.png").read_bytes()
    with pytest.raises(FileExistsError, match="--overwrite"):
        debug_rtn.run_debug_rtn(output_dir=output_dir)
    assert (output_dir / "summary.png").read_bytes() == summary_before


def test_config_file_path_loads_native_cpu_rtn_directly(tmp_path):
    config_path = tmp_path / "custom-rtn.json"
    config_path.write_text(
        json.dumps(
            generate_rtn_config("xxs", seed=9, forecast_mode="deterministic")
        ),
        encoding="utf-8",
    )

    env = debug_rtn._make_env(seed=17, config_file=config_path)
    try:
        assert env.family == "rtn"
        assert env.legacy_env.config_file == str(config_path.resolve())
        assert env.legacy_env.device == "cpu"
        assert env.legacy_env.T == 3
    finally:
        env.close()


def test_formal_rtn_random_rollout_without_omnisafe():
    repo_root = Path(__file__).resolve().parents[2]
    script = textwrap.dedent(
        """
        import importlib.abc
        import json
        import sys

        class BlockOmniSafe(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "omnisafe" or fullname.startswith("omnisafe."):
                    raise ModuleNotFoundError("OmniSafe blocked by smoke test", name=fullname)
                return None

        sys.meta_path.insert(0, BlockOmniSafe())

        import pyomo.environ as pyo
        import pyomo.opt
        solver_calls = []
        def forbid_solver(*args, **kwargs):
            solver_calls.append((args, kwargs))
            raise AssertionError("the RTN random rollout must not call a solver")
        pyomo.opt.SolverFactory = forbid_solver
        pyo.SolverFactory = forbid_solver

        from environments.gymnasium_api import make_gymnasium_env
        from algorithms.random_agents.rtn_agent import RTNRandomAgent

        env = make_gymnasium_env(
            "rtn", difficulty="xxs", seed=17,
            forecast_mode="deterministic", device="cpu",
        )
        try:
            agent = RTNRandomAgent(env, seed=42)
            observation, _info = env.reset(seed=17)
            assert observation.shape == env.observation_space.shape
            assert env.observation_space.contains(observation)
            terminated = truncated = False
            for _ in range(3):
                action = agent.act(observation)
                assert action.shape == env.action_space.shape
                observation, reward, terminated, truncated, info = env.step(action)
                assert observation.shape == env.observation_space.shape
                assert env.observation_space.contains(observation)
                assert isinstance(reward, float)
                assert "cost" in info
            assert terminated and not truncated
            assert not solver_calls
            assert not any(
                name == "omnisafe" or name.startswith("omnisafe.")
                for name in sys.modules
            )
            print(json.dumps({"steps": 3, "terminated": terminated, "truncated": truncated}))
        finally:
            env.close()
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=90,
    )

    assert completed.returncode == 0, (
        f"subprocess failed\nstdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    )
    result = json.loads(completed.stdout.strip().splitlines()[-1])
    assert result == {"steps": 3, "terminated": True, "truncated": False}
