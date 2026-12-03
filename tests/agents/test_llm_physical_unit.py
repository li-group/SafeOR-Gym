"""Focused tests for physical-unit language-model policy adapters."""

import json
import io
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

from algorithms.llm_agents.physical_unit import (
    ActionCoordinate,
    PHYSICAL_UNIT_LLM_FAMILIES,
    PhysicalUnitLLMPolicyAdapter,
    action_spec_from_environment,
    build_physical_unit_policy_prompt,
    diagnose_rtn_action_feasibility,
    physical_action_to_native_action,
)


class _FakeRTN:
    family = "rtn"

    def __init__(self):
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.num_tasks = 2
        self.task_names = ["make_product", "consume_product"]
        self.resources = ["feed", "product", "mixer"]
        self.materials = ["feed", "product"]
        self.reactants = ["feed"]
        self.products = ["product"]
        self.equipments = ["mixer"]
        self.pending_resources = ["product", "mixer"]
        self.utility_costs = {}
        self.max_tau = 1
        self.forecast_horizon = 0
        self.T = 2
        self.t = 0
        self.min_batch = np.asarray([0.0, 0.0], dtype=np.float32)
        self.max_batch = np.asarray([10.0, 8.0], dtype=np.float32)
        self.task_taus = [1, 1]
        self.task_equipments = [["mixer"], []]
        self.task_stoichs = [
            {"feed": -1.0, "product": 1.0, "mixer": -1.0},
            {"product": -1.0},
        ]
        self.lower_bounds = np.zeros(3, dtype=np.float32)


def _rtn_observation(*, mixer=1.0, issue_time=0):
    # inventory, t+1 pending product/equipment, signed product demand
    return np.asarray([10.0, 0.0, mixer, 0.0, 1.0, -5.0, 0.0], dtype=np.float32)


def _payload(prompt):
    return json.loads(prompt.splitlines()[-1])


@pytest.mark.parametrize("family", ("asu", "blending", "gasu", "grid_storage", "gtep",
                                    "rtn", "stn", "supply_chain", "unit_commitment"))
def test_qwen_uses_exact_length_action_schema(family, monkeypatch):
    from Benchmarks import run_stage2_comparison
    from environments.seeded_env import make_seeded_gymnasium_env

    with make_seeded_gymnasium_env(family, difficulty="m") as env:
        observation, _ = env.reset(seed=0)
        adapter = run_stage2_comparison.make_qwen_policy(family, env, "qwen", 7)
        count = int(np.prod(env.action_space.shape))

        def endpoint(request, timeout, *, missing=False):
            body = json.loads(request.data)
            schema = body["response_format"]["json_schema"]["schema"]
            assert schema["required"] == ["action"]
            assert schema["additionalProperties"] is False
            assert schema["properties"]["action"] == {
                "type": "array", "items": {"type": "number"},
                "minItems": count, "maxItems": count,
            }
            payload = _payload(body["messages"][0]["content"])
            rules = payload["operating_rules"]
            assert rules["operating_constraints"] and rules["safety_penalties"]
            assert rules["configured_parameters"]
            if family == "gtep":
                assert rules["configured_parameters"]["D"] == env._safe_env.legacy_env.D
            if family == "gasu":
                assert all("mttf" not in unit for unit in rules["configured_parameters"]["compressors"].values())
            coordinates = payload["action_coordinates"]
            assert [item["index"] for item in coordinates] == list(range(count))
            values = [item["minimum"] for item in coordinates]
            return io.StringIO(json.dumps({"choices": [{"message": {
                "content": json.dumps({"action": values[:-1] if missing else values}),
            }, "finish_reason": "stop"}]}))

        monkeypatch.setattr(run_stage2_comparison, "urlopen", endpoint)
        np.testing.assert_allclose(adapter.act(observation), env.action_space.low)
        assert len(adapter.last_physical_action) == count
        monkeypatch.setattr(run_stage2_comparison, "urlopen",
                            lambda req, timeout: endpoint(req, timeout, missing=True))
        with pytest.raises(ValueError, match="values; expected"):
            adapter.act(observation)
        assert adapter.last_physical_action is None


def test_physical_prompt_supports_all_nine_families_and_hides_native_bounds():
    from algorithms.llm_agents import PhysicalUnitLLMPolicyAdapter as PublicAdapter

    assert PublicAdapter is PhysicalUnitLLMPolicyAdapter
    coordinate = ActionCoordinate(
        "flow[feed,out]", "kg per period", 0.0, 12.0, -1.0, 1.0,
        idle_value=0.0,
    )
    for family in PHYSICAL_UNIT_LLM_FAMILIES:
        prompt = build_physical_unit_policy_prompt(
            family, {"inventory": {"feed": 4.0}}, [coordinate]
        )
        payload = _payload(prompt)
        action = payload["action_coordinates"][0]
        assert payload["family"] == family
        assert action["name"] == "flow[feed,out]"
        assert action["unit"] == "kg per period"
        assert action["minimum"] == 0.0
        assert action["maximum"] == 12.0
        assert "native_minimum" not in action
        assert "native_maximum" not in action
        assert "solver" in prompt.lower()
        assert "maximize operating reward" in prompt.lower()
        assert "preexisting inventory" in prompt.lower()


def test_physical_conversion_maps_zero_to_idle_and_does_not_clip_proposals():
    spec = [ActionCoordinate("batch", "kg", 0.0, 10.0, -1.0, 1.0, idle_value=0.0)]

    np.testing.assert_allclose(physical_action_to_native_action({"batch": 0.0}, spec), [-1.0])
    np.testing.assert_allclose(physical_action_to_native_action({"batch": 10.0}, spec), [1.0])
    # Out-of-range proposals remain visible to the simulator for its own scoring.
    np.testing.assert_allclose(physical_action_to_native_action({"batch": 15.0}, spec), [2.0])


def test_rtn_prompt_names_issue_time_observations_and_equipment_release():
    env = _FakeRTN()
    env.t = 1
    prompt = PhysicalUnitLLMPolicyAdapter(
        env, lambda _prompt: {"action": {"task_batch[make_product]": 0.0,
                                         "task_batch[consume_product]": 0.0}},
        family="rtn",
    ).build_policy_prompt(_rtn_observation(mixer=0.0))
    payload = _payload(prompt)
    observation = payload["issue_time_observation"]

    assert observation["inventory"]["feed"] == 10.0
    assert observation["visible_demand"]["t+0"]["product"] == -5.0
    assert observation["padded_demand_offsets"] == ["t+1"]
    assert observation["equipment_status"]["mixer"]["busy_or_unavailable"] is True
    assert observation["equipment_releases_by_offset"]["t+1"]["mixer"] == 1.0
    assert "currently occupied" in observation["pending_output_semantics"]
    assert "requires equipment ['mixer']" in payload["action_coordinates"][0]["description"]
    assert payload["action_coordinates"][0]["idle_value"] == 0.0


def test_rtn_demand_driven_action_and_busy_equipment_report_never_gate_action():
    env = _FakeRTN()

    def backend(prompt):
        payload = _payload(prompt)
        visible_need = payload["issue_time_observation"]["visible_demand"]["t+0"]["product"]
        batch = 5.0 if visible_need < 0.0 else 0.0
        return {"action": {"task_batch[make_product]": batch,
                           "task_batch[consume_product]": 0.0}}

    adapter = PhysicalUnitLLMPolicyAdapter(
        env, backend, family="rtn", report_rtn_feasibility=True,
    )
    native_action = adapter.act(_rtn_observation(mixer=0.0))

    # A visible need selects production. Even though the mixer is unavailable,
    # the adapter reports the issue and passes the proposal through unchanged.
    np.testing.assert_allclose(native_action, [0.0, -1.0])
    assert adapter.last_physical_action == {
        "task_batch[make_product]": 5.0,
        "task_batch[consume_product]": 0.0,
    }
    assert adapter.last_feasibility_report["feasible"] is False
    assert adapter.last_feasibility_report["violations"][0]["type"] == "equipment_unavailable"

    idle = PhysicalUnitLLMPolicyAdapter(
        env,
        lambda _prompt: {"action": {"task_batch[make_product]": 0.0,
                                     "task_batch[consume_product]": 0.0}},
        family="rtn",
    )
    np.testing.assert_allclose(idle.act(_rtn_observation()), [-1.0, -1.0])
    assert idle.last_feasibility_report is None


def test_rtn_positive_minimum_batch_is_rejected_when_zero_idle_cannot_be_encoded():
    env = _FakeRTN()
    env.min_batch[0] = 1.0

    with pytest.raises(ValueError, match="Vmin to be 0"):
        action_spec_from_environment(env, "rtn")

    with pytest.raises(ValueError, match="cannot represent idle"):
        PhysicalUnitLLMPolicyAdapter(env, lambda _prompt: {}, family="rtn")


def test_stn_positive_minimum_batch_is_rejected_when_zero_idle_cannot_be_encoded():
    env = SimpleNamespace(
        action_space=gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32),
        num_tasks=1,
        task_names=["heat"],
        equipments=["vessel"],
        max_batch=np.asarray([[10.0]]),
        min_batch=np.asarray([[1.0]]),
    )

    with pytest.raises(ValueError, match="STN physical zero-idle"):
        action_spec_from_environment(env, "stn")

    with pytest.raises(ValueError, match="cannot represent idle"):
        PhysicalUnitLLMPolicyAdapter(env, lambda _prompt: {}, family="stn")


def test_rtn_feasibility_diagnostic_is_report_only():
    env = _FakeRTN()
    action = {"task_batch[make_product]": 5.0, "task_batch[consume_product]": 0.0}
    report = diagnose_rtn_action_feasibility(env, _rtn_observation(mixer=0.0), action)

    assert report["feasible"] is False
    assert report["violations"]
    assert action["task_batch[make_product]"] == 5.0


def test_failed_response_clears_previous_action_and_diagnostic():
    env = _FakeRTN()
    responses = [
        {"action": {"task_batch[make_product]": 0.0,
                    "task_batch[consume_product]": 0.0}},
        {"action": {"unexpected": 1.0}},
    ]
    adapter = PhysicalUnitLLMPolicyAdapter(
        env, lambda _prompt: responses.pop(0), family="rtn",
        report_rtn_feasibility=True,
    )
    adapter.act(_rtn_observation())
    assert adapter.last_physical_action is not None
    assert adapter.last_feasibility_report is not None

    with pytest.raises(ValueError, match="named action keys differ"):
        adapter.act(_rtn_observation())
    assert adapter.last_physical_action is None
    assert adapter.last_feasibility_report is None


@pytest.mark.parametrize("family", PHYSICAL_UNIT_LLM_FAMILIES)
def test_medium_factory_action_conversion_reaches_simulator(family):
    from environments.seeded_env import make_seeded_gymnasium_env

    env = make_seeded_gymnasium_env(
        family, difficulty="m", episode_indices=[0], device="cpu"
    )
    try:
        observation, _info = env.reset(seed=19)

        def midpoint_backend(prompt):
            coords = _payload(prompt)["action_coordinates"]
            proposed = {
                item["name"]: (item["minimum"] + item["maximum"]) / 2.0
                for item in coords
            }
            return {"action": proposed}

        adapter = PhysicalUnitLLMPolicyAdapter(
            env._safe_env, midpoint_backend, family=family
        )
        action = adapter.act(observation)
        assert action.shape == env.action_space.shape
        assert np.all(np.isfinite(action))
        expected = physical_action_to_native_action(
            adapter.last_physical_action, adapter.action_spec,
            dtype=env.action_space.dtype,
        )
        np.testing.assert_allclose(action, expected)

        next_observation, reward, terminated, truncated, _info = env._safe_env.step(action)
        assert np.all(np.isfinite(np.asarray(next_observation, dtype=np.float64)))
        assert np.isfinite(float(np.asarray(reward).reshape(-1)[0]))
        assert isinstance(bool(terminated), bool)
        assert isinstance(bool(truncated), bool)
    finally:
        env.close()


def test_blending_physical_bounds_refresh_for_each_issue_time():
    class _Blend:
        family = "blending"

        def __init__(self):
            self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
            self.mapping_act = [(0, ("tau", "feed")), (1, ("delta", "product"))]
            self.action_low = np.zeros(2)
            self.action_high = np.full(2, 50.0)
            self.MAXFLOW = 50.0
            self.t = 1
            self.availability = {"feed": 3.0, "product": 4.0}

        def _availability_value(self, category, name, period):
            return self.availability[name]

    env = _Blend()

    def backend(prompt):
        coords = _payload(prompt)["action_coordinates"]
        return {"action": {item["name"]: item["maximum"] for item in coords}}

    adapter = PhysicalUnitLLMPolicyAdapter(env, backend, family="blending")
    adapter.act(np.zeros(2, dtype=np.float32))
    assert adapter.action_spec[0].maximum == 3.0
    assert adapter.action_spec[1].maximum == 4.0
    np.testing.assert_allclose(list(adapter.last_physical_action.values()), [3.0, 4.0])

    env.availability.update(feed=7.0, product=8.0)
    adapter.act(np.zeros(2, dtype=np.float32))
    assert adapter.action_spec[0].maximum == 7.0
    assert adapter.action_spec[1].maximum == 8.0
    np.testing.assert_allclose(list(adapter.last_physical_action.values()), [7.0, 8.0])


def test_asu_observation_uses_native_flatten_order_without_hidden_state():
    class _ASU:
        family = "asu"
        products = ["LIN", "LOX"]
        forecast_horizon = 3
        row_liqprod = 1
        extreme_points_liqp = np.asarray([[1.0, 0.0, 0.0]])

        def __init__(self):
            self.action_space = gym.spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32)
            self.IV = np.asarray([500.0, 400.0])
            self.demand = np.full((2, 3), 999.0)

    env = _ASU()
    spec = [ActionCoordinate("mixture_weight[0]", "fraction", 0, 1, 0, 1)]
    adapter = PhysicalUnitLLMPolicyAdapter(env, lambda _prompt: {}, family="asu", action_spec=spec)
    observation = np.asarray([
        0.1, 0.2, 0.3,
        11, 12, 13,
        21, 22, 23,
        5, 6,
    ], dtype=np.float32)
    first = _payload(adapter.build_policy_prompt(observation))["issue_time_observation"]

    env.IV[:] = 0.0
    env.demand[:] = -123.0
    second = _payload(adapter.build_policy_prompt(observation))["issue_time_observation"]

    assert first == second
    np.testing.assert_allclose(
        list(first["visible_electricity_price_forecast"].values()), [0.1, 0.2, 0.3]
    )
    np.testing.assert_allclose(
        list(first["visible_demand_forecast"]["LOX"].values()), [21.0, 22.0, 23.0]
    )
    assert first["preexisting_inventory"] == {"LIN": 5.0, "LOX": 6.0}
    assert "demand" not in first


def test_gasu_observation_names_health_and_forecasts_without_hidden_state():
    class _Compressor:
        def __init__(self, tslm):
            self.TSLM = tslm

    class _GASU:
        family = "gasu"
        state_horizon = 2

        def __init__(self):
            self.action_space = gym.spaces.Box(0.0, 1.0, shape=(5,), dtype=np.float32)
            self.compressors = {"C1": _Compressor(2), "C2": _Compressor(4)}
            self.state_demand = np.full(2, 999.0)

    env = _GASU()
    spec = [ActionCoordinate(f"a{i}", "fraction", 0, 1, 0, 1) for i in range(5)]
    adapter = PhysicalUnitLLMPolicyAdapter(env, lambda _prompt: {}, family="gasu", action_spec=spec)
    observation = np.asarray([10, 11, 0.3, 0.4, 1, 2, 3, 4, 1, 0], dtype=np.float32)
    first = _payload(adapter.build_policy_prompt(observation))["issue_time_observation"]

    env.state_demand[:] = -123.0
    env.compressors["C1"].TSLM = 500
    second = _payload(adapter.build_policy_prompt(observation))["issue_time_observation"]

    assert first == second
    np.testing.assert_allclose(
        list(first["visible_demand_forecast"].values()), [10.0, 11.0]
    )
    np.testing.assert_allclose(
        list(first["visible_electricity_price_forecast"].values()), [0.3, 0.4]
    )
    assert first["compressor_health"]["C1"] == {
        "time_left_to_complete_maintenance_days": 1.0,
        "time_since_last_maintenance_days": 3.0,
        "can_do_maintenance": True,
    }
    assert "TSLM" not in first
