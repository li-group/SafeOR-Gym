from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from visualization import easiest_agent_rollouts as rollouts


@pytest.mark.parametrize("tuple_length", [4, 5, 6])
def test_step_api_shapes_and_reward_cost_accounting(tuple_length: int) -> None:
    observation = np.asarray([1.0], dtype=np.float32)
    environment = SimpleNamespace(reward=4.0, cost=1.0)
    if tuple_length == 6:
        result = (observation, 4.0, 1.0, False, False, {})
        expected_raw = 4.0
    elif tuple_length == 5:
        result = (observation, 3.0, False, False, {})
        expected_raw = 3.0
    else:
        result = (observation, 3.0, False, {})
        expected_raw = 3.0

    parts = rollouts._step_parts(result)
    accounting = rollouts._accounting(parts, environment)

    assert parts["api_tuple_length"] == tuple_length
    assert accounting["raw_api_return"] == expected_raw
    assert accounting["operating_reward"] == 4.0
    assert accounting["cost"] == 1.0
    assert accounting["net_return_from_components"] == 3.0
    assert accounting["accounting_within_float32_tolerance"] is True


def test_missing_reward_or_cost_is_not_silently_replaced_by_zero() -> None:
    parts = rollouts._step_parts((np.asarray([0.0]), 2.0, False, {}))
    accounting = rollouts._accounting(parts, SimpleNamespace())

    assert accounting["operating_reward"] is None
    assert accounting["cost"] is None
    assert accounting["net_return_from_components"] is None
    assert accounting["accounting_within_float32_tolerance"] is None


class _SmallEnvironment:
    T = 2

    def __init__(self) -> None:
        self.t = 0
        self.reward = 0.0
        self.cost = 0.0
        self.env_spec_log = {"operating": 0.0}
        self.pens_step = {"penalty": 0.0}
        self.state = {"t": 0, "demand": [2.0, 3.0]}
        self.action_space = SimpleNamespace(
            low=np.asarray([-1.0]),
            high=np.asarray([1.0]),
            shape=(1,),
            dtype=np.dtype(np.float32),
        )

    def reset(self, *, seed: int):
        self.seed = seed
        self.t = 0
        self.state = {"t": 0, "demand": [2.0, 3.0]}
        return np.asarray([0.0], dtype=np.float32), {"reset_marker": "copied"}

    def step(self, action):
        assert np.array_equal(action, np.asarray([0.25], dtype=np.float32))
        self.t += 1
        self.state = {"t": self.t, "demand": [2.0 + self.t, 3.0 + self.t]}
        self.reward = 2.5
        self.cost = 0.5
        self.env_spec_log["operating"] += self.reward
        self.pens_step["penalty"] = self.cost
        return (
            np.asarray([self.t], dtype=np.float32),
            self.reward - self.cost,
            self.t == self.T,
            False,
            {"cost": self.cost},
        )


class _FixedAgent:
    def act(self, observation):
        return np.asarray([0.25], dtype=np.float32)


def test_manual_rollout_captures_three_contexts_metrics_and_log_deltas() -> None:
    environment = _SmallEnvironment()
    trace = rollouts._run_manual_rollout(
        environment,
        lambda _env: _FixedAgent(),
        "test",
        "random",
        reset_seed=17,
        periods=2,
    )

    assert trace["status"] == "completed"
    assert [state["step_index"] for state in trace["states"]] == [0, 1, 2]
    assert len(trace["transitions"]) == 2
    first = trace["transitions"][0]
    assert first["incoming_context"]["physical_state"]["t"] == 0
    assert first["outgoing_context"]["physical_state"]["t"] == 1
    assert first["operating_reward"] == 2.5
    assert first["cost"] == 0.5
    assert first["net_return_from_components"] == 2.0
    assert first["decomposition"]["env_spec_log"]["delta"] == {"operating": 2.5}
    assert first["decomposition"]["pens_step"]["delta"] == {"penalty": 0.5}
    assert trace["audit_only"]["namespace_path"] == "audit_only.privileged_series"
    assert trace["audit_only"]["policy_input"] is False
    assert environment.seed == 17


def test_network_renderer_projection_uses_current_demand_and_future_slots() -> None:
    physical = {
        "inventory": {"raw": 8.0},
        "demand": {"product": [2.0, 5.0, 9.0]},
        "forecast": {"product": [2.0, 5.0, 9.0]},
        "pending_outputs": np.asarray([[1.0, 2.0], [3.0, 4.0]]),
    }
    record = {"step_index": 1, "physical_state": physical}
    environment = SimpleNamespace(max_tau=2, pending_resources=["raw", "intermediate"])

    projected = rollouts._renderer_state_projection("rtn", record, environment)

    assert projected["t"] == 1
    assert projected["demand"] == {"product": 2.0}
    assert projected["forecast"] == {"product": 2.0}
    assert projected["visible_demand_window"] == {"product": [2.0, 5.0, 9.0]}
    assert projected["pending"] == {
        "raw @ t+1": 1.0,
        "intermediate @ t+1": 2.0,
        "raw @ t+2": 3.0,
        "intermediate @ t+2": 4.0,
    }
    assert physical["demand"]["product"] == [2.0, 5.0, 9.0]


def test_flat_network_projection_decodes_captured_observation_not_live_terminal_state() -> None:
    captured_observation = np.asarray(
        [9.0, 8.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 10.0, 11.0, 12.0]
    )
    environment = SimpleNamespace(
        resources=["raw", "intermediate"],
        pending_resources=["raw", "intermediate"],
        products=["product"],
        exogenous_series_layout={"utility_prices": ["power"]},
        T=3,
        forecast_horizon=3,
        max_tau=2,
        state={"inventory": {"raw": 999.0}},
    )
    record = {
        "step_index": 0,
        "physical_state_source": "observation_fallback",
        "physical_state": captured_observation.copy(),
        "observation": captured_observation.copy(),
    }

    projected = rollouts._renderer_state_projection("rtn", record, environment)

    assert projected["renderer_projection_source"] == "decoded_captured_flat_policy_observation"
    assert projected["inventory"] == {"raw": 9.0, "intermediate": 8.0}
    assert projected["pending"] == {
        "raw @ t+1": 1.0,
        "intermediate @ t+1": 2.0,
        "raw @ t+2": 3.0,
        "intermediate @ t+2": 4.0,
    }
    assert projected["demand"] == {"product": 5.0}
    assert projected["visible_demand_window"] == {"product": [5.0, 6.0, 7.0]}
    assert projected["utility_prices"] == {"power": 10.0}
    assert projected["inventory"]["raw"] != environment.state["inventory"]["raw"]


def test_gasu_renderer_projection_uses_current_demand_and_price() -> None:
    projected = rollouts._renderer_state_projection(
        "gasu",
        {
            "step_index": 2,
            "physical_state": {
                "demand": np.asarray([4.0, 6.0, 8.0]),
                "electricity_price": np.asarray([11.0, 12.0, 13.0]),
            },
        },
        SimpleNamespace(),
    )

    assert projected["t"] == 2
    assert projected["demand"] == 4.0
    assert projected["electricity_price"] == 11.0
    assert projected["visible_demand_window"].tolist() == [4.0, 6.0, 8.0]


def test_blending_capture_records_final_transition_action_without_extra_step() -> None:
    class _BlendingLikeEnvironment:
        def compute_reward_sold_bought(self, action):
            return 0.0

        def step(self, _raw_action):
            final_action = {"blend_demand": {"blend": {"product": 3.0}}}
            self.compute_reward_sold_bought(final_action)
            return (np.asarray([1.0]), 0.0, False, False, {})

    environment = _BlendingLikeEnvironment()
    result, capture = rollouts._step_with_applied_action_capture(
        environment, np.asarray([0.0]), "blending"
    )

    assert len(result) == 5
    assert capture is not None
    assert capture["exact_transition_capture"] is True
    assert capture["value"] == {"blend_demand": {"blend": {"product": 3.0}}}
    assert "compute_reward_sold_bought" not in environment.__dict__


def test_unit_commitment_capture_names_repaired_physical_dispatch_fields() -> None:
    class _UnitCommitmentLikeEnvironment:
        def _repair_action(self, on_off, power, angle):
            return (
                np.asarray([1.0]),
                np.asarray([1.0]),
                np.asarray([0.0]),
                np.asarray([42.0]),
                np.asarray([5.0]),
            )

        def step(self, _action):
            repaired = self._repair_action(
                np.asarray([1.0]), np.asarray([40.0]), np.asarray([0.1])
            )
            return (np.asarray([1.0]), 0.0, False, False, {"repaired": repaired})

    result, capture = rollouts._step_with_applied_action_capture(
        _UnitCommitmentLikeEnvironment(), np.asarray([0.0]), "unit_commitment"
    )

    assert len(result) == 5
    assert capture is not None
    assert capture["value"]["p"].tolist() == [42.0]
    assert capture["value"]["power"].tolist() == [42.0]
    assert capture["value"]["flow"].tolist() == [5.0]


def test_stn_action_preview_uses_native_task_equipment_matrix() -> None:
    class _STNLikeEnvironment:
        num_tasks = 2
        equipments = ["E1", "E2"]
        min_batch = np.zeros((2, 2))
        max_batch = np.ones((2, 2))
        mapping_act = []
        inventory = np.asarray([1.0, 1.0])

        def sanitize_action(self, action):
            self.sanitizer_input = np.asarray(action).copy()
            assert self.sanitizer_input.shape == (2, 2)
            return self.sanitizer_input

    environment = _STNLikeEnvironment()
    physical, _source, _scaling = rollouts._preview_physical_action(
        "stn", environment, np.asarray([0.1, 0.2, 0.3, 0.4]), SimpleNamespace()
    )

    assert physical.tolist() == [[0.1, 0.2], [0.3, 0.4]]


def test_energy_renderer_metadata_is_passed_only_to_energy_families() -> None:
    environment = SimpleNamespace()

    for family in (
        "gtep",
        "grid_storage",
        "unit_commitment",
        "rtn",
        "stn",
        "supply_chain",
    ):
        assert rollouts._render_plot_kwargs(family, environment) == {"env": environment}
    assert rollouts._render_plot_kwargs("gasu", environment) == {}


def test_gtep_capacity_plot_data_uses_native_generator_capacity_metadata() -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    from visualization import plot_environment
    from visualization import energy

    environment = SimpleNamespace(gencap={"G": 3.0})
    data = {
        "states": [
            {"t": 0, "num_gen": {("G", "R"): 2}},
            {"t": 1, "num_gen": {("G", "R"): 3}},
        ],
        "actions": [],
        "times": [0, 1],
    }
    records = energy._coerce_records(data, env=environment)

    capacities = energy._generation_capacities(records, ["G"], ["R"])

    assert capacities.tolist() == [[6.0], [9.0]]
    figure, axis = plot_environment(
        "gtep", data, **rollouts._render_plot_kwargs("gtep", environment)
    )
    try:
        capacity_line = next(
            line for line in axis.lines if line.get_label().startswith("Generation capacity")
        )
        assert capacity_line.get_xdata().tolist() == [0.0, 1.0]
        assert capacity_line.get_ydata().tolist() == [6.0, 9.0]
    finally:
        plt.close(figure)


@pytest.mark.parametrize("family", ["rtn", "stn"])
def test_process_network_renderer_plots_recorded_initial_inventory_and_demand(family: str) -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    from visualization import plot_environment

    environment = SimpleNamespace(
        t=3,
        resources=["raw"],
        pending_resources=["raw"],
        products=["product"],
        max_tau=1,
        inventory={"raw": 999.0},
        inventory_history={"raw": [101.0, 102.0, 999.0]},
        demand={"product": [99.0, 99.0, 99.0]},
    )
    data = {
        "states": [
            {"t": 0, "inventory": {"raw": 8.0}, "pending": {}, "demand": {"product": 0.987}, "forecast": {"product": 0.987}},
            {"t": 1, "inventory": {"raw": 7.0}, "pending": {}, "demand": {"product": 1.1}, "forecast": {"product": 1.1}},
        ],
        "actions": [],
        "rewards": [1.0],
        "costs": [0.0],
        "times": [0, 1],
    }

    figure, axes = plot_environment(
        family, data, **rollouts._render_plot_kwargs(family, environment)
    )
    try:
        inventory_line = next(
            line for line in axes["inventory"].lines if line.get_label() == "raw"
        )
        demand_line = next(
            line for line in axes["demand"].lines if line.get_label() == "demand: product"
        )
        assert inventory_line.get_xdata()[0] == pytest.approx(0.0)
        assert inventory_line.get_ydata()[0] == pytest.approx(8.0)
        assert demand_line.get_xdata()[0] == pytest.approx(0.0)
        assert demand_line.get_ydata()[0] == pytest.approx(0.987)
    finally:
        plt.close(figure)


def test_supply_chain_renderer_uses_recorded_initial_inventory_and_forecast() -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    from visualization import plot_environment

    environment = SimpleNamespace(
        t=3,
        main_nodes=["M"],
        inventory={"M": 999.0},
        I=np.asarray([[101.0], [102.0], [999.0]]),
        demand={"route": [50.0, 50.0, 50.0]},
        Dd={"route": [60.0, 60.0, 60.0]},
        j_out={},
    )
    data = {
        "states": [
            {"t": 0, "on_hand_inventory": {"M": 8.0}, "demand_window": {"route": [0.987, 1.1]}},
            {"t": 1, "on_hand_inventory": {"M": 7.0}, "demand_window": {"route": [1.1, 1.2]}},
        ],
        "actions": [],
        "rewards": [1.0],
        "costs": [0.0],
        "times": [0, 1],
    }

    figure, axes = plot_environment(
        "supply_chain", data, **rollouts._render_plot_kwargs("supply_chain", environment)
    )
    try:
        inventory_line = next(iter(axes["inventory"].lines))
        forecast_line = next(
            line for line in axes["demand"].lines if line.get_label().startswith("forecast:")
        )
        assert inventory_line.get_xdata()[0] == pytest.approx(0.0)
        assert inventory_line.get_ydata()[0] == pytest.approx(8.0)
        assert forecast_line.get_xdata()[0] == pytest.approx(0.0)
        assert forecast_line.get_ydata()[0] == pytest.approx(0.987)
    finally:
        plt.close(figure)


def test_gasu_summary_keeps_terminal_no_action_supply_as_nan_gap() -> None:
    import matplotlib.pyplot as plt

    from visualization.process import plot_gasu

    environment = SimpleNamespace(
        compressors={"C1": SimpleNamespace(capacity=10.0)},
        max_purchase_quantity=10.0,
    )
    states = [
        {"demand": [4.0], "electricity_price": [2.0], "TLCM": [1.0], "TSLM": [1.0], "CDM": [1.0]}
        for _ in range(4)
    ]
    actions = [
        {
            "maintenance_action": [0.0],
            "production_rate": [0.5],
            "external_purchase": [0.2],
        }
        for _ in range(3)
    ]

    figure, axes = plot_gasu({"env": environment, "states": states, "actions": actions})
    try:
        total_supply = next(line for line in axes[0].lines if line.get_label() == "Total supply")
        assert total_supply.get_ydata()[:3].tolist() == [7.0, 7.0, 7.0]
        assert np.isnan(total_supply.get_ydata()[3])
    finally:
        plt.close(figure)


def test_grid_capture_separates_sanitized_shed_from_public_demand_capped_action() -> None:
    class _GridLikeEnvironment:
        G = 1
        N = 1
        t = 0
        demand_forecast = np.asarray([[1.46315, 1.8]], dtype=np.float32)

        def sanitize_action(self, _action):
            return np.asarray([1.0, 0.0, 0.0, 2.1286], dtype=np.float32), 0.0

        def step(self, action):
            self.sanitize_action(action)
            self.t += 1
            return np.asarray([0.0]), 0.0, False, False, {}

    _result, capture = rollouts._step_with_applied_action_capture(
        _GridLikeEnvironment(), np.zeros(4, dtype=np.float32), "grid_storage"
    )

    assert capture is not None
    applied = capture["value"]
    assert applied["shed_requested"].tolist() == pytest.approx([2.1286])
    assert applied["public_demand_cap"].tolist() == pytest.approx([1.46315])
    assert applied["shed"].tolist() == pytest.approx([1.46315])
    assert applied["sanitized_physical_vector"][3] == pytest.approx(2.1286)
    assert applied["physical_vector"][3] == pytest.approx(1.46315)


def test_grid_report_note_flags_negative_soc_with_zero_cost_without_claiming_validity() -> None:
    notes = rollouts._interpretation_notes(
        "grid_storage",
        {
            "transitions": [{"step_index": 1, "cost": 0.0}],
            "states": [
                {"physical_state": {"soc": {"1": 0.45}}},
                {"physical_state": {"soc": {"1": -0.1}}},
                {"physical_state": {"soc": {"1": -0.1657}}},
            ],
        },
    )

    assert len(notes) == 1
    assert "state t=2" in notes[0]
    assert "reported cost=0" in notes[0]
    assert "not evidence of feasibility" in notes[0]


def test_asu_plot_caption_marks_terminal_forecast_unexecuted() -> None:
    environment = SimpleNamespace()

    assert "t=3..5" in rollouts._render_plot_kwargs("asu", environment)["title"]
    terminal_title = rollouts._render_plot_kwargs("asu", environment, step_index=3)["title"]
    assert "t=3..5" in terminal_title
    assert "unexecuted" in terminal_title


def test_assessment_verifies_snapshot_horizon_provenance_not_native_model_match() -> None:
    transitions = []
    for step_index, horizon in enumerate((3, 2, 1)):
        transitions.append(
            {
                "step_index": step_index,
                "transition_completed": True,
                "agent_action_shape": [2],
                "solver_report": {
                    "termination_condition_text": "optimal",
                    "forecast_snapshot": {"horizon": horizon},
                    "forecast_provenance": {
                        "uses_forecasts": True,
                        "uses_actual_future_timeseries": False,
                        "forecast_information_source": "public_forecast_window",
                    },
                },
            }
        )
    environment = SimpleNamespace(
        T=3,
        action_space=SimpleNamespace(shape=(2,)),
    )
    agent = SimpleNamespace(uses_forecasts=True)

    assessment = rollouts._optimization_assessment(
        "optimization", agent, environment, [], transitions, 3
    )

    assert assessment["bounded_snapshot_horizons_match"] is True
    assert assessment["public_forecast_only_provenance_verified"] is True
    assert assessment["bounded_forecast_model_solver_optimal"] is True
    assert assessment["numerical_native_model_match_verified"] is False


def test_manifest_lists_each_zero_based_state_figure(tmp_path) -> None:
    trace = {
        "states": [{"step_index": index} for index in range(4)],
        "interpretation_notes": ["test note"],
        "rendering": {
            "states": [
                {"time": index, "status": "saved"} for index in range(4)
            ]
        },
        "summary": {},
    }

    entry = rollouts._manifest_entry("rtn", "random", "completed", tmp_path, trace, "abc")

    assert entry["artifacts"]["state_figures"] == [
        {
            "path": f"data/rtn/random/states/state_{index:02d}.png",
            "time": index,
            "status": "saved",
        }
        for index in range(4)
    ]
    assert entry["interpretation_notes"] == ["test note"]
