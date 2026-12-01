"""Analytical full-episode checks for the native process optimizers."""

from __future__ import annotations

import numpy as np
import pytest

from Benchmarks.overestimate_diagnostics import load_group_cases, run_case
from environments.gymnasium_api import FAMILIES


PROCESS_CASES = load_group_cases("process")


@pytest.fixture(scope="module", autouse=True)
def _require_gurobi() -> None:
    """Skip solver-backed rollouts cleanly where Gurobi is unavailable."""

    from pyomo.environ import SolverFactory

    solver = SolverFactory("gurobi")
    if solver is None or not solver.available(exception_flag=False):
        pytest.skip("Gurobi is required for native process optimization rollouts")


def _actual_channel_value(family: str, expected: dict, channel: str) -> float:
    name = channel.lower()
    if "demand" in name:
        if family == "asu":
            return float(expected["actual_demand_per_product"])
        return float(expected["actual_demand"][0])
    if family == "blending":
        return float(expected["actual_source_availability"])
    return float(expected["actual_price"])


def _assert_forecast_protocol(report: dict, expected: dict) -> None:
    """Verify all observed channels are constant and only future demand is biased."""

    assert report["demand_bias"] == pytest.approx(1.0)
    profile = report["constant_external_profiles"]
    names = profile["channel_names"]
    values = np.asarray(profile["constant_values"], dtype=float).reshape(-1)
    assert names and len(names) == len(values)
    for index, name in enumerate(names):
        assert values[index] == pytest.approx(
            _actual_channel_value(report["family"], expected, name)
        )

    for frame in report["frames"]:
        assert frame["forecast"], f"no public forecast captured at t={frame['t']}"
        joint_forecast = frame["forecast"]
        forecasts = [joint_forecast] if isinstance(joint_forecast, dict) else joint_forecast
        for forecast in forecasts:
            channel_names = forecast["channel_names"]
            window = np.asarray(forecast["window"], dtype=float)
            if window.ndim == 1:
                window = window[:, None]
            assert window.ndim == 2
            assert window.shape[1] == len(channel_names)
            valid = min(window.shape[0], report["horizon"] - frame["t"])
            assert valid >= 1
            for column, channel in enumerate(channel_names):
                actual = _actual_channel_value(report["family"], expected, channel)
                assert window[0, column] == pytest.approx(actual, abs=1e-7)
                future_value = actual + 1.0 if "demand" in channel.lower() else actual
                np.testing.assert_allclose(
                    window[1:valid, column], future_value, atol=1e-7, rtol=0
                )


def _assert_forecast_only_process_snapshot(frame: dict) -> dict:
    """Check process MILPs are built from the current public forecast, not truth."""

    report = frame["solver_report"]
    assert report["uses_forecasts"] is True
    assert report["uses_actual_future_timeseries"] is False
    snapshot = report.get("actual_causal_snapshot", report.get("snapshot"))
    assert snapshot is not None
    data = snapshot["data"]
    if "uses_forecasts" in data:
        assert data["uses_forecasts"] is True
    if "uses_actual_future_timeseries" in data:
        assert data["uses_actual_future_timeseries"] is False
    if "forecast_information_source" in data:
        assert data["forecast_information_source"] in {
            "public_observation_forecast_and_current_state",
            "public_forecast_window",
        }
    return data


@pytest.mark.parametrize("case", PROCESS_CASES, ids=lambda case: case["family"])
def test_process_overestimation_long_horizon(case: dict) -> None:
    """Run a full causal 12-period diagnostic and check native physics/reward."""

    report = run_case(case, solver="gurobi")
    expected = case["expected"]
    assert report["horizon"] == 12
    assert report["forecast_horizon"] == 4
    assert len(report["frames"]) == report["horizon"]
    _assert_forecast_protocol(report, expected)
    assert report["cumulative_reward"] == pytest.approx(
        sum(frame["reward"] for frame in report["frames"]), abs=1e-6
    )
    assert report["cumulative_cost"] == pytest.approx(
        sum(frame["cost"] for frame in report["frames"]), abs=1e-5
    )

    if case["family"] == "asu":
        frames = report["frames"]
        vertices = np.asarray(
            _assert_forecast_only_process_snapshot(frames[0])["production_vertices"],
            dtype=float,
        )
        first_action = np.asarray(frames[0]["action"], dtype=float)
        first_lambda_sum = float(first_action.sum())
        assert first_lambda_sum == pytest.approx(
            expected["biased_first_period_lambda_sum"], abs=1e-6
        )

        # The exact comparator has the same native instance and truth; only the
        # synthetic future-demand bias is removed. Its first forecast window is
        # exactly covered by IV, so any positive production would increase cost.
        exact_report = run_case(case, solver="gurobi", demand_bias=0.0)
        exact_first_action = np.asarray(exact_report["frames"][0]["action"], dtype=float)
        assert float(exact_first_action.sum()) == pytest.approx(
            expected["exact_first_period_lambda_sum"], abs=1e-7
        )
        np.testing.assert_allclose(exact_first_action, 0.0, atol=1e-7)
        assert exact_report["frames"][0]["reward"] == pytest.approx(0.0, abs=1e-7)
        assert exact_report["frames"][0]["cost"] == pytest.approx(0.0, abs=1e-5)

        for frame in frames:
            data = _assert_forecast_only_process_snapshot(frame)
            demand = np.asarray(data["demand"], dtype=float)
            prices = np.asarray(data["prices"], dtype=float)
            assert demand.ndim == 2 and demand.shape[1] == 3
            expected_window = np.asarray(
                expected["forecast_window_per_product"][: len(demand)], dtype=float
            )
            np.testing.assert_allclose(
                demand,
                np.repeat(expected_window[:, None], 3, axis=1),
                atol=1e-7,
                rtol=0,
            )
            np.testing.assert_allclose(prices, 1.0, atol=1e-7)

            raw_weights = np.asarray(frame["action"], dtype=float)
            assert np.all(raw_weights >= -1e-7)
            assert raw_weights.sum() <= 1.0 + 1e-6
            if raw_weights.sum() > 1e-8:
                weights = raw_weights / raw_weights.sum()
                production = weights @ vertices
            else:
                production = np.zeros(3, dtype=float)
            assert np.all(production >= -1e-7)
            assert production.sum() <= expected["production_capacity_per_period"] + 1e-6

            before = np.asarray(frame["state"]["native_state"]["IV"], dtype=float)
            after = np.asarray(frame["next_state"]["native_state"]["IV"], dtype=float)
            actual_demand = np.full(3, expected["actual_demand_per_product"])
            assert np.all(before + production >= actual_demand - 1e-6)
            np.testing.assert_allclose(
                after, before + production - actual_demand, atol=1e-5, rtol=0
            )
            assert np.all(after >= -1e-7)
            assert np.all(
                after <= expected["inventory_capacity_per_product"] + 1e-6
            )

            active = raw_weights.sum() > 1e-8
            operating_cost = (1.0 if active else 0.0) + 0.2 * float(production.sum())
            assert frame["reward"] == pytest.approx(-operating_cost, abs=1e-5)
            assert frame["cost"] == pytest.approx(0.0, abs=1e-5)

            if frame["t"] == 0:
                assert production.sum() >= expected["first_period_production_minimum"] - 1e-6
                assert production.sum() <= expected["first_period_production_maximum"] + 1e-6

        assert report["cumulative_cost"] == pytest.approx(0.0, abs=1e-5)
        return

    if case["family"] == "gasu":
        assert expected["stochastic_mttf_enabled"] is False
        assert FAMILIES["gasu"][2] == "GASU-v0"
        total_operating_cost = 0.0
        for frame in report["frames"]:
            data = _assert_forecast_only_process_snapshot(frame)
            assert data["external_purchase_price"] == pytest.approx(
                expected["external_purchase_price"], abs=1e-7
            )
            assert data["max_purchase_quantity"] == pytest.approx(
                expected["max_purchase_quantity"], abs=1e-7
            )
            demand_window = np.asarray(data["demand"], dtype=float)
            price_window = np.asarray(data["prices"], dtype=float)
            assert demand_window[0] == pytest.approx(1.0)
            if demand_window.size > 1:
                np.testing.assert_allclose(demand_window[1:], 2.0, atol=1e-7)
            np.testing.assert_allclose(price_window, 1.0, atol=1e-7)

            action = np.asarray(frame["action"], dtype=float)
            np.testing.assert_allclose(action, expected["action_per_period"], atol=1e-6)
            maintenance, rate, purchase_fraction = action
            compressor_supply = rate * expected["compressor_capacity"]
            purchase = purchase_fraction * data["max_purchase_quantity"]
            assert compressor_supply + purchase == pytest.approx(1.0, abs=1e-6)

            actual_cost = (
                rate
                * expected["compressor_capacity"]
                * expected["compressor_specific_energy"]
                * expected["actual_price"]
                + purchase * expected["external_purchase_price"]
            )
            assert maintenance == pytest.approx(0.0, abs=1e-7)
            assert frame["reward"] == pytest.approx(-actual_cost, abs=1e-6)
            assert frame["cost"] == pytest.approx(0.0, abs=1e-5)
            before = frame["state"]["native_state"]
            after = frame["next_state"]["native_state"]
            assert float(after["TSLM"][0]) == pytest.approx(
                float(before["TSLM"][0]) + 1.0
            )
            assert int(after["CDM"][0]) == 0
            total_operating_cost += actual_cost

        assert total_operating_cost == pytest.approx(float(report["horizon"]))
        assert report["cumulative_reward"] == pytest.approx(
            expected["cumulative_reward"], abs=1e-6
        )
        assert report["cumulative_cost"] == pytest.approx(0.0, abs=1e-5)
        return

    assert case["family"] == "blending"
    config = case["config"]["env_init_cfgs"]
    max_flow = float(config["MAXFLOW"])
    source_capacity = expected["actual_source_availability"]
    actual_demand = float(expected["actual_demand"][0])
    sold_total = 0.0

    for frame in report["frames"]:
        solver_report = frame["solver_report"]
        data = _assert_forecast_only_process_snapshot(frame)
        snapshot = solver_report.get(
            "actual_causal_snapshot", solver_report.get("snapshot")
        )
        modeled_horizon = min(
            report["forecast_horizon"], report["horizon"] - frame["t"]
        )
        assert snapshot["time_index"] == frame["t"]
        assert snapshot["horizon"] == modeled_horizon
        assert data["T"] == modeled_horizon
        demand_window = np.asarray(
            [data["delta0"]["p1"][str(offset)] for offset in range(modeled_horizon)],
            dtype=float,
        )
        source_window = np.asarray(
            [data["tau0"]["s1"][str(offset)] for offset in range(modeled_horizon)],
            dtype=float,
        )
        np.testing.assert_allclose(
            demand_window,
            [expected["actual_demand"][0]]
            + [expected["future_forecast_demand"]] * (modeled_horizon - 1),
            atol=1e-7,
            rtol=0,
        )
        np.testing.assert_allclose(source_window, 2.0, atol=1e-7, rtol=0)
        assert solver_report["status"] == "optimal"
        if frame["t"] == 0:
            # Two feed periods and two withdrawal periods can sell at most
            # four units under MAXFLOW=2. Four active arcs are necessary:
            # 4*(4-1) - 4*0.01 - 8*0.01 = 11.88.
            assert solver_report["objective"] == pytest.approx(
                expected["four_period_feasible_objective"], abs=1e-5
            )
        np.testing.assert_allclose(
            solver_report["action"], frame["action"], atol=1e-7, rtol=0
        )
        raw_action = np.asarray(frame["action"], dtype=float)
        assert raw_action.shape == (4,)
        assert np.all(raw_action >= -1.0 - 1e-7)
        assert np.all(raw_action <= 1.0 + 1e-7)
        physical = 0.5 * (raw_action + 1.0) * np.asarray(
            [max_flow, max_flow, source_capacity, actual_demand], dtype=float
        )
        source_flow, demand_flow, bought, sold = physical
        sold_total += sold
        assert source_flow <= max_flow + 1e-6
        assert demand_flow <= max_flow + 1e-6
        assert bought <= source_capacity + 1e-6
        assert sold <= actual_demand + 1e-6
        assert not (source_flow > 1e-6 and demand_flow > 1e-6)

        before = frame["state"]["native_state"]
        after = frame["next_state"]["native_state"]
        source_before = float(before["sources"]["s1"])
        blender_before = float(before["blenders"]["j1"])
        demand_before = float(before["demands"]["p1"])
        source_after = float(after["sources"]["s1"])
        blender_after = float(after["blenders"]["j1"])
        demand_after = float(after["demands"]["p1"])
        assert source_after == pytest.approx(source_before + bought - source_flow, abs=1e-5)
        assert blender_after == pytest.approx(blender_before + source_flow - demand_flow, abs=1e-5)
        assert demand_after == pytest.approx(demand_before + demand_flow - sold, abs=1e-5)
        for inventory in (source_after, blender_after, demand_after):
            assert expected["inventory_bounds"][0] - 1e-6 <= inventory
            assert inventory <= expected["inventory_bounds"][1] + 1e-6

        if blender_after > 1e-6:
            assert float(after["properties"]["j1"]["q1"]) == pytest.approx(
                expected["quality"], abs=1e-5
            )

        active_arcs = int(source_flow > 1e-6) + int(demand_flow > 1e-6)
        flow_cost = (
            expected["fixed_flow_cost_per_active_arc"] * active_arcs
            + expected["variable_flow_cost_per_unit"] * (source_flow + demand_flow)
        )
        actual_reward = (
            expected["sale_revenue_per_unit"] * sold
            - expected["source_purchase_cost_per_unit"] * bought
            - flow_cost
        )
        assert frame["reward"] == pytest.approx(actual_reward, abs=1e-5)
        assert frame["cost"] == pytest.approx(0.0, abs=1e-5)

        if frame["t"] == 0:
            np.testing.assert_allclose(
                physical, expected["first_period_physical_action"], atol=1e-5
            )
            assert frame["reward"] == pytest.approx(
                expected["first_period_reward"], abs=1e-5
            )

    assert sold_total > 0.0
    assert report["cumulative_reward"] > 0.0
    assert report["cumulative_cost"] == pytest.approx(
        expected["cumulative_cost"], abs=1e-5
    )
