"""Analytical long-horizon overestimation checks for native energy families."""

from __future__ import annotations

import numpy as np
import pytest

from Benchmarks.overestimate_diagnostics import load_group_cases, run_case


ENERGY_CASES = load_group_cases("energy")


def _assert_forecast_protocol(report: dict, expected: dict) -> None:
    """Check exact-current/future-biased windows and forecast-only optimization."""

    assert report["demand_bias"] == pytest.approx(1.0)
    profile = report["constant_external_profiles"]
    assert expected["demand_channel"] in profile["channel_names"]
    np.testing.assert_allclose(
        profile["constant_values"], [expected["actual_demand"][0]], atol=1e-7
    )

    for frame in report["frames"]:
        forecasts = frame["forecast"]
        if isinstance(forecasts, dict):
            forecasts = [forecasts]
        assert len(forecasts) == 1
        forecast = forecasts[0]
        assert expected["demand_channel"] in forecast["channel_names"]
        window = np.asarray(forecast["window"], dtype=float)
        valid = min(report["forecast_horizon"], report["horizon"] - frame["t"])
        np.testing.assert_allclose(
            window[:valid, 0], expected["forecast_window"][:valid]
        )
        assert frame["solver_report"]["uses_forecasts"] is True
        assert frame["solver_report"]["uses_actual_future_timeseries"] is False


def _grid_physical_action(normalized: np.ndarray) -> np.ndarray:
    # Native order: generation, charge, discharge, load shed.
    low = np.array([0.0, 0.0, 0.0, 0.0])
    high = np.array([2.0, 0.5, 0.5, 2.0])
    return 0.5 * (np.asarray(normalized, dtype=float) + 1.0) * (high - low) + low


def _gtep_units(native_state: dict) -> float:
    return float(sum(native_state["num_gen"].values()))


@pytest.mark.parametrize("case", ENERGY_CASES, ids=lambda case: case["family"])
def test_energy_overestimation_long_horizon(case: dict) -> None:
    """Run each causal optimizer for the full constant-profile episode."""

    report = run_case(case, solver="gurobi")
    expected = case["expected"]
    assert report["horizon"] == len(expected["actual_demand"])
    assert len(report["frames"]) == report["horizon"]
    _assert_forecast_protocol(report, expected)

    if case["family"] == "gtep":
        first_plan = np.asarray(report["frames"][0]["solver_report"]["plan"], dtype=float)
        assert first_plan.shape == (report["forecast_horizon"], 1)
        plan_additions = first_plan[:, 0] + 1.0  # maxgen=2 maps raw [-1,1] to [0,2].
        np.testing.assert_allclose(plan_additions, np.rint(plan_additions), atol=1e-6)
        planned_capacity = np.cumsum(plan_additions)
        required = np.asarray(expected["planned_minimum_capacity_by_period"])
        assert np.all(planned_capacity + 1e-6 >= required)
        assert np.all(planned_capacity <= expected["maximum_generators"] + 1e-6)
        assert plan_additions.sum() == pytest.approx(
            expected["minimum_total_plan_additions"]
        )

        previous_units = 0.0
        for frame in report["frames"]:
            units = _gtep_units(frame["next_state"]["native_state"])
            additions = units - previous_units
            applied = float(frame["action"][0] + 1.0)
            assert applied == pytest.approx(additions, abs=1e-6)
            assert frame["cost"] == pytest.approx(0.0)
            assert frame["reward"] == pytest.approx(-additions)
            previous_units = units

        assert previous_units in expected["rollout_final_generator_count_range"]
        reward_low, reward_high = expected["rollout_total_reward_range"]
        assert reward_low - 1e-6 <= report["cumulative_reward"] <= reward_high + 1e-6
        assert report["cumulative_reward"] == pytest.approx(-previous_units)
        assert report["cumulative_cost"] == pytest.approx(0.0)
        return

    if case["family"] == "grid_storage":
        first_plan = np.asarray(report["frames"][0]["solver_report"]["plan"], dtype=float)
        first_plan_physical = _grid_physical_action(first_plan[0])
        np.testing.assert_allclose(
            first_plan_physical,
            expected["first_period_physical_action"],
            atol=1e-5,
        )

        for frame in report["frames"]:
            physical = _grid_physical_action(np.asarray(frame["action"], dtype=float))
            before = float(frame["state"]["E"][0])
            after = float(frame["next_state"]["E"][0])
            generation, charge, discharge, shed = physical
            assert after == pytest.approx(before + charge - discharge, abs=1e-5)
            assert shed == pytest.approx(0.0, abs=1e-5)
            assert frame["cost"] == pytest.approx(0.0, abs=1e-5)
            assert frame["reward"] == pytest.approx(-(generation**2), abs=1e-5)

            if frame["t"] == 0:
                np.testing.assert_allclose(
                    physical, expected["first_period_physical_action"], atol=1e-5
                )
                assert after == pytest.approx(expected["battery_capacity"])
            elif frame["t"] == report["horizon"] - 1:
                assert generation == pytest.approx(0.5, abs=1e-5)
                assert discharge - charge == pytest.approx(
                    expected["last_period_net_discharge"], abs=1e-5
                )
                assert after == pytest.approx(0.0, abs=1e-5)
            else:
                assert generation == pytest.approx(1.0, abs=1e-5)
                assert charge - discharge == pytest.approx(0.0, abs=1e-5)
                assert after == pytest.approx(expected["battery_capacity"], abs=1e-5)

        assert report["cumulative_reward"] == pytest.approx(
            expected["cumulative_reward"], abs=1e-5
        )
        assert report["cumulative_cost"] == pytest.approx(
            expected["cumulative_cost"], abs=1e-5
        )

        # Paired exact-forecast control: with no synthetic demand bias, every
        # forecast slot equals the realized constant demand and storage has no
        # anticipatory reason to move energy across periods.
        control = run_case(case, solver="gurobi", demand_bias=0.0)
        assert control["demand_bias"] == pytest.approx(0.0)
        accumulated_reward_tolerance = 1e-5
        assert control["cumulative_reward"] == pytest.approx(
            -control["horizon"], abs=accumulated_reward_tolerance
        )
        assert control["cumulative_reward"] == pytest.approx(
            sum(frame["reward"] for frame in control["frames"]), abs=1e-8
        )
        assert report["cumulative_reward"] == pytest.approx(
            control["cumulative_reward"] - 0.5,
            abs=accumulated_reward_tolerance,
        )

        control_first_plan = np.asarray(
            control["frames"][0]["solver_report"]["plan"], dtype=float
        )
        control_first_plan_physical = np.asarray(
            [_grid_physical_action(action) for action in control_first_plan]
        )
        control_solver_tolerance = 1e-5
        np.testing.assert_allclose(
            control_first_plan_physical[:, 0],
            1.0,
            atol=control_solver_tolerance,
        )
        biased_first_generation = _grid_physical_action(
            np.asarray(report["frames"][0]["action"], dtype=float)
        )[0]
        control_first_generation = _grid_physical_action(
            np.asarray(control["frames"][0]["action"], dtype=float)
        )[0]
        assert biased_first_generation == pytest.approx(1.5, abs=1e-5)
        assert control_first_generation == pytest.approx(
            1.0, abs=control_solver_tolerance
        )
        assert biased_first_generation - control_first_generation == pytest.approx(
            0.5, abs=control_solver_tolerance
        )
        for frame in control["frames"]:
            forecasts = frame["forecast"]
            if isinstance(forecasts, dict):
                forecasts = [forecasts]
            assert len(forecasts) == 1
            forecast = forecasts[0]
            assert case["expected"]["demand_channel"] in forecast["channel_names"]
            demand_column = forecast["channel_names"].index(
                case["expected"]["demand_channel"]
            )
            valid = min(control["forecast_horizon"], control["horizon"] - frame["t"])
            np.testing.assert_allclose(
                np.asarray(forecast["window"], dtype=float)[:valid, demand_column],
                1.0,
                atol=1e-7,
            )
            physical_plan = np.asarray(
                [
                    _grid_physical_action(action)
                    for action in np.asarray(frame["solver_report"]["plan"], dtype=float)
                ]
            )
            np.testing.assert_allclose(
                physical_plan[:, 0], 1.0, atol=control_solver_tolerance
            )
            physical = _grid_physical_action(np.asarray(frame["action"], dtype=float))
            assert physical[0] == pytest.approx(
                1.0, abs=control_solver_tolerance
            )
            assert frame["reward"] == pytest.approx(-(physical[0] ** 2), abs=1e-5)
            assert frame["cost"] == pytest.approx(0.0, abs=1e-5)
        return

    assert case["family"] == "unit_commitment"
    first_plan = np.asarray(report["frames"][0]["solver_report"]["plan"], dtype=float)
    assert first_plan.shape == (report["forecast_horizon"], 2)
    np.testing.assert_allclose(first_plan[:, 0], 1.0, atol=1e-6)
    np.testing.assert_allclose(
        first_plan[:, 1], expected["forecast_plan_dispatch"], atol=1e-6
    )
    for frame in report["frames"]:
        np.testing.assert_allclose(
            frame["action"],
            [expected["rollout_commitment"], expected["rollout_dispatch"]],
            atol=1e-6,
        )
        assert frame["reward"] == pytest.approx(expected["reward_per_period"])
        assert frame["cost"] == pytest.approx(0.0)
    assert report["cumulative_reward"] == pytest.approx(expected["cumulative_reward"])
    assert report["cumulative_cost"] == pytest.approx(expected["cumulative_cost"])
