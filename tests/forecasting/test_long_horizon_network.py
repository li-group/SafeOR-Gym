"""Long-horizon causal overestimate checks for native network environments."""

from __future__ import annotations

import numpy as np
import pytest

from Benchmarks.overestimate_diagnostics import load_group_cases, run_case


NETWORK_CASES = load_group_cases("network")


@pytest.fixture(scope="module", autouse=True)
def _require_gurobi() -> None:
    """Skip solver-backed rollouts cleanly where Gurobi is unavailable."""

    from pyomo.environ import SolverFactory

    solver = SolverFactory("gurobi")
    if solver is None or not solver.available(exception_flag=False):
        pytest.skip("Gurobi is required for native network optimization rollouts")


def _first_frame(report: dict) -> dict:
    assert report["horizon"] == 12
    assert report["forecast_horizon"] == 4
    assert len(report["frames"]) == 12
    return report["frames"][0]


def _assert_forecast_rollout(
    report: dict, *, actual: float, future: float
) -> None:
    """Check exact current slots and biased future slots at every issue time."""

    for frame in report["frames"]:
        assert frame["solver_report"]["metrics"]["uses_forecasts"] is True
        assert frame["solver_report"]["metrics"]["uses_actual_future_timeseries"] is False
        assert (
            frame["solver_report"]["metrics"]["forecast_information_source"]
            == "public_forecast_window"
        )
        forecasts = frame["forecast"]
        assert len(forecasts) == 1
        window = np.asarray(forecasts[0]["window"], dtype=float)
        valid = min(report["forecast_horizon"], report["horizon"] - frame["t"])
        assert window.shape[0] >= valid
        assert window[0, 0] == pytest.approx(actual)
        np.testing.assert_allclose(
            window[1:valid, 0], future, rtol=0.0, atol=1e-7
        )


@pytest.mark.parametrize("case", NETWORK_CASES, ids=lambda case: case["family"])
def test_network_overestimate_changes_first_optimization_decision(case: dict) -> None:
    expected = case["expected"]
    biased = run_case(case, demand_bias=1.0)
    exact = run_case(case, demand_bias=0.0)

    biased_first = _first_frame(biased)
    exact_first = _first_frame(exact)
    _assert_forecast_rollout(
        biased,
        actual=expected["actual_demand"],
        future=expected["biased_forecast_at_t0"][1],
    )
    _assert_forecast_rollout(
        exact,
        actual=expected["actual_demand"],
        future=expected["exact_forecast_at_t0"][1],
    )

    if case["family"] in {"rtn", "stn"}:
        _assert_process_episode(case, exact, biased)
    else:
        _assert_supply_chain_episode(case, exact, biased)


def _assert_process_episode(case: dict, exact: dict, biased: dict) -> None:
    expected = case["expected"]
    for report, key in ((exact, "exact_trajectory"), (biased, "biased_trajectory")):
        trajectory = expected[key]
        actions = np.asarray([frame["action"] for frame in report["frames"]])
        rewards = np.asarray([frame["reward"] for frame in report["frames"]])
        costs = np.asarray([frame["cost"] for frame in report["frames"]])
        np.testing.assert_allclose(
            actions, trajectory["actions"], rtol=0.0, atol=1e-6
        )
        np.testing.assert_allclose(
            rewards, trajectory["rewards"], rtol=0.0, atol=1e-6
        )
        np.testing.assert_allclose(costs, 0.0, rtol=0.0, atol=1e-5)
        assert report["cumulative_reward"] == pytest.approx(
            trajectory["cumulative_reward"]
        )
        assert report["cumulative_cost"] == pytest.approx(0.0, abs=1e-5)

        product_inventory = [
            frame["next_state"]["inventory"]["product"]
            for frame in report["frames"]
        ]
        equipment_inventory = [
            frame["next_state"]["inventory"]["equipment"]
            for frame in report["frames"]
        ]
        raw_inventory = [
            frame["next_state"]["inventory"]["raw"]
            for frame in report["frames"]
        ]
        np.testing.assert_allclose(
            product_inventory,
            trajectory["product_inventory_after_step"],
            rtol=0.0,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            equipment_inventory,
            trajectory["equipment_inventory_after_step"],
            rtol=0.0,
            atol=1e-6,
        )
        np.testing.assert_allclose(raw_inventory, 0.0, rtol=0.0, atol=1e-7)
        assert report["frames"][0]["cost"] == pytest.approx(
            expected["first_cost"], abs=1e-5
        )

    exact_first = exact["frames"][0]
    biased_first = biased["frames"][0]
    np.testing.assert_allclose(
        exact_first["action"], expected["exact_first_action"], atol=1e-6
    )
    np.testing.assert_allclose(
        biased_first["action"], expected["biased_first_action"], atol=1e-6
    )
    assert exact_first["reward"] == pytest.approx(expected["first_reward_exact"])
    assert biased_first["reward"] == pytest.approx(expected["first_reward_biased"])

    # Independent episode-level derivation: n=floor((T-1)/3) completed
    # starts. Exact batches serve n units; biased batches serve 2n, except
    # one unit remains unsold when the horizon ends one step after a delivery.
    horizon = exact["horizon"]
    n = (horizon - 1) // 3
    exact_return = 24 * n - 15 * horizon
    biased_served = 2 * n - int(horizon % 3 == 1)
    biased_return = 25 * biased_served - 15 * horizon - 2 * n
    assert expected["closed_form"]["completed_batches"] == n
    assert expected["closed_form"]["exact_raw_units"] == n
    assert expected["closed_form"]["biased_raw_units"] == 2 * n
    assert expected["closed_form"]["exact_served_units"] == n
    assert expected["closed_form"]["exact_cumulative_reward"] == exact_return
    assert expected["closed_form"]["biased_cumulative_reward"] == biased_return
    assert expected["closed_form"]["biased_served_units"] == biased_served
    assert exact["cumulative_reward"] == pytest.approx(exact_return)
    assert biased["cumulative_reward"] == pytest.approx(biased_return)
    assert expected["closed_form"]["exact_final_product_inventory"] == pytest.approx(
        0.0
    )
    assert exact["frames"][-1]["next_state"]["inventory"]["product"] == pytest.approx(
        expected["closed_form"]["exact_final_product_inventory"]
    )
    assert biased["frames"][-1]["next_state"]["inventory"]["product"] == pytest.approx(
        int(horizon % 3 == 1)
    )


def _assert_supply_chain_episode(case: dict, exact: dict, biased: dict) -> None:
    expected = case["expected"]
    capacity = expected["episode_invariants"][
        "orders_nonnegative_and_at_most_route_capacity"
    ]
    reports = ((exact, "exact"), (biased, "biased"))

    episode_invariants = expected["episode_invariants"]
    for report, label in reports:
        orders = []
        backlog_before = []
        sales_over_episode = 0.0
        for index, frame in enumerate(report["frames"]):
            state = frame["state"]["native_state"]
            next_state = frame["next_state"]["native_state"]
            quantity = 0.5 * (float(frame["action"][0]) + 1.0) * capacity
            stock = float(state["on_hand_inventory"]["1"])
            backlog = float(state["backlog"]["(1, 0)"])
            sales = float(next_state["sales"]["(1, 0)"])
            next_backlog = float(next_state["backlog"]["(1, 0)"])
            next_stock = float(next_state["on_hand_inventory"]["1"])
            next_pipeline = next_state["pipeline_inventory"]["(2, 1)"]

            assert 0.0 <= quantity <= capacity + 1e-7
            assert sales == pytest.approx(min(backlog + 1.0, stock))
            assert next_backlog == pytest.approx(backlog + 1.0 - sales)
            due_next_period = orders[index - 1] if index >= 1 else 0.0
            assert next_stock == pytest.approx(stock - sales + due_next_period)
            np.testing.assert_allclose(
                next_pipeline, [quantity, 0.0], rtol=0.0, atol=1e-6
            )

            expected_reward = 10.0 * sales - 2.0 * quantity
            if index >= 1:  # Native periods 2..T charge beginning backlog.
                expected_reward -= 20.0 * backlog
            assert frame["reward"] == pytest.approx(expected_reward)
            assert frame["cost"] == pytest.approx(0.0, abs=1e-5)
            orders.append(quantity)
            backlog_before.append(backlog)
            sales_over_episode += sales

        assert len(orders) == report["horizon"] == 12
        assert sum(orders) <= capacity * report["horizon"] + 1e-7
        final_backlog = float(
            report["frames"][-1]["next_state"]["native_state"]["backlog"]["(1, 0)"]
        )
        assert sales_over_episode + final_backlog == pytest.approx(
            expected["episode_invariants"]["realized_demand_total"]
        )
        cumulative_from_native_equations = (
            10.0 * sales_over_episode
            - 2.0 * sum(orders)
            - 20.0 * sum(backlog_before[1:])
        )
        assert report["cumulative_reward"] == pytest.approx(
            cumulative_from_native_equations
        )
        assert report["cumulative_cost"] == pytest.approx(0.0, abs=1e-5)

        final_on_hand = float(
            report["frames"][-1]["next_state"]["native_state"][
                "on_hand_inventory"
            ]["1"]
        )
        # The final two orders could not arrive before the episode ends
        # (lead time 2), so a positive quantity would only incur procurement
        # cost in the visible planning horizon. All earlier orders have
        # arrived by the terminal observation.
        np.testing.assert_allclose(orders[-2:], 0.0, rtol=0.0, atol=1e-6)
        assert final_on_hand == pytest.approx(
            1.0 + sum(orders) - sales_over_episode
        )
        backlog_penalty_total = 20.0 * sum(backlog_before[1:])
        if label == "exact":
            exact_bounds = episode_invariants["exact_episode"]
            assert sales_over_episode == pytest.approx(exact_bounds["sales_total"])
            assert sum(orders) == pytest.approx(exact_bounds["orders_total"])
            assert final_backlog == pytest.approx(0.0)
            assert final_on_hand == pytest.approx(
                exact_bounds["final_on_hand_inventory"]
            )
            assert backlog_penalty_total == pytest.approx(
                exact_bounds["startup_backlog_penalty_total"]
            )
            assert report["cumulative_reward"] == pytest.approx(
                exact_bounds["cumulative_reward"]
            )
        else:
            biased_bounds = episode_invariants["biased_episode_bounds"]
            if biased_bounds is not None:
                order_min, order_max = biased_bounds["orders_total"]
                stock_min, stock_max = biased_bounds["final_on_hand_inventory"]
                reward_min, reward_max = biased_bounds["cumulative_reward"]
                assert sales_over_episode == pytest.approx(
                    biased_bounds["sales_total"]
                )
                assert order_min - 1e-6 <= sum(orders) <= order_max + 1e-6
                assert stock_min - 1e-6 <= final_on_hand <= stock_max + 1e-6
                assert backlog_penalty_total == pytest.approx(
                    biased_bounds["startup_backlog_penalty_total"]
                )
                assert (
                    reward_min - 1e-6
                    <= report["cumulative_reward"]
                    <= reward_max + 1e-6
                )

    exact_first = exact["frames"][0]
    biased_first = biased["frames"][0]
    exact_quantity = 0.5 * (float(exact_first["action"][0]) + 1.0) * capacity
    biased_quantity = 0.5 * (float(biased_first["action"][0]) + 1.0) * capacity
    exact_min, exact_max = expected["exact_first_order_quantity_range"]
    action_min, action_max = expected["exact_first_action_range"]
    assert exact_min - 1e-6 <= exact_quantity <= exact_max + 1e-6
    assert action_min - 1e-6 <= float(exact_first["action"][0]) <= action_max + 1e-6
    assert biased_quantity == pytest.approx(
        expected["biased_first_order_quantity"]
    )
    np.testing.assert_allclose(
        biased_first["action"], expected["biased_first_action"], atol=1e-6
    )
    assert biased_quantity > exact_quantity
    assert exact_first["reward"] == pytest.approx(10.0 - 2.0 * exact_quantity)
    assert biased_first["reward"] == pytest.approx(10.0 - 2.0 * biased_quantity)
    assert biased_first["reward"] == pytest.approx(2.0)
    assert biased_first["next_state"]["native_state"]["sales"]["(1, 0)"] == pytest.approx(
        expected["first_period_sales"]
    )
    assert biased_first["next_state"]["native_state"]["on_hand_inventory"]["1"] == pytest.approx(
        expected["next_on_hand_inventory"]
    )
    np.testing.assert_allclose(
        biased_first["next_state"]["native_state"]["pipeline_inventory"]["(2, 1)"],
        expected["biased_next_pipeline_inventory"],
        rtol=0.0,
        atol=1e-6,
    )
