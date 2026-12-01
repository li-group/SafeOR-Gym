"""Hand-derived constant-demand overestimate cases for native network worlds.

The RTN/STN cases use one discrete-time task, one raw material, one product,
and one renewable equipment unit. Discrete-time state/task scheduling is the
standard batch-process abstraction described by Kondili, Pantelides, and
Sargent (Computers & Chemical Engineering 17(2), 211–227, 1993,
https://doi.org/10.1016/0098-1354(93)80015-F). The supply case is a single
retailer replenished from one upstream source with a fixed lead time, within
the multi-echelon inventory setting of Clark and Scarf (Management Science
6(4), 475–490, 1960, https://doi.org/10.1287/mnsc.6.4.475).

The process reward and trajectory expectations follow the native
``_compute_reward``/``step`` equations and the bridge's delayed-output,
equipment-return, and normalized-batch equations in
``environments/envs/Resource Task Network/gym_env.py``,
``environments/envs/State Task Network/gym_env.py``, and
``algorithms/milp_agents/network_common.py``. Supply-chain expectations use
``calculate_reward``/``step`` in
``environments/envs/Multi-Echelon Supply Chain (InvMgmtEnv)/gym_env.py`` and
the causal public-window namespace and inventory equations in
``algorithms/optimization_agents/network_forecast_bridge.py`` and
``algorithms/milp_agents/supply_chain_agent.py``.

All realized external series are constant. The diagnostic forecaster uses
only public history, leaves the current slot exact, and overstates future
demand by one physical unit; it does not receive future truth. Expectations
are calculated from the native dynamics, never copied from solver results.
"""

from __future__ import annotations


def _period_series(horizon: int, value: float) -> dict[str, float]:
    return {str(period): float(value) for period in range(1, horizon + 1)}


def _forecast(actual: float, future: float, horizon: int) -> list[float]:
    return [float(actual), *([float(future)] * (horizon - 1))]


def _process_trajectory(horizon: int, batch_quantity: float) -> dict:
    """Replay the hand-derived tau-3 schedule and native step rewards.

    A start at t produces at the start of t+3 and returns the single equipment
    unit at the same boundary. A completed launch is one for which t+3 is a
    realized action period, so ``n = floor((T-1)/3)``. With zero minimum
    batch, current demand one, product value ten, unmet penalty fifteen, and
    raw deficit credit ``(-1) * deficit``, the episode return is
    ``25 * served - 15*T - batch_quantity*n``.
    """

    launch_count = (horizon - 1) // 3
    launch_frames = list(range(0, 3 * launch_count, 3))
    launched = set(launch_frames)
    output_due: dict[int, float] = {}
    equipment_due: dict[int, float] = {}
    product_inventory = 0.0
    equipment_inventory = 1.0
    actions = []
    rewards = []
    total_sales = 0.0
    product_inventory_after_step = []
    equipment_inventory_after_step = []

    for frame in range(horizon):
        starts = frame in launched
        if starts:
            actions.append([2.0 * batch_quantity / 2.0 - 1.0])
            equipment_inventory -= 1.0
            output_due[frame + 3] = output_due.get(frame + 3, 0.0) + batch_quantity
            equipment_due[frame + 3] = equipment_due.get(frame + 3, 0.0) + 1.0
        else:
            actions.append([-1.0])

        sales = min(1.0, product_inventory)
        unmet = 1.0 - sales
        total_sales += sales
        raw_deficit = batch_quantity if starts else 0.0
        rewards.append(10.0 * sales - 15.0 * unmet - raw_deficit)

        # The native step publishes the next state after arrivals due at the
        # next decision boundary, so deliveries at frame+1 appear here.
        product_inventory = (
            product_inventory - sales + output_due.get(frame + 1, 0.0)
        )
        equipment_inventory = (
            equipment_inventory + equipment_due.get(frame + 1, 0.0)
        )
        product_inventory_after_step.append(product_inventory)
        equipment_inventory_after_step.append(equipment_inventory)

    closed_form_served = (
        launch_count
        if batch_quantity == 1.0
        else 2 * launch_count - int(horizon % 3 == 1)
    )
    closed_form_return = (
        25.0 * closed_form_served
        - 15.0 * horizon
        - batch_quantity * launch_count
    )
    # Keep the derivation self-checking without involving a solver or env run.
    if abs(total_sales - closed_form_served) > 1e-9:
        raise AssertionError("hand-derived process sale count is inconsistent")
    if abs(sum(rewards) - closed_form_return) > 1e-9:
        raise AssertionError("hand-derived process return is inconsistent")

    return {
        "launch_frames": launch_frames,
        "actions": actions,
        "rewards": rewards,
        "product_inventory_after_step": product_inventory_after_step,
        "equipment_inventory_after_step": equipment_inventory_after_step,
        "served_units": closed_form_served,
        "produced_units": batch_quantity * launch_count,
        "final_product_inventory": product_inventory,
        "cumulative_reward": closed_form_return,
    }


def _process_config(
    family: str, horizon: int, forecast_horizon: int
) -> tuple[dict, dict, dict]:
    task = {
        "Vmin": 0.0,
        "Vmax": 2.0,
        "n_raw": 1,
        "raws": {"0": "raw"},
        "raw_dist": {"raw": 1.0},
        "n_prod": 1,
        "prods": {"0": "product"},
        "prod_dist": {"product": 1.0},
        "n_int_react": 0,
        "int_react": {},
        "int_react_dist": {},
        "n_int_prod": 0,
        "int_prod": {},
        "int_prod_dist": {},
        "n_equipment": 1,
        "equipments": {"0": "equipment"},
        "n_utility": 0,
        "utilities": {},
    }
    if family == "rtn":
        task["tau"] = 3
    else:
        task["p"] = {"product": 3}
        task["Vmin"] = {"equipment": 0.0}
        task["Vmax"] = {"equipment": 2.0}

    exact = _process_trajectory(horizon, 1.0)
    biased = _process_trajectory(horizon, 2.0)
    return {
        "reactants": {
            "raw": {"X0": 0.0, "Xmin": 0.0, "Xmax": 0.0, "cost": -1.0}
        },
        "intermediates": {},
        "products": {
            "product": {"X0": 0.0, "Xmin": 0.0, "Xmax": 2.0, "cost": 10.0}
        },
        "equipments": {
            "equipment": {"X0": 1.0, "Xmin": 0.0, "Xmax": 1.0}
        },
        "tasks": {"make_product": task},
        "demand": {"product": _period_series(horizon, -1.0)},
        "utility_costs": {},
        "penalty_threshold": 0.0,
        "forecast": {
            "mode": "deterministic",
            "horizon": int(forecast_horizon),
            "known_steps": int(forecast_horizon),
            "noise_std": 0.0,
            "bias": 0.0,
            "seed": 17,
        },
    }, exact, biased


def _process_case(family: str, horizon: int, forecast_horizon: int) -> dict:
    config, exact, biased = _process_config(family, horizon, forecast_horizon)
    return {
        "family": family,
        "seed": 17,
        "description": (
            f"{family.upper()}: a zero-minimum, tau-3 batch task can first meet "
            "demand at frame 3. A future-demand overestimate selects batch 2 "
            "instead of batch 1; the episode-level return follows the explicit "
            "closed form in expected, including every period's unmet penalty."
        ),
        "config": config,
        "expected": {
            "actual_demand": -1.0,
            "biased_forecast_at_t0": _forecast(-1.0, -2.0, forecast_horizon),
            "exact_forecast_at_t0": _forecast(-1.0, -1.0, forecast_horizon),
            "exact_first_action": [0.0],
            "biased_first_action": [1.0],
            "first_reward_exact": -16.0,
            "first_reward_biased": -17.0,
            "first_cost": 0.0,
            "exact_trajectory": exact,
            "biased_trajectory": biased,
            "closed_form": {
                "completed_batches": (horizon - 1) // 3,
                "exact_raw_units": exact["produced_units"],
                "biased_raw_units": biased["produced_units"],
                "exact_served_units": exact["served_units"],
                "biased_served_units": biased["served_units"],
                "exact_final_product_inventory": exact["final_product_inventory"],
                "exact_cumulative_reward": (
                    24 * ((horizon - 1) // 3) - 15 * horizon
                ),
                "biased_cumulative_reward": (
                    25 * biased["served_units"]
                    - 15 * horizon
                    - 2 * ((horizon - 1) // 3)
                ),
                "biased_final_product_inventory": int(horizon % 3 == 1),
            },
        },
    }


def _supply_chain_case(horizon: int, forecast_horizon: int) -> dict:
    return {
        "family": "supply_chain",
        "seed": 17,
        "description": (
            "SupplyChain: one unit of initial retailer stock serves period 1. "
            "A lead-2 route and a four-period demand window make the first "
            "overestimated order 4; with zero holding costs, the exact first "
            "order may be 2 or 3 because equal-value timing plans are permitted."
        ),
        "config": {
            "env_init_cfgs": {
                "T": int(horizon),
                "lookahead_horizon": int(forecast_horizon),
                "num_markets": 1,
                "num_retailers": 1,
                "num_distributors": 0,
                "num_producers": 0,
                "num_raw_distributors": 1,
                "initial_inv": {"1": 1.0},
                "inventory_holding_cost": {"1": 0.0},
                "unit_price": {"(1,0)": 10.0, "(2,1)": 2.0},
                "material_holding_cost": {"(2,1)": 0.0},
                "lead_times": {"(2,1)": 2},
                "operating_cost": {},
                "production_yield": {},
                "unfulfilled_utility_penalty": {"(1,0)": 20.0},
                "demand_parameters": {
                    "mean": 1.0,
                    "std": 0.0,
                    "p": 0.7,
                    "seed": 17,
                    "forecast_mode": "deterministic",
                    "forecast_known_steps": int(forecast_horizon),
                    "forecast_noise_std": 0.0,
                    "forecast_bias": 0.0,
                    "forecast_seed": 17,
                },
                "inv_capacity": {"1": 6.0},
                "reordering_route_capacity": {"(2,1)": 4.0},
                "penalty_threshold": 0.0,
                "j_in": {"1": [2]},
                "j_out": {"1": [0], "2": [1]},
            }
        },
        "expected": {
            "actual_demand": 1.0,
            "biased_forecast_at_t0": _forecast(1.0, 2.0, forecast_horizon),
            "exact_forecast_at_t0": _forecast(1.0, 1.0, forecast_horizon),
            "exact_first_order_quantity_range": [2.0, 3.0],
            "exact_first_action_range": [0.0, 0.5],
            "biased_first_action": [1.0],
            "biased_first_order_quantity": 4.0,
            "first_cost": 0.0,
            "first_period_sales": 1.0,
            "next_on_hand_inventory": 0.0,
            "biased_next_pipeline_inventory": [4.0, 0.0],
            "first_reward_formula": "10 - 2*q",
            "episode_invariants": {
                "realized_demand_total": float(horizon),
                "orders_nonnegative_and_at_most_route_capacity": 4.0,
                # Exact rolling forecasts buy only the T-1 units needed in
                # addition to initial stock. Period 2 creates one unit of
                # backlog, cleared by the lead-2 receipt in period 3; native
                # reward charges that beginning backlog once (period >= 2).
                "exact_episode": {
                    "sales_total": float(horizon),
                    "orders_total": float(horizon - 1),
                    "final_on_hand_inventory": 0.0,
                    "startup_backlog_penalty_total": 20.0,
                    "cumulative_reward": float(8 * horizon - 18),
                },
                # For T=12, the last three-period planning window targets
                # 1+2+2=5 units. With lead time 2, the already-committed
                # receipts leave 4..5 units live after the next operating
                # period; the final two actual unit demands then leave 2..3.
                # This interval deliberately retains zero-holding timing ties.
                "biased_episode_bounds": (
                    {
                        "sales_total": 12.0,
                        "orders_total": [13.0, 14.0],
                        "final_on_hand_inventory": [2.0, 3.0],
                        "startup_backlog_penalty_total": 20.0,
                        "cumulative_reward": [72.0, 74.0],
                    }
                    if horizon == 12
                    else None
                ),
                "reward_per_period": (
                    "10*sales - 2*order - 20*backlog_at_period_start "
                    "for native periods 2..T; omit backlog term in period 1"
                ),
                "backlog_transition": "next_backlog = backlog + 1 - sales",
                "retailer_stock_transition": (
                    "next_stock = stock - sales + lead-2 arrival due next period"
                ),
            },
        },
    }


def build_cases(horizon: int = 12, forecast_horizon: int = 4) -> list[dict]:
    """Build simple constant-series RTN, STN, and SupplyChain cases."""

    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 5:
        raise ValueError("horizon must be an integer of at least 5")
    if (
        isinstance(forecast_horizon, bool)
        or not isinstance(forecast_horizon, int)
        or forecast_horizon != 4
    ):
        raise ValueError(
            "these network cases require forecast_horizon=4; their analytical "
            "first-action expectations are specific to the four-period window"
        )

    return [
        _process_case("rtn", horizon, forecast_horizon),
        _process_case("stn", horizon, forecast_horizon),
        _supply_chain_case(horizon, forecast_horizon),
    ]
