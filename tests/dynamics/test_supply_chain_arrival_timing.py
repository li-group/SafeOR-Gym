"""Hand-checkable period-boundary and inventory-flow contracts."""

from __future__ import annotations

import json

import numpy as np
import pytest

from conftest import load_environment_module

SUPPLY_DIRECTORY = "Multi-Echelon Supply Chain (InvMgmtEnv)"


def make_env(
    tmp_path,
    *,
    horizon=4,
    lead_time=1,
    route_leads=None,
    markets=1,
    initial_retailer=0.0,
    initial_distributor=0.0,
    retailer_capacity=100.0,
    distributor_capacity=100.0,
    demands=None,
):
    module = load_environment_module(SUPPLY_DIRECTORY)
    retailer = markets
    route_leads = [lead_time] if route_leads is None else list(route_leads)
    distributors = [retailer + 1 + index for index in range(len(route_leads))]
    routes = [(distributor, retailer) for distributor in distributors]
    route_keys = [f"({source},{destination})" for source, destination in routes]
    unit_price = {route_key: 2.0 for route_key in route_keys}
    for market in range(markets):
        unit_price[f"({retailer},{market})"] = 10.0 + market
    if isinstance(initial_distributor, (list, tuple, np.ndarray)):
        distributor_inventory = list(initial_distributor)
    else:
        distributor_inventory = [initial_distributor] * len(distributors)
    config = {
        "env_init_cfgs": {
            "T": horizon,
            "lookahead_horizon": min(3, horizon),
            "num_markets": markets,
            "num_retailers": 1,
            "num_distributors": len(distributors),
            "num_producers": 0,
            "num_raw_distributors": 0,
            "initial_inv": {
                str(retailer): initial_retailer,
                **{
                    str(node): distributor_inventory[index]
                    for index, node in enumerate(distributors)
                },
            },
            "inventory_holding_cost": {
                str(retailer): 0.2,
                **{str(node): 0.1 for node in distributors},
            },
            "unit_price": unit_price,
            "material_holding_cost": {key: 0.5 for key in route_keys},
            "lead_times": {
                key: route_leads[index] for index, key in enumerate(route_keys)
            },
            "operating_cost": {},
            "production_yield": {},
            "unfulfilled_utility_penalty": {
                f"({retailer},{market})": 7.0 for market in range(markets)
            },
            "demand_parameters": {"mean": 0.0, "std": 0.0, "seed": 3},
            "inv_capacity": {
                str(retailer): retailer_capacity,
                **{str(node): distributor_capacity for node in distributors},
            },
            "reordering_route_capacity": {key: 10.0 for key in route_keys},
            "j_in": {
                str(retailer): distributors,
                **{str(node): [] for node in distributors},
            },
            "j_out": {
                str(retailer): list(range(markets)),
                **{str(node): [retailer] for node in distributors},
            },
        }
    }
    tmp_path.mkdir(parents=True, exist_ok=True)
    config_path = tmp_path / "supply_chain_config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    env = module.InvMgmtEnv(
        "SupplyChain-v0", config_file=str(config_path), device="cpu"
    )
    env.reset(seed=0)
    demands = demands or {}
    for market, route_key_tuple in enumerate(env.retailer_routes):
        env.demand[route_key_tuple] = np.asarray(
            demands.get(market, [0.0] * horizon), dtype=np.float64
        )
    env._refresh_demand_window()
    return env, routes[0]


def quantity_action(route, quantity=0.0):
    return {route: quantity}


def test_lead_one_arrival_is_preloaded_sales_deduct_same_period_and_not_readded(tmp_path):
    env, route = make_env(
        tmp_path,
        lead_time=1,
        initial_distributor=10.0,
        demands={0: [0.0, 3.0, 0.0, 0.0]},
    )

    _obs, _reward, _done, _truncated, _info = env.step(quantity_action(route, 4.0))

    retailer_index = env.main_nodes.index(1)
    distributor_index = env.main_nodes.index(2)
    assert env.t == 1
    assert env.I[1, retailer_index] == pytest.approx(4.0)
    assert env.state["on_hand_inventory"][1] == pytest.approx(4.0)
    assert env.state["pipeline_inventory"][route] == [0.0]
    assert env.state["demand_window"][(1, 0)][0] == pytest.approx(3.0)
    assert env._operating_end_inventory[1, distributor_index] == pytest.approx(6.0)
    assert env._operating_end_pipeline[route][1] == pytest.approx(4.0)
    assert env.reward == pytest.approx(-(6.0 * 0.1 + 4.0 * 0.5))

    _obs, _reward, _done, _truncated, _info = env.step(quantity_action(route))

    assert env.Ss[(1, 0)][2] == pytest.approx(3.0)
    assert env.I[2, retailer_index] == pytest.approx(1.0)
    assert env.Rp[route][2] == pytest.approx(4.0)
    assert env.state["on_hand_inventory"][1] == pytest.approx(1.0)
    assert env.state["backlog"][(1, 0)] == pytest.approx(0.0)
    assert env.I[2].sum() == pytest.approx(env.I[0].sum() - 3.0)


def test_lead_two_pipeline_slots_are_due_time_buckets_and_arrive_once(tmp_path):
    env, route = make_env(
        tmp_path,
        lead_time=2,
        initial_distributor=10.0,
        demands={0: [0.0, 0.0, 3.0, 0.0]},
    )
    retailer_index = env.main_nodes.index(1)

    env.step(quantity_action(route, 4.0))
    assert env.t == 1
    assert env.I[1, retailer_index] == pytest.approx(0.0)
    # At observation clock 1, slot 0 is due at clock 2 (native period 3).
    assert env.state["pipeline_inventory"][route] == pytest.approx([4.0, 0.0])
    assert env.Tt[route][1] == pytest.approx(4.0)

    env.step(quantity_action(route))
    assert env.t == 2
    assert env.I[2, retailer_index] == pytest.approx(4.0)
    assert env.state["pipeline_inventory"][route] == pytest.approx([0.0, 0.0])

    env.step(quantity_action(route))
    assert env.Ss[(1, 0)][3] == pytest.approx(3.0)
    assert env.I[3, retailer_index] == pytest.approx(1.0)
    assert env.Rp[route][3] == pytest.approx(4.0)


def test_multiple_routes_with_different_lead_times_arrive_independently(tmp_path):
    env, _route = make_env(
        tmp_path,
        route_leads=[1, 2],
        initial_distributor=[10.0, 10.0],
        demands={0: [0.0, 0.0, 5.0, 0.0]},
    )
    lead_one, lead_two = env.reordering_routes
    retailer_index = env.main_nodes.index(1)

    env.step({lead_one: 4.0, lead_two: 6.0})
    assert env.I[1, retailer_index] == pytest.approx(4.0)
    assert env.state["pipeline_inventory"][lead_one] == pytest.approx([0.0])
    assert env.state["pipeline_inventory"][lead_two] == pytest.approx([6.0, 0.0])

    env.step({lead_one: 0.0, lead_two: 0.0})
    assert env.I[2, retailer_index] == pytest.approx(10.0)
    assert env.state["pipeline_inventory"][lead_two] == pytest.approx([0.0, 0.0])

    env.step({lead_one: 0.0, lead_two: 0.0})
    assert env.Ss[(1, 0)][3] == pytest.approx(5.0)
    assert env.I[3, retailer_index] == pytest.approx(5.0)
    assert env.Rp[lead_one][2] == pytest.approx(4.0)
    assert env.Rp[lead_two][3] == pytest.approx(6.0)


def test_backlog_reports_updated_amount_and_penalizes_incoming_backlog(tmp_path):
    env, route = make_env(
        tmp_path,
        horizon=3,
        initial_retailer=2.0,
        demands={0: [5.0, 2.0, 0.0]},
    )

    env.step(quantity_action(route))
    assert env.Ss[(1, 0)][1] == pytest.approx(2.0)
    assert env.state["backlog"][(1, 0)] == pytest.approx(3.0)
    assert env.Bb[(1, 0)][2] == pytest.approx(3.0)
    assert env.reward == pytest.approx(20.0)  # Sales revenue; first-period penalty is zero.

    env.step(quantity_action(route))
    assert env.Ss[(1, 0)][2] == pytest.approx(0.0)
    assert env.state["backlog"][(1, 0)] == pytest.approx(5.0)
    assert env.reward == pytest.approx(-21.0)  # Penalty uses the entering backlog 3.


def test_zero_lead_route_flows_in_same_period_and_fractional_lead_is_rejected(tmp_path):
    env, route = make_env(
        tmp_path,
        lead_time=0,
        initial_distributor=5.0,
        demands={0: [2.0, 0.0, 0.0, 0.0]},
    )
    retailer_index = env.main_nodes.index(1)

    env.step(quantity_action(route, 3.0))
    assert env.Rp[route][1] == pytest.approx(3.0)
    assert env.Ss[(1, 0)][1] == pytest.approx(2.0)
    assert env.I[1, retailer_index] == pytest.approx(1.0)
    assert env.state["pipeline_inventory"][route] == []

    with pytest.raises(ValueError, match="nonnegative integer"):
        make_env(tmp_path, lead_time=1.5)


def test_retailer_allocates_remaining_stock_across_multiple_customers(tmp_path):
    env, route = make_env(
        tmp_path,
        markets=2,
        initial_retailer=5.0,
        demands={0: [4.0, 0.0, 0.0, 0.0], 1: [4.0, 0.0, 0.0, 0.0]},
    )
    retailer_index = env.main_nodes.index(2)

    env.step(quantity_action(route))

    assert env.Ss[(2, 0)][1] == pytest.approx(4.0)
    assert env.Ss[(2, 1)][1] == pytest.approx(1.0)
    assert env.I[1, retailer_index] == pytest.approx(0.0)
    assert env.state["backlog"][(2, 0)] == pytest.approx(0.0)
    assert env.state["backlog"][(2, 1)] == pytest.approx(3.0)


def test_unsafe_negative_stock_cannot_create_sales_and_is_penalized_before_receipt(tmp_path):
    env, route = make_env(
        tmp_path,
        lead_time=1,
        initial_retailer=-2.0,
        initial_distributor=10.0,
        demands={0: [5.0, 0.0, 0.0, 0.0]},
    )

    env.step(quantity_action(route, 3.0))

    assert env.Ss[(1, 0)][1] == pytest.approx(0.0)
    assert env.state["backlog"][(1, 0)] == pytest.approx(5.0)
    # The imminent receipt restores returned stock to 1, but cannot erase the
    # negative operating-end balance or its safety cost.
    assert env._operating_end_inventory[1, env.main_nodes.index(1)] == pytest.approx(-2.0)
    assert env.I[1, env.main_nodes.index(1)] == pytest.approx(1.0)
    assert env.pens_step["Total penalty: on_hand_inventory"] == pytest.approx(20.0)


def test_inventory_overflow_remains_visible_and_is_penalized_once(tmp_path):
    env, route = make_env(
        tmp_path,
        initial_distributor=20.0,
        distributor_capacity=5.0,
    )

    observation, *_ = env.step(quantity_action(route))
    distributor_index = env.main_nodes.index(2)
    flat = observation.detach().cpu().numpy()
    flat_index = next(
        index
        for index, path in env.mapping_obs
        if path == ["on_hand_inventory", "2"]
    )

    assert env.I[1, distributor_index] == pytest.approx(20.0)
    assert env.state["on_hand_inventory"][2] == pytest.approx(20.0)
    assert flat[flat_index] == pytest.approx(20.0)
    assert env.pens_step["Total penalty: on_hand_inventory"] == pytest.approx(150.0)
    assert env.pens_step["Num on_hand_inventory violations"] == 1


@pytest.mark.parametrize(
    ("lead_time", "terminal_retailer_stock", "terminal_pipeline"),
    [(1, 2.0, [0.0]), (2, 0.0, [2.0, 0.0])],
)
def test_terminal_absorbs_due_clock_t_receipts_and_keeps_later_pipeline(
    tmp_path, lead_time, terminal_retailer_stock, terminal_pipeline
):
    env, route = make_env(tmp_path, horizon=2, lead_time=lead_time)
    retailer_index = env.main_nodes.index(1)

    env.step(quantity_action(route))
    _obs, _reward, terminated, _truncated, _info = env.step(
        quantity_action(route, 2.0)
    )

    assert bool(terminated.item())
    assert env.t == env.T
    assert env.I[env.T, retailer_index] == pytest.approx(terminal_retailer_stock)
    assert env.state["pipeline_inventory"][route] == pytest.approx(terminal_pipeline)
    with pytest.raises(RuntimeError, match="episode has ended"):
        env.step(quantity_action(route))


def test_terminal_absorbs_prior_lead_two_order_due_at_clock_t(tmp_path):
    env, route = make_env(tmp_path, horizon=2, lead_time=2)
    retailer_index = env.main_nodes.index(1)

    env.step(quantity_action(route, 2.0))
    assert env.state["pipeline_inventory"][route] == pytest.approx([2.0, 0.0])
    _obs, _reward, terminated, _truncated, _info = env.step(quantity_action(route))

    assert bool(terminated.item())
    assert env.I[env.T, retailer_index] == pytest.approx(2.0)
    assert env.state["pipeline_inventory"][route] == pytest.approx([0.0, 0.0])


def test_numpy_action_coordinates_still_map_zero_to_half_capacity(tmp_path):
    env, route = make_env(tmp_path, lead_time=1, initial_distributor=10.0)

    env.step(np.asarray([0.0], dtype=np.float32))

    assert env.R[route][1] == pytest.approx(5.0)
