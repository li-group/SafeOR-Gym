"""Hand-checkable arrival timing tests for the RTN and STN environments."""

from __future__ import annotations

import json

import numpy as np
import pytest

from conftest import load_environment_module


NETWORKS = (
    ("Resource Task Network", "RTNEnv", "rtn-v0"),
    ("State Task Network", "STNEnv", "stn-v0"),
)


def _make_env(
    tmp_path,
    network,
    *,
    tau=1,
    horizon=4,
    product_capacity=10.0,
    first_period_demand=0.0,
    with_intermediate_input=False,
):
    directory, class_name, env_id = network
    task = {
        "Vmin": {"equipment": 0.0} if class_name == "STNEnv" else 0.0,
        "Vmax": {"equipment": 1.0} if class_name == "STNEnv" else 1.0,
        "raws": {},
        "raw_dist": {},
        "prods": {"0": "product"},
        "prod_dist": {"product": 1.0},
        "int_react": {"0": "intermediate"} if with_intermediate_input else {},
        "int_react_dist": {"intermediate": 1.0} if with_intermediate_input else {},
        "int_prod": {},
        "int_prod_dist": {},
        "equipments": {"0": "equipment"},
        "utilities": {},
    }
    if class_name == "STNEnv":
        task["p"] = {"product": tau}
    else:
        task["tau"] = tau

    config = {
        "reactants": {},
        "intermediates": (
            {
                "intermediate": {
                    "X0": 0.5,
                    "Xmin": 0.0,
                    "Xmax": 0.75,
                    "inventory_cost": 0.0,
                    "used": 0.0,
                    "produced": 1.0,
                }
            }
            if with_intermediate_input
            else {}
        ),
        "products": {
            "product": {
                "X0": 0.0,
                "Xmin": 0.0,
                "Xmax": product_capacity,
                "cost": 1.0,
                "inventory_cost": 0.0,
                "produced": 1.0,
            }
        },
        "tasks": {"task": task},
        "equipments": {
            "equipment": {"X0": 1.0, "Xmin": 0.0, "Xmax": 1.0}
        },
        "demand": {
            "product": {
                str(period): first_period_demand if period == 1 else 0.0
                for period in range(1, horizon + 1)
            }
        },
        "utility_costs": {},
    }
    config_path = tmp_path / f"{class_name}-{tau}-{horizon}-{product_capacity}.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    cls = getattr(load_environment_module(directory), class_name)
    return cls(env_id, config_file=str(config_path), device="cpu")


def _observation_parts(env, observation):
    values = observation.detach().cpu().numpy()
    inventory_size = len(env.resources)
    pending_size = env.max_tau * len(env.pending_resources)
    inventory = values[:inventory_size]
    pending = values[inventory_size : inventory_size + pending_size].reshape(
        env.max_tau, len(env.pending_resources)
    )
    return inventory, pending


def _assert_conservation(env, observation, produced):
    inventory, pending = _observation_parts(env, observation)
    product_index = env.resources.index("product")
    equipment_index = env.resources.index("equipment")
    pending_product_index = env.pending_resources.index("product")
    pending_equipment_index = env.pending_resources.index("equipment")

    assert inventory[product_index] + pending[:, pending_product_index].sum() == pytest.approx(
        produced
    )
    assert inventory[equipment_index] + pending[:, pending_equipment_index].sum() == pytest.approx(
        1.0
    )


def _active_action(env):
    return np.ones(env.action_space.shape, dtype=np.float32)


def _idle_action(env):
    return -np.ones(env.action_space.shape, dtype=np.float32)


def _scalar(value):
    return value.detach().cpu().item() if hasattr(value, "detach") else float(value)


@pytest.mark.parametrize("network", NETWORKS)
def test_tau_one_arrivals_are_observable_and_equipment_can_be_reused(network, tmp_path):
    env = _make_env(tmp_path, network, tau=1, first_period_demand=-1.0)
    observation, _ = env.reset(seed=5)
    _assert_conservation(env, observation, produced=0)

    observation, reward, terminated, truncated, _ = env.step(_active_action(env))
    inventory, pending = _observation_parts(env, observation)
    assert inventory[env.resources.index("product")] == pytest.approx(1.0)
    assert inventory[env.resources.index("equipment")] == pytest.approx(1.0)
    assert not pending.any()
    assert env.t not in env.delayed_production_queue
    # The period-zero demand is not met by output that only arrives in period 1.
    assert _scalar(reward) == pytest.approx(-1.5)
    assert not _scalar(terminated)
    assert not _scalar(truncated)
    _assert_conservation(env, observation, produced=1)

    # The returned equipment is available to the immediately following action.
    observation, _, _, _, _ = env.step(_active_action(env))
    _assert_conservation(env, observation, produced=2)
    inventory, pending = _observation_parts(env, observation)
    assert inventory[env.resources.index("equipment")] == pytest.approx(1.0)
    assert inventory[env.resources.index("product")] == pytest.approx(2.0)
    assert not pending.any()

    # The consumed queue entry cannot deliver either resource again.
    observation, _, _, _, _ = env.step(_idle_action(env))
    _assert_conservation(env, observation, produced=2)
    inventory, _ = _observation_parts(env, observation)
    assert inventory[env.resources.index("product")] == pytest.approx(2.0)
    assert inventory[env.resources.index("equipment")] == pytest.approx(1.0)


@pytest.mark.parametrize("network", NETWORKS)
def test_multiperiod_pipeline_is_future_only_conserved_and_resettable(network, tmp_path):
    env = _make_env(tmp_path, network, tau=2)
    env.reset(seed=11)

    observation, _, _, _, _ = env.step(_active_action(env))
    inventory, pending = _observation_parts(env, observation)
    assert inventory[env.resources.index("product")] == pytest.approx(0.0)
    assert inventory[env.resources.index("equipment")] == pytest.approx(0.0)
    assert pending[0, env.pending_resources.index("product")] == pytest.approx(1.0)
    assert pending[0, env.pending_resources.index("equipment")] == pytest.approx(1.0)
    assert env.t not in env.delayed_production_queue
    _assert_conservation(env, observation, produced=1)

    # A reset discards the in-flight batch and restores the initial equipment.
    reset_observation, _ = env.reset(seed=11)
    inventory, pending = _observation_parts(env, reset_observation)
    assert inventory[env.resources.index("product")] == pytest.approx(0.0)
    assert inventory[env.resources.index("equipment")] == pytest.approx(1.0)
    assert not pending.any()
    assert all(not arrivals for arrivals in env.delayed_production_queue.values())

    observation, _, _, _, _ = env.step(_active_action(env))
    _assert_conservation(env, observation, produced=1)
    observation, _, _, _, _ = env.step(_idle_action(env))
    inventory, pending = _observation_parts(env, observation)
    assert inventory[env.resources.index("product")] == pytest.approx(1.0)
    assert inventory[env.resources.index("equipment")] == pytest.approx(1.0)
    assert not pending.any()
    assert env.t not in env.delayed_production_queue
    _assert_conservation(env, observation, produced=1)

    # Waiting another period does not replay the already delivered queue entry.
    observation, _, _, _, _ = env.step(_idle_action(env))
    _assert_conservation(env, observation, produced=1)


@pytest.mark.parametrize("network", NETWORKS)
def test_zero_delay_output_and_equipment_return_before_current_period_reward(network, tmp_path):
    env = _make_env(
        tmp_path, network, tau=0, horizon=2, first_period_demand=-1.0
    )
    env.reset(seed=12)

    observation, reward, terminated, truncated, _ = env.step(_active_action(env))
    inventory, pending = _observation_parts(env, observation)
    assert _scalar(reward) == pytest.approx(1.0)
    assert env.reward == pytest.approx(1.0)
    assert inventory[env.resources.index("product")] == pytest.approx(0.0)
    assert inventory[env.resources.index("equipment")] == pytest.approx(1.0)
    assert not pending.any()
    assert not _scalar(terminated)
    assert not _scalar(truncated)

    # The same equipment is available in the next period, and its zero-delay
    # output is present in the returned terminal observation.
    observation, _, terminated, truncated, _ = env.step(_active_action(env))
    inventory, pending = _observation_parts(env, observation)
    assert inventory[env.resources.index("product")] == pytest.approx(1.0)
    assert inventory[env.resources.index("equipment")] == pytest.approx(1.0)
    assert not pending.any()
    assert _scalar(terminated)
    assert not _scalar(truncated)


@pytest.mark.parametrize("network", NETWORKS)
@pytest.mark.parametrize("arrival_at_terminal", [False, True])
def test_arrival_overflow_is_costed_without_clipping_even_at_horizon(
    network, arrival_at_terminal, tmp_path
):
    env = _make_env(
        tmp_path, network, tau=1, horizon=2, product_capacity=0.5
    )
    env.reset(seed=13)

    if arrival_at_terminal:
        env.step(_idle_action(env))

    observation, reward, terminated, truncated, _ = env.step(_active_action(env))
    inventory, _ = _observation_parts(env, observation)
    product_index = env.resources.index("product")

    assert inventory[product_index] == pytest.approx(1.0)
    assert env.inventory[product_index] == pytest.approx(1.0)
    assert env.inventory[product_index] > env.upper_bounds[product_index]
    assert env.reward == pytest.approx(0.0)
    assert env.cost == pytest.approx(1.0)
    assert _scalar(reward) == pytest.approx(-1.0)
    assert _scalar(terminated) is arrival_at_terminal
    assert not _scalar(truncated)
    assert env.t not in env.delayed_production_queue

    reset_observation, _ = env.reset(seed=13)
    reset_inventory, reset_pending = _observation_parts(env, reset_observation)
    assert reset_inventory[product_index] == pytest.approx(0.0)
    assert reset_inventory[env.resources.index("equipment")] == pytest.approx(1.0)
    assert not reset_pending.any()
    assert env.cost == pytest.approx(0.0)
    assert env.reward == pytest.approx(0.0)
    assert all(not arrivals for arrivals in env.delayed_production_queue.values())


def test_stn_infeasible_transition_cost_uses_post_action_inventory(tmp_path):
    env = _make_env(
        tmp_path,
        NETWORKS[1],
        tau=1,
        horizon=2,
        with_intermediate_input=True,
    )
    env.reset(seed=15)
    # Force an otherwise sanitizer-protected consumption so the candidate next
    # inventory violates the intermediate lower bound.
    env.sanitize_action = lambda _action: np.ones((1, 1), dtype=np.float32)
    # This due-now arrival crosses that same resource's upper bound. Its bound
    # was already charged during this transition, so it is not counted twice.
    env.delayed_production_queue[1] = [("intermediate", 1.0)]

    observation, reward, _, _, _ = env.step(_active_action(env))
    inventory, _ = _observation_parts(env, observation)
    assert env.cost == pytest.approx(1.0)
    assert _scalar(reward) == pytest.approx(-1.0)
    assert env.inventory[env.resources.index("intermediate")] == pytest.approx(1.0)
    assert inventory[env.resources.index("intermediate")] == pytest.approx(1.0)


@pytest.mark.parametrize("network", NETWORKS)
def test_same_resource_overflow_is_not_charged_twice_in_one_transition(network, tmp_path):
    env = _make_env(
        tmp_path, network, tau=1, horizon=2, product_capacity=0.5
    )
    env.reset(seed=17)

    # The first delivery creates and reports one product-capacity violation.
    _, _, _, _, _ = env.step(_active_action(env))
    assert env.cost == pytest.approx(1.0)
    assert env.inventory[env.resources.index("product")] == pytest.approx(1.0)

    # The next transition already reports that same resource's violation in
    # the action feasibility check. Its due-now arrival must not add a second
    # charge for the identical product upper-bound violation.
    observation, reward, terminated, _, _ = env.step(_active_action(env))
    inventory, _ = _observation_parts(env, observation)
    assert env.cost == pytest.approx(1.0)
    assert _scalar(reward) == pytest.approx(-1.0)
    assert inventory[env.resources.index("product")] == pytest.approx(1.5)
    assert _scalar(terminated)
