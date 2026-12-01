"""Penalty-threshold behavior for the native network environments."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import load_environment_module


ENVIRONMENTS = [
    pytest.param(
        "Generation and Transmission Expansion Planning(GTEPEnv)",
        "Generator_transmission_expansion_env",
        id="gtep",
    ),
    pytest.param(
        "Multi-Echelon Supply Chain (InvMgmtEnv)", "InvMgmtEnv", id="supply-chain"
    ),
    pytest.param("Resource Task Network", "RTNEnv", id="rtn"),
    pytest.param("State Task Network", "STNEnv", id="stn"),
]


def _base_config_path(directory, repo_root, fixture_root):
    if directory == "Generation and Transmission Expansion Planning(GTEPEnv)":
        return fixture_root / "energy" / "gtep_one_region.json"
    if directory == "Multi-Echelon Supply Chain (InvMgmtEnv)":
        return (
            repo_root
            / "environments"
            / "envs"
            / directory
            / "supply_chain_config.json"
        )
    return (
        repo_root
        / "environments"
        / "envs"
        / directory
        / "easy_zero_environment_config.json"
    )


def _write_threshold_config(base_path, tmp_path, *, root=None, nested=None):
    config = json.loads(base_path.read_text(encoding="utf-8"))
    if root is not None:
        config["penalty_threshold"] = root
    if nested is not None:
        config.setdefault("env_init_cfgs", {})["penalty_threshold"] = nested
    path = tmp_path / f"{base_path.parent.name}_{root}_{nested}.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def _make_env(directory, class_name, config_path, **kwargs):
    module = load_environment_module(directory)
    env_type = getattr(module, class_name)
    return env_type(
        "penalty-threshold-test",
        config_file=str(config_path),
        device="cpu",
        **kwargs,
    )


@pytest.mark.parametrize(("directory", "class_name"), ENVIRONMENTS)
def test_threshold_defaults_and_config_precedence(
    directory, class_name, repo_root, fixture_root, tmp_path
):
    base_path = _base_config_path(directory, repo_root, fixture_root)
    assert _make_env(directory, class_name, base_path).penalty_threshold == 0.0

    nested_path = _write_threshold_config(base_path, tmp_path, nested=0.25)
    assert _make_env(directory, class_name, nested_path).penalty_threshold == 0.25

    precedence_path = _write_threshold_config(
        base_path, tmp_path, root=0.5, nested=0.25
    )
    assert _make_env(directory, class_name, precedence_path).penalty_threshold == 0.5
    assert (
        _make_env(
            directory, class_name, precedence_path, penalty_threshold=0.75
        ).penalty_threshold
        == 0.75
    )


@pytest.mark.parametrize(("directory", "class_name"), ENVIRONMENTS)
@pytest.mark.parametrize("location", ("root", "nested"))
@pytest.mark.parametrize("invalid", (-0.1, float("nan"), float("inf")))
def test_threshold_config_rejects_invalid_values(
    directory, class_name, location, invalid, repo_root, fixture_root, tmp_path
):
    base_path = _base_config_path(directory, repo_root, fixture_root)
    config_path = _write_threshold_config(
        base_path,
        tmp_path,
        **{location: invalid},
    )
    with pytest.raises(ValueError, match="penalty_threshold"):
        _make_env(directory, class_name, config_path)


def test_gtep_threshold_gates_full_excess_and_keeps_generator_repair(
    fixture_root,
):
    module = load_environment_module(
        "Generation and Transmission Expansion Planning(GTEPEnv)"
    )
    env = module.Generator_transmission_expansion_env(
        "Capacity-Expansion",
        config_file=str(fixture_root / "energy" / "gtep_one_region.json"),
        device="cpu",
    )
    env.state["num_gen"]["g", "r"] = 0
    env.pens_step = {key: 0 for key in env.env_spec_log}
    env.penalty_threshold = 0.5

    action = {"addgen": {"g": {"r": 2.5}}, "powflow": {}, "powflow_tup": {}}
    repaired, exact_cost = env.compute_cost_bounds_santize_actions(action)
    assert repaired["addgen"]["g"]["r"] == 2
    assert exact_cost == pytest.approx(0.0)
    assert env.pens_step["Number of more generators than maximum possible"] == 0

    env.penalty_threshold = 0.49
    env.pens_step = {key: 0 for key in env.env_spec_log}
    action = {"addgen": {"g": {"r": 2.5}}, "powflow": {}, "powflow_tup": {}}
    _repaired, gated_cost = env.compute_cost_bounds_santize_actions(action)
    assert gated_cost == pytest.approx(12.5)  # full 10 * 0.5**2 + 10
    assert env.pens_step["Number of more generators than maximum possible"] == 1

    env.penalty_threshold = 5.0
    env.pens_step = {key: 0 for key in env.env_spec_log}
    assert env.compute_cost_demand_satisfaction({}, period_index=0) == pytest.approx(0.0)
    assert env.pens_step["Number of Demand violations"] == 0

    env.penalty_threshold = 4.99
    env.pens_step = {key: 0 for key in env.env_spec_log}
    assert env.compute_cost_demand_satisfaction({}, period_index=0) == pytest.approx(260.0)
    assert env.pens_step["Number of Demand violations"] == 1


def test_supply_chain_threshold_gates_action_observation_and_carried_shortage(
    repo_root,
):
    directory = "Multi-Echelon Supply Chain (InvMgmtEnv)"
    config_path = _base_config_path(directory, repo_root, None)
    env = _make_env(directory, "InvMgmtEnv", config_path)
    route = env.reordering_routes[0]

    env.penalty_threshold = 0.5
    env.pens_step = {key: 0 for key in env.env_spec_log}
    action, action_cost = env.check_action_bounds_cost({route: -0.5})
    assert action[route] == 0.0
    assert action_cost == pytest.approx(0.0)
    assert env.pens_step["Num action below zero"] == 0

    env.penalty_threshold = 0.49
    env.pens_step = {key: 0 for key in env.env_spec_log}
    action, action_cost = env.check_action_bounds_cost({route: -0.5})
    assert action[route] == 0.0
    assert action_cost == pytest.approx(50.0)  # full 0.5 * action factor 100
    assert env.pens_step["Num action below zero"] == 1

    checker = SimpleNamespace(
        observation_space=SimpleNamespace(
            low=np.asarray([0.0]), high=np.asarray([1.0])
        ),
        mapping_obs=[(0, ["pipeline_inventory", route])],
        penalty_factors={"pipeline_inventory": 10.0},
        penalty_threshold=0.5,
        pens_step={
            "Total penalty: pipeline_inventory": 0.0,
            "Num pipeline_inventory violations": 0,
        },
    )
    clipped, obs_cost = type(env).check_obs_bounds_cost(
        checker, np.asarray([-0.5])
    )
    np.testing.assert_array_equal(clipped, [0.0])
    assert obs_cost == pytest.approx(0.0)
    assert checker.pens_step["Num pipeline_inventory violations"] == 0

    checker.penalty_threshold = 0.49
    clipped, obs_cost = type(env).check_obs_bounds_cost(
        checker, np.asarray([-0.5])
    )
    np.testing.assert_array_equal(clipped, [0.0])
    assert obs_cost == pytest.approx(5.0)  # full 0.5 * factor 10
    assert checker.pens_step["Num pipeline_inventory violations"] == 1

    retailer_route = env.retailer_routes[0]
    env.t = 2
    env.Bb[retailer_route][2] = 0.5
    env.penalty_threshold = 0.5
    _profit, backlog_penalty = env.calculate_reward()
    assert backlog_penalty == pytest.approx(0.0)

    env.penalty_threshold = 0.49
    _profit, backlog_penalty = env.calculate_reward()
    assert backlog_penalty == pytest.approx(
        0.5 * env.unfulfilled_utility_penalty.get(retailer_route, 0.0)
    )

    env.reset(seed=9)
    env.penalty_threshold = 100.0
    env.I[0, :] = 0.0
    lost_sales_route = env.retailer_routes[0]
    for retailer_route in env.retailer_routes:
        env.demand[retailer_route] = np.zeros(env.T, dtype=np.float64)
    env.demand[lost_sales_route][0] = 2.0
    env.step(-np.ones(env.action_space.shape, dtype=np.float32))
    assert env.Ss[lost_sales_route][1] == pytest.approx(0.0)
    assert env.Bb[lost_sales_route][2] == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("directory", "class_name"),
    [
        pytest.param("Resource Task Network", "RTNEnv", id="rtn"),
        pytest.param("State Task Network", "STNEnv", id="stn"),
    ],
)
def test_process_network_inventory_threshold_is_discrete_and_repair_is_unchanged(
    directory, class_name, repo_root
):
    config_path = _base_config_path(directory, repo_root, None)
    env = _make_env(directory, class_name, config_path)
    resource = env.products[0]
    index = env.resources.index(resource)
    upper = env.upper_bounds[index]
    inventory = env.inventory.copy()
    inventory[index] = upper + 0.25

    env.penalty_threshold = 0.25
    assert not env._compute_inventory_bounds(inventory)
    assert env._compute_cost(inventory) == pytest.approx(0.0)
    repaired = env._update_fix_inventory(inventory.copy())
    assert repaired[index] == pytest.approx(upper)
    assert env.env_spec_log["Penalties/inv_ub"] == 0

    env.penalty_threshold = 0.24
    assert env._compute_cost(inventory) == pytest.approx(1.0)

    raw_action = np.ones_like(env.max_batch, dtype=np.float32)
    env.inventory = env.lower_bounds.copy()
    env.penalty_threshold = 0.0
    default_sanitized = env.sanitize_action(raw_action.copy())
    env.penalty_threshold = 100.0
    threshold_sanitized = env.sanitize_action(raw_action.copy())
    np.testing.assert_allclose(threshold_sanitized, default_sanitized)


@pytest.mark.parametrize(
    ("directory", "class_name"),
    [
        pytest.param("Resource Task Network", "RTNEnv", id="rtn"),
        pytest.param("State Task Network", "STNEnv", id="stn"),
    ],
)
def test_process_network_action_magnitude_arrival_and_shortage_gates(
    directory, class_name, repo_root
):
    env = _make_env(directory, class_name, _base_config_path(directory, repo_root, None))

    raw_action = np.ones_like(env.max_batch, dtype=np.float32)
    scaled_action = 0.5 * (raw_action + 1.0) * (env.max_batch - env.min_batch) + env.min_batch
    sanitized_action = scaled_action.copy()
    eligible_coordinates = np.flatnonzero(np.asarray(env.max_batch).ravel() > 0.5)
    assert eligible_coordinates.size > 0
    sanitized_action.flat[eligible_coordinates[0]] -= 0.5
    env.penalty_threshold = 0.5
    assert env._compute_sanitization_cost(raw_action, sanitized_action) == 0.0
    env.penalty_threshold = 0.49
    assert env._compute_sanitization_cost(raw_action, sanitized_action) == 1.0

    resource = env.products[0]
    index = env.resources.index(resource)
    upper = env.upper_bounds[index]
    inventory = env.inventory.copy()
    inventory[index] = upper
    env.t = 1
    env.delayed_production_queue[env.t] = [(resource, 0.25)]
    charged = np.zeros(len(env.resources), dtype=bool)

    env.penalty_threshold = 0.25
    arrival_cost = env._update_delivery_products(inventory, charged)
    assert arrival_cost == pytest.approx(0.0)
    assert inventory[index] == pytest.approx(upper + 0.25)
    assert charged[index]

    product = env.products[0]
    product_index = env.resources.index(product)
    product_lower = env.lower_bounds[product_index]
    product_inventory = np.zeros(len(env.resources), dtype=np.float32)
    product_inventory[product_index] = product_lower + 1.0
    demand = np.zeros(len(env.products), dtype=np.float32)
    demand[0] = -2.0
    env._compute_current_demand = lambda: demand
    env._compute_utility_cost = lambda _action: 0.0
    action = np.zeros_like(env.max_batch)
    price = env.prods_dict[product]["cost"]

    env.penalty_threshold = 1.0
    env.env_spec_log["Rewards/revenue"] = 0.0
    env.env_spec_log["Rewards/unmet_penalty"] = 0.0
    exact_reward = env._compute_reward(product_inventory.copy(), action)
    assert exact_reward == pytest.approx(price)
    assert env.env_spec_log["Rewards/revenue"] == pytest.approx(price)
    assert env.env_spec_log["Rewards/unmet_penalty"] == pytest.approx(0.0)

    env.penalty_threshold = 0.99
    env.env_spec_log["Rewards/revenue"] = 0.0
    env.env_spec_log["Rewards/unmet_penalty"] = 0.0
    lower_threshold_reward = env._compute_reward(product_inventory.copy(), action)
    assert env.env_spec_log["Rewards/revenue"] == pytest.approx(price)
    assert env.env_spec_log["Rewards/unmet_penalty"] == pytest.approx(1.5 * price)
    assert lower_threshold_reward == pytest.approx(price - 1.5 * price)
