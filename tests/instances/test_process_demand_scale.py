"""Contracts for RTN/STN generated demand scales and paired data."""

from __future__ import annotations

import json

import numpy as np
import pytest

from conftest import load_environment_module
from environments.config_generators.base import DIFFICULTIES
from environments.config_generators.network import (
    generate_rtn_config,
    generate_stn_config,
    generate_supply_chain_config,
    seeded_profile,
)
from environments.seeded_configs import generate_seeded_config


SCALED_DIFFICULTIES = ("xxs", "xs", "s", "m")
CAPACITY_SHARE = 0.25
MIN_INITIAL_UTILIZATION = 0.35


def _total_withdrawal(config: dict, product: str) -> float:
    return sum(abs(float(value)) for value in config["demand"][product].values())


@pytest.mark.parametrize("difficulty", SCALED_DIFFICULTIES)
@pytest.mark.parametrize("seed", [0, 71])
def test_rtn_stn_demand_is_capacity_scaled_and_physical_data_matches(difficulty, seed):
    rtn = generate_rtn_config(difficulty, seed=seed)
    stn = generate_stn_config(difficulty, seed=seed)

    for section in (
        "reactants",
        "intermediates",
        "products",
        "equipments",
        "demand",
        "elec_cost",
        "utility_costs",
        "forecast",
    ):
        assert rtn[section] == stn[section]

    for task_name, rtn_task in rtn["tasks"].items():
        stn_task = stn["tasks"][task_name]
        assert rtn_task["Vmin"] == pytest.approx(next(iter(stn_task["Vmin"].values())))
        assert rtn_task["Vmax"] == pytest.approx(next(iter(stn_task["Vmax"].values())))
        assert set(stn_task["p"].values()) == {rtn_task["tau"]}
        common_keys = (set(rtn_task) & set(stn_task)) - {"Vmin", "Vmax"}
        assert {key: rtn_task[key] for key in common_keys} == {
            key: stn_task[key] for key in common_keys
        }

    spec = DIFFICULTIES[difficulty]
    for index, (product, product_data) in enumerate(rtn["products"].items()):
        capacity = float(product_data["Xmax"]) - float(product_data["Xmin"])
        withdrawal = _total_withdrawal(rtn, product)
        assert all(float(value) <= 0.0 for value in rtn["demand"][product].values())
        assert withdrawal == pytest.approx(CAPACITY_SHARE * capacity)

        if difficulty == "m":
            assert product_data["X0"] < withdrawal
            continue

        # The smaller instances can still be served from starting stock.
        minimum_available_stock = MIN_INITIAL_UTILIZATION * capacity
        assert withdrawal < minimum_available_stock

        raw_shape = seeded_profile(
            spec.episode_horizon,
            seed=seed + 100 + index,
            mean=2.0 * spec.profile_scale + 0.2 * index,
            std=0.15 * spec.profile_scale,
            lower=0.0,
            trend=0.25 * spec.profile_scale,
        )
        expected = [
            -value * CAPACITY_SHARE * capacity / sum(raw_shape)
            for value in raw_shape
        ]
        assert list(rtn["demand"][product].values()) == pytest.approx(expected)


@pytest.mark.parametrize("family", ["rtn", "stn"])
@pytest.mark.parametrize("difficulty", SCALED_DIFFICULTIES)
def test_external_demand_is_independent_of_sampled_initial_inventory(family, difficulty):
    variants = [
        generate_seeded_config(
            family, difficulty,
            seeds={
                "physical_world": {
                    "initial_state": inventory_seed, "demand": 19, "prices": 20, "parameters": 21,
                },
                "information": {"forecast_error": 22},
            },
        )
        for inventory_seed in (0, 71)
    ]

    assert variants[0]["demand"] == variants[1]["demand"]
    assert any(
        variants[0]["products"][product]["X0"]
        != variants[1]["products"][product]["X0"]
        for product in variants[0]["products"]
    )


@pytest.mark.parametrize("family", ["rtn", "stn"])
def test_forecast_mode_does_not_change_scaled_realized_demand(family):
    generator = generate_rtn_config if family == "rtn" else generate_stn_config
    configs = {
        mode: generator(
            "m",
            seed=29,
            forecast_mode=mode,
            forecast_noise_std=0.3,
            forecast_bias=1.2,
        )
        for mode in ("deterministic", "unbiased", "biased")
    }

    assert configs["deterministic"]["demand"] == configs["unbiased"]["demand"]
    assert configs["deterministic"]["demand"] == configs["biased"]["demand"]
    assert {mode: config["forecast"]["mode"] for mode, config in configs.items()} == {
        "deterministic": "deterministic",
        "unbiased": "unbiased",
        "biased": "biased",
    }


@pytest.mark.parametrize("generator", (generate_rtn_config, generate_stn_config))
def test_medium_inventory_covers_opening_demand_but_both_products_need_production(generator):
    # Cross the initial inventory and demand draws as the seeded benchmark does.
    configs = [generator("m", seed=seed) for seed in range(32)]
    product_names = configs[0]["products"]
    for product in product_names:
        inventories = [config["products"][product]["X0"] for config in configs]
        demands = [list(config["demand"][product].values()) for config in configs]
        assert max(-sum(profile[:3]) for profile in demands) < min(inventories)
        assert max(inventories) <= min(-sum(profile) for profile in demands) / 2
        peak_periods = {tuple(sorted(np.argsort(profile)[:3])) for profile in demands}
        assert len(peak_periods) > 1


@pytest.mark.parametrize("seed", [0, 71])
@pytest.mark.parametrize(
    ("directory", "class_name", "generator"),
    [
        ("Resource Task Network", "RTNEnv", generate_rtn_config),
        ("State Task Network", "STNEnv", generate_stn_config),
    ],
)
def test_no_action_serves_scaled_demand_without_production(
    tmp_path, seed, directory, class_name, generator
):
    config = generator("xxs", seed=seed)
    path = tmp_path / f"{class_name}_xxs_{seed}.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    env_type = getattr(load_environment_module(directory), class_name)
    env = env_type("generated-demand-handcheck", config_file=str(path), device="cpu")

    try:
        env.reset(seed=seed)
        initial_inventory = {
            product: float(env.inventory[env.resources.index(product)])
            for product in env.products
        }
        total_withdrawal = {product: 0.0 for product in env.products}
        expected_inventory = {
            product: np.float32(initial_inventory[product]) for product in env.products
        }

        for period in range(env.T):
            for product in env.products:
                withdrawal = np.float32(
                    abs(float(config["demand"][product][str(period + 1)]))
                )
                total_withdrawal[product] += float(withdrawal)
                expected_inventory[product] = np.float32(
                    expected_inventory[product] - withdrawal
                )
            idle_action = np.full(env.action_space.shape, -1.0, dtype=np.float32)
            env.step(idle_action)
            for product in env.products:
                actual = float(env.inventory[env.resources.index(product)])
                rounding_bound = (
                    np.finfo(np.float32).eps
                    * max(abs(initial_inventory[product]), 1.0)
                    * (period + 1)
                )
                assert actual == pytest.approx(
                    float(expected_inventory[product]), abs=rounding_bound
                )

        assert env.env_spec_log["Rewards/unmet_penalty"] == pytest.approx(0.0)
        for product, withdrawal in total_withdrawal.items():
            assert withdrawal / initial_inventory[product] >= CAPACITY_SHARE / 0.65
    finally:
        env.close()


@pytest.mark.parametrize("family", ("rtn", "stn"))
@pytest.mark.parametrize("seed", (0, 71))
def test_medium_two_period_batch_must_start_before_shortage(family, seed):
    from environments.gymnasium_api import make_gymnasium_env

    generator = generate_rtn_config if family == "rtn" else generate_stn_config
    config = generator("m", seed=seed)
    product = "product_2"
    demand = -np.array(list(config["demand"][product].values()))
    initial_stock = config["products"][product]["X0"]
    shortage_period = int(np.flatnonzero(np.cumsum(demand) > initial_stock)[0])

    env = make_gymnasium_env(family, difficulty="m", seed=seed, forecast_mode="deterministic")
    try:
        native = env.legacy_env
        task = config["tasks"]["task_2"]
        lead = task["tau"] if family == "rtn" else task["p"][product]
        assert lead == 2
        assert lead <= shortage_period < len(demand) - lead
        # The diagonal STN coordinates pair tasks 1 and 2 with units 1 and 2.
        second_task = 1 if family == "rtn" else len(config["equipments"]) + 1

        def unmet_demand(*, start_period):
            env.reset(seed=seed)
            initial_penalty = native.env_spec_log["Rewards/unmet_penalty"]
            penalties = []
            for period in range(len(demand)):
                action = env.action_space.low.copy()
                # Task 1 serves product 1 and keeps the intermediate stocked.
                action[0] = env.action_space.high[0]
                if period >= start_period and (period - start_period) % lead == 0:
                    action[second_task] = env.action_space.high[second_task]
                env.step(action)
                penalties.append(native.env_spec_log["Rewards/unmet_penalty"] - initial_penalty)
            return penalties

        # A legal periodic batch schedule meets the entire episode's demand.
        assert unmet_demand(start_period=0)[-1] == pytest.approx(0.0, abs=1e-6)
        # Starting the same task once the shortfall becomes imminent misses
        # that delivery despite seeing the exact demand at the decision.
        late = unmet_demand(start_period=shortage_period)
        shortfall = sum(demand[:shortage_period + 1]) - initial_stock
        assert late[shortage_period - 1] == pytest.approx(0.0, abs=1e-6)
        assert late[shortage_period] == pytest.approx(
            1.5 * config["products"][product]["cost"] * shortfall, abs=1e-4
        )
    finally:
        env.close()


@pytest.mark.parametrize("difficulty", ("l", "xl", "xxl"))
def test_larger_process_demand_keeps_historical_scale(difficulty):
    spec = DIFFICULTIES[difficulty]
    for generator in (generate_rtn_config, generate_stn_config):
        config = generator(difficulty, seed=43)
        for index, product in enumerate(config["products"]):
            expected = seeded_profile(
                spec.episode_horizon,
                seed=43 + 100 + index,
                mean=2.0 * spec.profile_scale + 0.2 * index,
                std=0.15 * spec.profile_scale,
                lower=0.0,
                trend=0.25 * spec.profile_scale,
            )
            assert list(config["demand"][product].values()) == pytest.approx(
                [-value for value in expected]
            )


def test_all_generated_network_families_include_zero_penalty_threshold():
    assert generate_rtn_config("xxs", seed=5)["penalty_threshold"] == 0.0
    assert generate_stn_config("xxs", seed=5)["penalty_threshold"] == 0.0
    supply_chain = generate_supply_chain_config("xxs", seed=5)
    assert supply_chain["env_init_cfgs"]["penalty_threshold"] == 0.0
