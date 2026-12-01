"""Contracts for RTN/STN generated demand scales and paired data."""

from __future__ import annotations

import json

import numpy as np
import pytest

from conftest import load_environment_module
from environments.config_generators import network
from environments.config_generators.base import DIFFICULTIES
from environments.config_generators.network import (
    generate_rtn_config,
    generate_stn_config,
    generate_supply_chain_config,
    seeded_profile,
)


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

        # The minimum configured starting-stock utilization is 35%, so 25%
        # of capacity remains feasible even when no process task is run.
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
def test_external_demand_is_independent_of_sampled_initial_inventory(
    monkeypatch, family, difficulty
):
    original = network.seeded_initial_inventory
    generator = generate_rtn_config if family == "rtn" else generate_stn_config
    variants = []

    for utilization in ((0.35, 0.35), (0.65, 0.65)):
        def fixed_inventory(bounds, seed=0, *, _utilization=utilization):
            return original(bounds, seed=seed, utilization=_utilization)

        monkeypatch.setattr(network, "seeded_initial_inventory", fixed_inventory)
        variants.append(generator(difficulty, seed=19))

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


def test_medium_demand_stays_below_minimum_stock_across_seed_sweep():
    for seed in range(32):
        for generator in (generate_rtn_config, generate_stn_config):
            config = generator("m", seed=seed)
            for product, product_data in config["products"].items():
                capacity = float(product_data["Xmax"]) - float(product_data["Xmin"])
                minimum_available_stock = MIN_INITIAL_UTILIZATION * capacity
                assert _total_withdrawal(config, product) < minimum_available_stock


@pytest.mark.parametrize("difficulty", ["xxs", "m"])
@pytest.mark.parametrize("seed", [0, 71])
@pytest.mark.parametrize(
    ("directory", "class_name", "generator"),
    [
        ("Resource Task Network", "RTNEnv", generate_rtn_config),
        ("State Task Network", "STNEnv", generate_stn_config),
    ],
)
def test_no_action_serves_scaled_demand_without_production(
    tmp_path, difficulty, seed, directory, class_name, generator
):
    config = generator(difficulty, seed=seed)
    path = tmp_path / f"{class_name}_{difficulty}_{seed}.json"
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
