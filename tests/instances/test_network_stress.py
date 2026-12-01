import json

import pytest

from Benchmarks.run_network_stress import replay
from environments.config_generators.network import generate_rtn_config, generate_stn_config
from environments.config_generators.network_stress import STRESS_SCENARIOS, make_network_stress_config


@pytest.mark.parametrize("generator", (generate_rtn_config, generate_stn_config))
def test_stress_configs_are_reproducible_and_leave_the_caller_intact(generator):
    base = generator("m", seed=13, forecast_mode="deterministic")
    original = json.dumps(base, sort_keys=True)
    for case in STRESS_SCENARIOS:
        for level in (1, 2, 3):
            stressed = make_network_stress_config(base, case, level=level)
            assert stressed == make_network_stress_config(base, case, level=level)
            assert stressed["forecast"] == base["forecast"]
            assert set(stressed["tasks"]) == set(base["tasks"])
            assert all(len(demand) == 12 for demand in stressed["demand"].values())
    assert json.dumps(base, sort_keys=True) == original


@pytest.mark.parametrize(("family", "generator"),
                         (("rtn", generate_rtn_config), ("stn", generate_stn_config)))
def test_periodic_production_pays_for_unsold_stock_on_a_closed_market(tmp_path, family, generator):
    config = make_network_stress_config(
        generator("m", seed=13, forecast_mode="deterministic"), "closed_market",
    )
    path = tmp_path / "stress.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    periodic = replay(family, "deterministic", "closed_market", 1, 0, "periodic",
                      config, path, "gurobi_direct", 20)
    idle = replay(family, "deterministic", "closed_market", 1, 0, "idle",
                  config, path, "gurobi_direct", 20)
    assert periodic["status"] == idle["status"] == "passed"
    assert periodic["reward_components"]["revenue"] == 0.0
    assert periodic["unmet_units"] == idle["unmet_units"] == 0.0
    assert periodic["reward"] < idle["reward"] == 0.0
    assert sum(periodic["ending_product_stock"]) > sum(idle["ending_product_stock"])


@pytest.mark.parametrize("mode", ("deterministic", "unbiased"))
def test_cancelled_order_and_price_spike_share_the_initial_information(tmp_path, mode):
    base = generate_rtn_config("m", seed=13, forecast_mode=mode)
    path = tmp_path / "stress.json"
    outcomes = []
    for case in ("price_spike", "cancelled_order"):
        config = make_network_stress_config(base, case, level=2)
        path.write_text(json.dumps(config), encoding="utf-8")
        outcomes.append(replay("rtn", mode, case, 2, 0, "idle", config, path,
                               "gurobi_direct", 20))
    surge, cancelled = outcomes
    assert surge["status"] == cancelled["status"] == "passed"
    assert surge["initial_observation"] == cancelled["initial_observation"]
    assert surge["unmet_units"] == pytest.approx(8.0)
    assert cancelled["unmet_units"] == 0.0
