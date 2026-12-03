import json
import numpy as np
import pytest

from Benchmarks.run_planning_comparison import audit_matched_rollouts, summarize
from algorithms.llm_agents.physical_unit import ActionCoordinate, build_physical_unit_policy_prompt
from environments.config_generators.planning import (
    LONG_PLANNING_CASES, PLANNING_CASES, make_planning_config, with_surplus_charge,
)
from environments.forecasting import FORECAST_VARIANT_MODES
from environments.gymnasium_api import FAMILIES, _load
from environments.seeded_configs import generate_seeded_config
from environments.seeding import SeedPlan


def test_planning_charge_keeps_a_rtn_world_fixed():
    seeds = SeedPlan.from_files(family="rtn", agent="rl").resolve(split="test", episode_index=0)
    base = generate_seeded_config("rtn", "m", seeds=seeds)
    world = make_planning_config(base, "rtn", "late_shift")
    charged = with_surplus_charge(world, "rtn", True)
    free = with_surplus_charge(world, "rtn", False)
    assert "disposal_cost" not in world["products"]["product_1"]
    assert charged["products"]["product_1"]["disposal_cost"] > 0
    assert with_surplus_charge(charged, "rtn", False) == free
    assert world["demand"] != base["demand"]


def test_supply_planning_preserves_the_generated_forecast_contract():
    seeds = SeedPlan.from_files(family="supply_chain", agent="rl").resolve(split="test", episode_index=0)
    base = generate_seeded_config("supply_chain", "m", seeds=seeds, forecast_mode="unbiased")
    world = make_planning_config(base, "supply_chain", "late_shift")
    before = base["env_init_cfgs"]["demand_parameters"]
    after = world["env_init_cfgs"]["demand_parameters"]
    for key in ("forecast_mode", "forecast_known_steps", "forecast_noise_std", "seed"):
        assert after.get(key) == before.get(key)
    assert 0.0 in after["profile"] and max(after["profile"]) > 0


@pytest.mark.parametrize("forecast_mode", ["deterministic", "unbiased"])
def test_blending_planning_cases_keep_distinct_realized_schedules_after_reset(tmp_path, forecast_mode):
    seeds = SeedPlan.from_files(family="blending", agent="rl").resolve(split="test", episode_index=0)
    base = generate_seeded_config("blending", "m", seeds=seeds, forecast_mode=forecast_mode)
    directory, class_name, env_id, _ = FAMILIES["blending"]
    peak_periods = {"staged_peaks": (4, 7), "late_shift": (6, 10)}
    for case, peaks in peak_periods.items():
        config_file = tmp_path / f"{case}.json"
        config_file.write_text(json.dumps(make_planning_config(base, "blending", case)), encoding="utf8")
        env = getattr(_load(directory), class_name)(env_id, config_file=str(config_file), device="cpu")
        try:
            for seed in (0, 1):
                env.reset(seed=seed)
                supply = env._episode_exogenous.series["source:s1"][:env.T]
                demand = env._episode_exogenous.series["demand:p1"][:env.T]
                np.testing.assert_array_equal(np.flatnonzero(supply > 1), np.array(peaks) - 2)
                np.testing.assert_array_equal(np.flatnonzero(demand > 1), peaks)
        finally:
            env.close()


def _configured_series(family, config, env):
    """Read the scenario inputs independently of the simulator's reset code."""
    def columns(schedules, names, start=1):
        return np.column_stack([
            [schedules[str(name)][str(t)] for t in range(start, start + env.T)]
            for name in names
        ])

    if family in {"rtn", "stn"}:
        return {
            "demand": columns(config["demand"], env.products),
            "utility_prices": columns(config["utility_costs"], env.exogenous_series_layout["utility_prices"]),
        }
    if family == "asu":
        return {
            "demand": [[config["demand"][str(t)][p] for p in env.products] for t in range(1, env.T + 1)],
            "price": [config["price"][str(t)]["1"] for t in range(1, env.T + 1)],
        }
    if family == "gasu":
        return {"demand": config["demand"][:env.T], "price": config["electricity_prices"][:env.T]}
    if family == "unit_commitment":
        return {
            "demand": config["UC-v0"]["deterministic_demand"],
            "production_price_profile": config["common"]["production_price_profile"],
        }

    inputs = config["env_init_cfgs"]
    if family == "supply_chain":
        profile = inputs["demand_parameters"]["profile"]
        return {"demand": np.column_stack([profile for _ in env.retailer_routes])}
    if family == "grid_storage":
        return {"demand": columns(inputs["PowerDemandAtBus"], env.Buses)}
    if family == "gtep":
        return {"demand": columns(inputs["demand"], env.regions)}
    assert family == "blending"
    return {
        f"{kind}:{name}": columns(schedules, [name], start=0)[:, 0]
        for kind, schedules in (("source", inputs["tau0"]), ("demand", inputs["delta0"]))
        for name in schedules
    }


def _assert_configured_initial_state(family, config, env):
    if family in {"rtn", "stn"}:
        resources = {
            name: data for category in ("reactants", "intermediates", "products", "equipments")
            for name, data in config[category].items()
        }
        np.testing.assert_allclose(env.inventory, [resources[name]["X0"] for name in env.resources])
        task = env.task_names.index("task_1")
        vmax = config["tasks"]["task_1"]["Vmax"]
        if family == "stn":
            for equipment, limit in vmax.items():
                assert env.max_batch[task, env.equipments.index(equipment)] == pytest.approx(limit)
        else:
            assert env.max_batch[task] == pytest.approx(vmax)
    elif family == "asu":
        np.testing.assert_allclose(env.IV, [config["IV_i"][name] for name in env.products])
    elif family == "supply_chain":
        inventory = {int(node): value for node, value in config["env_init_cfgs"]["initial_inv"].items()}
        np.testing.assert_allclose(env.I[0], [inventory.get(node, 0) for node in env.main_nodes])
    elif family == "grid_storage":
        inputs = config["env_init_cfgs"]
        np.testing.assert_allclose(env.E, [inputs["BatteryInitialCharge"][str(bus)] for bus in env.Buses])
        np.testing.assert_allclose(env.E_cap_max, [inputs["BatteryUpLimit"][str(bus)] for bus in env.Buses])
    elif family == "unit_commitment":
        common = config["common"]
        for field, value in (("p", "p0"), ("p_prev", "p0_prev"), ("RU", "RU"), ("RD", "RD")):
            np.testing.assert_allclose(getattr(env, field), common[value])
    elif family == "gasu":
        assert [unit.nominal_mttf for unit in env.compressors.values()] == [
            unit["mttf"] for unit in config["compressors"]
        ]
        assert [unit.mttr for unit in env.compressors.values()] == [
            unit["mttr"] for unit in config["compressors"]
        ]
    elif family == "gtep":
        assert env.tlcap == config["env_init_cfgs"]["tlcap"]


@pytest.mark.parametrize(
    ("family", "horizon"),
    [(family, 12) for family in FAMILIES]
    + [(family, horizon) for family in FAMILIES for horizon in (24, 48)],
)
@pytest.mark.parametrize("episode", (0, 1))
def test_planning_worlds_preserve_configured_series_at_reset(tmp_path, family, episode, horizon):
    seeds = SeedPlan.from_files(family=family, agent="rl").resolve(split="test", episode_index=episode)
    directory, class_name, env_id, _ = FAMILIES[family]
    native_type = getattr(_load(directory), class_name)
    reference = {}
    observations = {}
    cases = PLANNING_CASES if horizon == 12 else LONG_PLANNING_CASES
    for variant, mode in FORECAST_VARIANT_MODES.items():
        base = generate_seeded_config(family, "m", seeds=seeds, forecast_mode=mode)
        for case in cases:
            world = make_planning_config(base, family, case, horizon=horizon)
            for charged in (False, True):
                config = with_surplus_charge(world, family, charged)
                path = tmp_path / f"{case}-{variant}-{charged}.json"
                path.write_text(json.dumps(config), encoding="utf8")
                env = native_type(env_id, config_file=str(path), device="cpu")
                try:
                    observation, _ = env.reset(seed=seeds["information"]["forecast_error"])
                    assert env.T == horizon
                    forecast_field = {
                        "rtn": "forecast_horizon", "stn": "forecast_horizon", "asu": "forecast_horizon",
                        "supply_chain": "lookahead_horizon", "unit_commitment": "forecast_length",
                        "blending": "window_len", "gtep": "window_len", "gasu": "state_horizon",
                        "grid_storage": "DemandForecastHorizon",
                    }[family]
                    assert getattr(env, forecast_field) == 4
                    _assert_configured_initial_state(family, config, env)
                    truth = getattr(env, "exogenous", None) or getattr(env, "exogenous_data", None)
                    if truth is None:
                        truth = env._episode_exogenous
                    expected = _configured_series(family, config, env)
                    assert set(truth.series) == set(expected)
                    realized = {name: series[:env.T] for name, series in truth.series.items()}
                    for name, values in realized.items():
                        np.testing.assert_allclose(values, expected[name], rtol=1e-6, atol=1e-7, err_msg=name)
                        if case in reference:
                            np.testing.assert_array_equal(values, reference[case][name])
                    reference.setdefault(case, realized)
                    visible = np.asarray(observation)
                    if charged:
                        np.testing.assert_array_equal(visible, observations[case, variant])
                    else:
                        observations[case, variant] = visible.copy()
                finally:
                    env.close()
    for index, case in enumerate(cases):
        for other in cases[index + 1:]:
            assert any(not np.array_equal(values, reference[other][name])
                       for name, values in reference[case].items())
    if horizon > 12:
        demand = next(values for name, values in reference["medium"].items() if name.startswith("demand"))
        assert not np.array_equal(demand[:12], demand[12:24])


def test_supply_planning_uses_independent_world_seeds():
    plan = SeedPlan.from_files(family="supply_chain", agent="rl")
    seeds = plan.resolve(split="test", episode_index=0)
    other = plan.resolve(split="test", episode_index=1)

    def inputs(world_seeds):
        base = generate_seeded_config("supply_chain", "m", seeds=world_seeds)
        scenario = make_planning_config(base, "supply_chain", "staged_peaks")["env_init_cfgs"]
        return scenario["initial_inv"], scenario["demand_parameters"]["profile"]

    stock, demand = inputs(seeds)
    for role, expected_change in (("initial_state", (True, False)), ("demand", (False, True))):
        changed = {
            **seeds, "physical_world": {**seeds["physical_world"], role: other["physical_world"][role]},
        }
        new_stock, new_demand = inputs(changed)
        assert (new_stock != stock, new_demand != demand) == expected_change


def test_planning_summary_uses_complete_matched_pairs():
    identity = {"family": "rtn", "case": "late_shift", "forecast_variant": "deterministic",
                "policy": "rolling_milp", "episode": 3, "status": "passed",
                "world_sha256": "world", "initial_observation_sha256": "initial"}
    metrics = {"reward": 5, "safety_cost": 0, "unmet_demand": 2,
               "surplus_charge": 0, "runtime_seconds": 1}
    off = dict(identity, charged=False, metrics=metrics)
    on = dict(identity, charged=True, metrics=dict(metrics, reward=4, surplus_charge=1))
    failed = dict(on, episode=4, status="failed", error="solve limit")
    groups, failures = summarize([off, on, failed])
    assert groups[0]["paired"] == 1
    assert groups[0]["attempted"] == 2
    assert groups[0]["metrics"]["reward"]["delta_mean"] == -1
    assert failures[0]["error"] == "solve limit"
    with pytest.raises(ValueError, match="identical scenarios"):
        summarize([off, dict(on, initial_observation_sha256="other")])

    second_policy = dict(on, policy="qwen")
    audit_matched_rollouts([on, second_policy])
    with pytest.raises(ValueError, match="different scenarios or observations"):
        audit_matched_rollouts([on, dict(second_policy, world_sha256="other")])


def test_planning_qwen_prompt_can_expose_only_the_public_charge():
    charge = {"rate": 0.25, "per_unit_of": "finished goods left at the episode end"}
    prompt = build_physical_unit_policy_prompt(
        "rtn", {"t": 0}, [ActionCoordinate("batch", "unit", 0, 1, -1, 1)],
        ordered_response=True, operating_charge=charge,
    )
    assert '"operating_charge":' in prompt
    assert json.dumps(charge, separators=(",", ":")) in prompt
