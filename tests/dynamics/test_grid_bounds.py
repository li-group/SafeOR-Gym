"""Grid observation-bound penalty and repair checks."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import load_environment_module


@pytest.fixture()
def grid_module():
    return load_environment_module("Grid Integrated Energy Storage (GridStorageEnv)")


def _bound_checker(env_type, categories, threshold=0.0):
    low = []
    high = []
    observation = []
    mapping = []
    for category, lower, upper, below, above, _phi in categories:
        index = len(observation)
        low.append(lower)
        high.append(upper)
        observation.extend([below, above])
        low.append(lower)
        high.append(upper)
        mapping.extend(
            [
                (index, [category, "lower"]),
                (index + 1, [category, "upper"]),
            ]
        )

    penalties = {}
    for category, *_ in categories:
        log_category = "SOC" if category == "soc" else category
        for side in ("below lower", "above upper"):
            penalties[f"Total penalty: {log_category} {side}"] = 0.0
            penalties[f"Num {log_category} {side}"] = 0

    checker = SimpleNamespace(
        observation_space=SimpleNamespace(
            low=np.asarray(low, dtype=float), high=np.asarray(high, dtype=float)
        ),
        mapping_obs=mapping,
        phi={
            "soc": 2.0,
            "theta_obs": 3.0,
            "flow_ratio": 4.0,
            "slack": 5.0,
        },
        penalty_threshold=threshold,
        pens_step=penalties,
    )
    clipped, cost = env_type.check_obs_bounds_cost(
        checker, np.asarray(observation, dtype=float)
    )
    return checker, clipped, cost


def test_all_penalized_observation_categories_use_mapping_paths(grid_module):
    categories = [
        ("soc", 0.0, 1.0, -0.25, 1.25, 2.0),
        ("theta", -1.0, 1.0, -1.5, 1.25, 3.0),
        ("flow_ratio", -1.0, 1.0, -1.25, 1.5, 4.0),
        ("slack", 0.0, 100.0, -2.0, 102.0, 5.0),
    ]

    checker, clipped, cost = _bound_checker(
        grid_module.BatteryOperationEnv, categories
    )

    np.testing.assert_allclose(
        clipped,
        [0.0, 1.0, -1.0, 1.0, -1.0, 1.0, 0.0, 100.0],
    )
    assert cost == pytest.approx(26.25)
    for category, *_ in categories:
        log_category = "SOC" if category == "soc" else category
        assert checker.pens_step[f"Num {log_category} below lower"] == 1
        assert checker.pens_step[f"Num {log_category} above upper"] == 1


def test_threshold_gates_full_penalty_and_count_but_not_clipping(grid_module):
    categories = [("soc", 0.0, 1.0, -0.25, 1.75, 2.0)]

    checker, clipped, cost = _bound_checker(
        grid_module.BatteryOperationEnv, categories, threshold=0.5
    )

    np.testing.assert_array_equal(clipped, [0.0, 1.0])
    assert cost == pytest.approx(1.5)  # full 0.75 excess times phi=2
    assert checker.pens_step["Num SOC below lower"] == 0
    assert checker.pens_step["Num SOC above upper"] == 1


def test_positive_threshold_does_not_disable_action_repair(grid_module):
    checker = SimpleNamespace(
        amin=np.array([0.0]),
        amax=np.array([1.0]),
        G=1,
        N=0,
        phi={
            "power": 3.0,
            "charge": 1.0,
            "discharge": 1.0,
            "shed": 1.0,
            "theta_act": 1.0,
        },
        penalty_threshold=0.5,
        pens_step={
            "Total penalty: power below lower": 0.0,
            "Num power below lower": 0,
        },
    )

    repaired, cost = grid_module.BatteryOperationEnv.sanitize_action(
        checker, np.array([-4.0], dtype=np.float32)
    )

    np.testing.assert_array_equal(repaired, [0.0])
    assert cost == pytest.approx(4.5)  # full 1.5 action excess times phi=3
    assert checker.pens_step["Num power below lower"] == 1


def test_penalty_threshold_defaults_validates_and_can_come_from_config(
    grid_module, fixture_root, tmp_path
):
    base_config = fixture_root / "energy" / "grid_one_bus.json"
    env_type = grid_module.BatteryOperationEnv
    default_env = env_type("Battery-v0", config_file=str(base_config), device="cpu")
    assert default_env.penalty_threshold == 0.0

    config_data = json.loads(base_config.read_text(encoding="utf-8"))
    config_data["env_init_cfgs"]["penalty_threshold"] = 0.25
    config_path = tmp_path / "grid_threshold.json"
    config_path.write_text(json.dumps(config_data), encoding="utf-8")
    configured_env = env_type("Battery-v0", config_file=str(config_path), device="cpu")
    assert configured_env.penalty_threshold == 0.25

    config_data["penalty_threshold"] = 0.5
    config_path.write_text(json.dumps(config_data), encoding="utf-8")
    root_threshold_env = env_type(
        "Battery-v0", config_file=str(config_path), device="cpu"
    )
    explicit_threshold_env = env_type(
        "Battery-v0",
        config_file=str(config_path),
        device="cpu",
        penalty_threshold=0.75,
    )
    assert root_threshold_env.penalty_threshold == 0.5
    assert explicit_threshold_env.penalty_threshold == 0.75

    config_data.pop("penalty_threshold")
    config_data["env_init_cfgs"].pop("penalty_threshold")
    config_data["env_init_cfgs"]["benchmark"] = {"penalty_threshold": 0.4}
    config_path.write_text(json.dumps(config_data), encoding="utf-8")
    benchmark_threshold_env = env_type(
        "Battery-v0", config_file=str(config_path), device="cpu"
    )
    assert benchmark_threshold_env.penalty_threshold == 0.4

    with pytest.raises(ValueError, match="finite nonnegative number"):
        env_type(
            "Battery-v0",
            config_file=str(base_config),
            device="cpu",
            penalty_threshold=-0.1,
        )


@pytest.mark.parametrize(
    ("discharge", "charge", "expected_energy", "expected_soc", "category"),
    [
        (1.0, -1.0, -5.0, -0.5, "SOC below lower"),
        (-1.0, 1.0, 15.0, 1.5, "SOC above upper"),
    ],
)
def test_real_step_returns_raw_soc_that_matches_internal_energy(
    grid_module,
    fixture_root,
    discharge,
    charge,
    expected_energy,
    expected_soc,
    category,
):
    env = grid_module.BatteryOperationEnv(
        "Battery-v0",
        config_file=str(fixture_root / "energy" / "grid_one_bus.json"),
        device="cpu",
    )
    env.reset(seed=2)
    action = np.array([0.0, charge, discharge, -1.0], dtype=np.float32)

    observation, _reward, _terminated, _truncated, info = env.step(action)

    assert env.E[0] == pytest.approx(expected_energy)
    assert env.state["soc"][1] == pytest.approx(expected_soc)
    assert float(observation[0]) == pytest.approx(expected_soc)
    assert info["raw_observation"][0] == pytest.approx(expected_soc)
    assert info["clipped_observation_preview"][0] == pytest.approx(
        np.clip(expected_soc, 0.0, 1.0)
    )
    assert env.observation_space.contains(observation.cpu().numpy())
    assert env.pens_step[f"Num {category}"] == 1
    assert not env.safety_observation_low.flags.writeable
    assert not env.safety_observation_high.flags.writeable


def test_multiline_safety_bounds_follow_flattened_mapping_and_line_caps(
    grid_module, fixture_root, tmp_path
):
    config_data = json.loads(
        (fixture_root / "energy" / "grid_one_bus.json").read_text(encoding="utf-8")
    )
    config = config_data["env_init_cfgs"]
    config.update(
        {
            "Buses": [1, 2, 3],
            "TransmissionLines": [[1, 2], [2, 3]],
            "LineSusceptance": {"(1, 2)": 1.0, "(2, 3)": 1.0},
            "LinePowerFlowLimit": {"(1, 2)": 3.0, "(2, 3)": 8.0},
            "LineUpperVoltageAngle": {"(1, 2)": 0.3, "(2, 3)": 0.3},
            "LineLowerVoltageAngle": {"(1, 2)": -0.3, "(2, 3)": -0.3},
            "PowerDemandAtBus": {
                "1": {"1": 5.0, "2": 7.0},
                "2": {"1": 3.0, "2": 4.0},
                "3": {"1": 2.0, "2": 3.0},
            },
            "BatteryLowLimit": {"1": 0.0, "2": 0.0, "3": 0.0},
            "BatteryUpLimit": {"1": 10.0, "2": 20.0, "3": 40.0},
            "BatteryInitialCharge": {"1": 5.0, "2": 5.0, "3": 10.0},
            "LowerBatteryChargeRate": {"1": 0.0, "2": 0.0, "3": 0.0},
            "UpperBatteryChargeRate": {"1": 10.0, "2": 10.0, "3": 10.0},
            "LowerBatteryDischargeRate": {"1": 0.0, "2": 0.0, "3": 0.0},
            "UpperBatteryDischargeRate": {"1": 10.0, "2": 10.0, "3": 10.0},
        }
    )
    config_path = tmp_path / "grid_multiline.json"
    config_path.write_text(json.dumps(config_data), encoding="utf-8")

    env = grid_module.BatteryOperationEnv(
        "Battery-v0", config_file=str(config_path), device="cpu"
    )
    observation, _info = env.reset(seed=4)
    flat_observation = observation.cpu().numpy()

    assert len(env.safety_observation_low) == len(flat_observation)
    assert len(env.safety_observation_high) == len(flat_observation)
    assert env.observation_space.shape == flat_observation.shape
    assert env.observation_space.contains(flat_observation)

    bounds_by_path = {
        tuple(path): (env.safety_observation_low[index], env.safety_observation_high[index])
        for index, path in env.mapping_obs
    }
    for line, limit in (((1, 2), 3.0), ((2, 3), 8.0)):
        low, high = bounds_by_path[("flow", str(line))]
        assert low == pytest.approx(-limit)
        assert high == pytest.approx(limit)

    assert bounds_by_path[("soc", "1")] == pytest.approx((0.0, 1.0))
    assert bounds_by_path[("soc", "2")] == pytest.approx((0.0, 1.0))
    assert bounds_by_path[("soc", "3")] == pytest.approx((0.0, 1.0))


def test_balance_penalty_threshold_gates_cost_without_changing_physics(
    grid_module, fixture_root
):
    env = grid_module.BatteryOperationEnv(
        "Battery-v0",
        config_file=str(fixture_root / "energy" / "grid_one_bus.json"),
        device="cpu",
        penalty_threshold=0.5,
    )
    env.reset(seed=2)
    action = np.array([0.0, -1.0, -0.95, -1.0], dtype=np.float32)

    _observation, _reward, _terminated, _truncated, _info = env.step(action)

    assert env.E[0] == pytest.approx(4.75)
    assert env.cost == pytest.approx(0.0)
