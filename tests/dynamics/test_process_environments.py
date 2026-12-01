"""Solver-free transition tests for the three small process environments.

The repository defaults are useful benchmark instances, but they are too large
to serve as arithmetic oracles.  Their effective models are:

* ASU: 168 hourly decisions, three liquid products, a five-day demand/price
  lookahead, convex combinations of five production points, and shipment only
  at the end of each day.  The micro-instance keeps the implementation's
  five-day lookahead but uses a tetrahedron of four production points, constant
  prices, and one nonzero day-one demand.
* GASU-v0: three compressors, a 31-day episode, a 30-day demand/price window,
  and daily supply equal to compressor production plus external purchase.  The
  micro-instance uses constant prices, a day-one demand of 20, and capacities
  4, 6, and 10 so exact supply and the production cost are hand-computable.
* Blending-simple: the registered ``Blending_prop_config.json`` selects two
  sources, four blenders, two products, no blender-to-blender arcs, and
  proportional illegal-action handling.  The micro-instance reduces this to
  one source, one blender, one product, one quality, and two periods.

The tests deliberately use the public base Gym classes and never call a
solver.  Blending configuration tests check that explicit file and JSON errors,
as well as malformed configuration schemas, surface to the caller.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_ROOT = REPO_ROOT / "environments" / "envs"

ASU_DIR = "Production Scheduling in Air Separation Unit (ASUEnv)"
GASU_DIR = "Integrated scheduling and maintenance (SchedMaintEnv)"
BLENDING_DIR = "Multiperiod Blending Problem(BlendingEnv)"


def _numpy(value):
    """Convert a CPU tensor or an array-like value to a NumPy array."""

    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _scalar(value):
    """Extract a Python scalar from a tensor or scalar-like value."""

    if hasattr(value, "detach"):
        return value.detach().cpu().item()
    return np.asarray(value).item()


@contextmanager
def _environment_import_path(directory_name):
    """Expose one environment's local ``utils.py`` only during import."""

    env_dir = ENV_ROOT / directory_name
    sentinel = object()
    previous_utils = sys.modules.pop("utils", sentinel)
    sys.path.insert(0, str(env_dir))
    try:
        yield env_dir
    finally:
        sys.path.remove(str(env_dir))
        sys.modules.pop("utils", None)
        if previous_utils is not sentinel:
            sys.modules["utils"] = previous_utils


def _load_process_class(directory_name, class_name):
    # Initialize the registry before exposing a family's bare ``utils`` module.
    # Otherwise a standalone test can register ASU while blending utils is cached.
    import environments  # noqa: F401

    module_name = "safeor_process_test_" + str(abs(hash(directory_name)))
    with _environment_import_path(directory_name) as env_dir:
        spec = importlib.util.spec_from_file_location(module_name, env_dir / "gym_env.py")
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load gym_env.py from {env_dir}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    return getattr(module, class_name)


@pytest.fixture()
def asu_env(fixture_root):
    cls = _load_process_class(ASU_DIR, "ASUEnv")
    return cls(
        "ASU1",
        config_file=str(fixture_root / "process" / "asu_tiny.json"),
        device="cpu",
    )


@pytest.fixture()
def gasu_env(fixture_root):
    cls = _load_process_class(GASU_DIR, "GASU")
    return cls(
        "GASU-v0",
        config_file=str(fixture_root / "process" / "gasu_tiny.json"),
        device="cpu",
    )


@pytest.fixture()
def blending_env(fixture_root):
    cls = _load_process_class(BLENDING_DIR, "BlendEnv")
    return cls(
        "Blending-simple",
        config_file=str(fixture_root / "process" / "blending_tiny.json"),
        device="cpu",
    )


def test_asu_production_is_a_convex_combination_with_hourly_cost(asu_env):
    observation, _ = asu_env.reset(seed=17)

    assert asu_env.row_liqprod == 4
    np.testing.assert_allclose(asu_env.state["demand"][:, 23], [3.0, 0.0, 0.0])
    assert asu_env.state["electricity_prices"][0] == pytest.approx(2.0)
    np.testing.assert_allclose(asu_env.state["IV"], [1.0, 0.0, 0.0])
    assert asu_env.observation_space.contains(_numpy(observation))

    # The four tetrahedron vertices average to (.25, .25, .25) when all
    # convex-combination weights are positive and equal.
    next_observation, reward, terminated, truncated, _ = asu_env.step(
        np.ones(asu_env.row_liqprod, dtype=np.float32)
    )

    np.testing.assert_allclose(asu_env.state["IV"], [1.25, 0.25, 0.25])
    # (3 * .75 + fixed 5) * electricity price 2 = 14.5.
    assert _scalar(reward) == pytest.approx(-14.5)
    assert asu_env.reward == pytest.approx(-14.5)
    assert asu_env.cost == pytest.approx(0.0)
    assert asu_env.current_hour == 1
    assert asu_env.current_day == 0
    assert not _scalar(terminated)
    assert not _scalar(truncated)

    # The next observation is one hour later: the end-of-day demand moved from
    # index 23 to index 22 in the shifted forecast.
    assert asu_env.state["demand"][0, 22] == pytest.approx(3.0)
    assert asu_env.state["demand"][0, 23] == pytest.approx(0.0)
    assert asu_env.observation_space.contains(_numpy(next_observation))


def test_asu_demand_penalty_is_deferred_until_hour_24(asu_env):
    asu_env.reset(seed=3)
    zero_action = np.zeros(asu_env.row_liqprod, dtype=np.float32)

    for _ in range(23):
        _, reward, terminated, _, _ = asu_env.step(zero_action)
        assert _scalar(reward) == pytest.approx(0.0)
        assert asu_env.cost == pytest.approx(0.0)
        assert not _scalar(terminated)

    # Day-one demand is 3 LIN and only one LIN is initially in inventory.
    _, reward, terminated, _, _ = asu_env.step(zero_action)
    assert _scalar(reward) == pytest.approx(-40.0)
    assert asu_env.reward == pytest.approx(0.0)
    assert asu_env.cost == pytest.approx(40.0)
    np.testing.assert_allclose(asu_env.state["IV"], [0.0, 0.0, 0.0])
    assert asu_env.current_day == 1
    assert asu_env.current_hour == 0
    assert not _scalar(terminated)
    # The returned state is for day two, whose demand is zero in the fixture.
    np.testing.assert_allclose(asu_env.state["demand"][:, 23], [0.0, 0.0, 0.0])


def test_asu_terminates_after_exactly_168_hourly_actions(asu_env):
    asu_env.reset(seed=5)
    zero_action = np.zeros(asu_env.row_liqprod, dtype=np.float32)

    for _ in range(asu_env.T - 1):
        _, _, terminated, _, _ = asu_env.step(zero_action)
        assert not _scalar(terminated)

    _, _, terminated, truncated, _ = asu_env.step(zero_action)
    assert _scalar(terminated)
    assert not _scalar(truncated)
    assert asu_env.current_day == 7
    assert asu_env.current_hour == 0


def test_asu_requires_a_configuration_file():
    cls = _load_process_class(ASU_DIR, "ASUEnv")
    with pytest.raises(ValueError, match="config_file must be provided"):
        cls("ASU1", device="cpu")


def test_gasu_exact_supply_has_no_demand_cost_and_uses_current_price(gasu_env):
    observation, _ = gasu_env.reset(seed=21)
    action = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float32)

    next_observation, reward, terminated, truncated, _ = gasu_env.step(action)

    # Capacities are (4, 6, 10), so production equals day-one demand 20.
    # Raw energy cost = 4*1*2 + 6*2*2 + 10*3*2 = 92.  The environment
    # reports that quantity in its documented 750-unit reward scale.
    expected_reward = -92.0 / 750.0
    assert _scalar(reward) == pytest.approx(expected_reward)
    assert gasu_env.reward == pytest.approx(expected_reward)
    assert gasu_env.cost == pytest.approx(0.0)
    assert gasu_env.current_day == 1
    assert gasu_env.state["demand"][0] == pytest.approx(7.0)
    np.testing.assert_allclose(gasu_env.state["TSLM"], [2.0, 1.0, 1.0])
    np.testing.assert_allclose(gasu_env.state["TLCM"], [0.0, 0.0, 0.0])
    assert not _scalar(terminated)
    assert not _scalar(truncated)
    assert gasu_env.observation_space.contains(_numpy(observation))
    assert gasu_env.observation_space.contains(_numpy(next_observation))


def test_gasu_demand_penalty_uses_the_current_day_and_not_the_next_day(gasu_env):
    gasu_env.reset(seed=22)
    zero_action = np.zeros(7, dtype=np.float32)

    _, first_reward, first_terminated, _, _ = gasu_env.step(zero_action)
    assert _scalar(first_reward) == pytest.approx(-10.0)
    assert gasu_env.reward == pytest.approx(0.0)
    assert gasu_env.cost == pytest.approx(10.0)  # .5 * abs(20 - 0)
    assert gasu_env.current_day == 1
    assert not _scalar(first_terminated)

    # With the default zero threshold, the second-period shortfall is charged.
    _, second_reward, second_terminated, _, _ = gasu_env.step(zero_action)
    assert _scalar(second_reward) == pytest.approx(-3.5)
    assert gasu_env.cost == pytest.approx(3.5)  # .5 * abs(7 - 0)
    assert gasu_env.current_day == 2
    assert not _scalar(second_terminated)


def test_gasu_maintenance_countdown_is_hand_computable(gasu_env):
    gasu_env.reset(seed=23)
    maintenance_of_c1 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    _, first_reward, _, _, _ = gasu_env.step(maintenance_of_c1)
    assert _scalar(first_reward) == pytest.approx(-10.0)
    # C1 starts eligible (TSLM=1, CDM=1); mttr=2 leaves one day remaining.
    assert gasu_env.state["TLCM"][0] == pytest.approx(1.0)
    assert gasu_env.state["TSLM"][0] == pytest.approx(0.0)
    assert gasu_env.state["CDM"][0] == 0

    _, second_reward, _, _, _ = gasu_env.step(maintenance_of_c1)
    assert _scalar(second_reward) == pytest.approx(-3.5)
    assert gasu_env.state["TLCM"][0] == pytest.approx(0.0)
    assert gasu_env.state["TSLM"][0] == pytest.approx(0.0)
    assert gasu_env.state["CDM"][0] == 0


def test_gasu_v0_terminates_after_exactly_31_daily_actions(gasu_env):
    gasu_env.reset(seed=24)
    zero_action = np.zeros(7, dtype=np.float32)

    for _ in range(gasu_env.T - 1):
        _, _, terminated, _, _ = gasu_env.step(zero_action)
        assert not _scalar(terminated)

    _, _, terminated, truncated, _ = gasu_env.step(zero_action)
    assert _scalar(terminated)
    assert not _scalar(truncated)
    assert gasu_env.current_day == 31


def test_gasu_requires_a_configuration_file():
    cls = _load_process_class(GASU_DIR, "GASU")
    with pytest.raises(ValueError, match="config_file must be provided"):
        cls("GASU-v0", device="cpu")


def _scaled_blending_action(env, physical_values):
    """Encode selected physical flows into the environment's [-1, 1] action."""

    raw = np.full(len(env.mapping_act), -1.0, dtype=np.float32)
    period = env.t
    for index, path in env.mapping_act:
        key = tuple(path)
        value = float(physical_values.get(key, 0.0))
        if path[0] == "tau":
            high = float(env.tau0[path[1]].get(str(period), 0.0))
        elif path[0] == "delta":
            high = float(env.delta0[path[1]].get(str(period), 0.0))
        else:
            high = float(env.MAXFLOW)
        if value != 0.0:
            assert high > 0.0, f"{key} is unavailable at period {period}"
            raw[index] = 2.0 * value / high - 1.0
    return raw


def test_blending_material_quality_and_profit_balance(blending_env):
    observation, _ = blending_env.reset(seed=31)
    assert blending_env.state["t"] == 0
    assert blending_env.state["sources_avail"]["s1"] == {"0": 2, "1": 0}
    assert blending_env.state["demands_avail"]["p1"] == {"0": 0, "1": 2}
    assert blending_env.observation_space.contains(_numpy(observation))

    buy_and_feed = _scaled_blending_action(
        blending_env,
        {("source_blend", "s1", "j1"): 2.0, ("tau", "s1"): 2.0},
    )
    first_observation, first_reward, first_terminated, _, _ = blending_env.step(buy_and_feed)

    assert _scalar(first_reward) == pytest.approx(-2.0)
    assert blending_env.cost == pytest.approx(0.0)
    assert blending_env.state["sources"]["s1"] == pytest.approx(0.0)
    assert blending_env.state["blenders"]["j1"] == pytest.approx(2.0)
    assert blending_env.state["demands"]["p1"] == pytest.approx(0.0)
    assert blending_env.state["properties"]["j1"]["q1"] == pytest.approx(0.5)
    assert blending_env.state["sources_avail"]["s1"] == {"0": 0, "1": 0}
    assert blending_env.state["demands_avail"]["p1"] == {"0": 2, "1": 0}
    assert not _scalar(first_terminated)
    assert blending_env.observation_space.contains(_numpy(first_observation))

    feed_and_sell = _scaled_blending_action(
        blending_env,
        {("blend_demand", "j1", "p1"): 2.0, ("delta", "p1"): 2.0},
    )
    second_observation, second_reward, second_terminated, truncated, _ = blending_env.step(feed_and_sell)

    # Two units sold at betaT_d=4 produce revenue 2*4=8.
    assert _scalar(second_reward) == pytest.approx(8.0)
    assert blending_env.cost == pytest.approx(0.0)
    assert blending_env.state["sources"]["s1"] == pytest.approx(0.0)
    assert blending_env.state["blenders"]["j1"] == pytest.approx(0.0)
    assert blending_env.state["demands"]["p1"] == pytest.approx(0.0)
    assert blending_env.state["properties"]["j1"]["q1"] == pytest.approx(0.0)
    assert blending_env.reward_ep == pytest.approx(6.0)
    assert blending_env.cost_ep == pytest.approx(0.0)
    assert blending_env.env_spec_log["Performances/units_bought"] == pytest.approx(2.0)
    assert blending_env.env_spec_log["Performances/units_sold"] == pytest.approx(2.0)
    # Total inventory plus cumulative sold material equals cumulative bought
    # material: 0 + 0 + 0 + 2 = 2.
    total_inventory = (
        blending_env.state["sources"]["s1"]
        + blending_env.state["blenders"]["j1"]
        + blending_env.state["demands"]["p1"]
    )
    assert total_inventory + blending_env.env_spec_log["Performances/units_sold"] == pytest.approx(
        blending_env.env_spec_log["Performances/units_bought"]
    )
    assert _scalar(second_terminated)
    assert not _scalar(truncated)
    assert blending_env.state["t"] == 2
    assert blending_env.observation_space.contains(_numpy(second_observation))


def test_blending_reset_is_deterministic(blending_env):
    first_observation, _ = blending_env.reset(seed=99)
    first_observation = _numpy(first_observation).copy()
    blending_env.step(
        _scaled_blending_action(
            blending_env,
            {("source_blend", "s1", "j1"): 2.0, ("tau", "s1"): 2.0},
        )
    )
    second_observation, _ = blending_env.reset(seed=99)

    np.testing.assert_array_equal(first_observation, _numpy(second_observation))
    assert blending_env.state["t"] == 0
    assert blending_env.reward_ep == pytest.approx(0.0)
    assert blending_env.cost_ep == pytest.approx(0.0)


def test_blending_reports_an_invalid_explicit_configuration(tmp_path):
    cls = _load_process_class(BLENDING_DIR, "BlendEnv")
    missing = Path(tmp_path) / "does-not-exist.json"
    with pytest.raises(FileNotFoundError):
        cls("Blending-simple", config_file=str(missing), device="cpu")


def test_blending_reports_invalid_explicit_json(tmp_path):
    cls = _load_process_class(BLENDING_DIR, "BlendEnv")
    invalid_json = Path(tmp_path) / "invalid.json"
    invalid_json.write_text("{ invalid json", encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        cls("Blending-simple", config_file=str(invalid_json), device="cpu")


def test_blending_does_not_hide_invalid_explicit_schema(tmp_path):
    cls = _load_process_class(BLENDING_DIR, "BlendEnv")
    invalid_schema = Path(tmp_path) / "invalid-schema.json"
    invalid_schema.write_text(json.dumps({"unexpected": {}}), encoding="utf-8")

    with pytest.raises(KeyError, match="env_init_cfgs"):
        cls("Blending-simple", config_file=str(invalid_schema), device="cpu")


def test_all_micro_fixtures_are_valid_json(fixture_root):
    for name in ("asu_tiny.json", "gasu_tiny.json", "blending_tiny.json"):
        with (fixture_root / "process" / name).open(encoding="utf-8") as stream:
            assert isinstance(json.load(stream), dict)
