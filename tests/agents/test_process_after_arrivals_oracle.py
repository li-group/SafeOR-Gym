"""Boundary-arrival inventory checks for RTN/STN resource-network oracles."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import numpy as np
import pyomo.environ as pyo
import pytest
from pyomo.opt import TerminationCondition

from algorithms.milp_agents import UnsupportedMILPOracleError
from algorithms.milp_agents.network_common import (
    _build_resource_model,
    _encode_plan,
    _resource_data as capture_resource_data,
    _score_resource_plan,
)
from environments.gymnasium_api import _load


def _resource_data(
    *,
    time_index: int = 0,
    horizon: int = 2,
    output_delay: int = 2,
    pending_deliveries: dict[int, dict[str, float]] | None = None,
) -> dict:
    return {
        "family": "rtn",
        "time_index": time_index,
        "horizon": horizon,
        "action_shape": (1,),
        "resources": ["product", "equipment"],
        "materials": ["product"],
        "reactants": [],
        "intermediates": [],
        "products": ["product"],
        "equipments": ["equipment"],
        "task_names": ["make"],
        "task_stoichs": [{"product": 1.0}],
        "task_equipments": [["equipment"]],
        "task_utilities": [{}],
        "task_output_delays": [{"product": output_delay}],
        "task_equipment_return_taus": [output_delay],
        "decisions": [{"task": 0, "equipment_index": None, "equipment": ["equipment"]}],
        # A small positive RTN minimum has a real idle sanitization cost, but
        # the native threshold still maps that idle action to zero production.
        "min_batch": [0.0005],
        "max_batch": [1.0],
        "inventory": {"product": 1.0, "equipment": 1.0},
        "pending_deliveries": pending_deliveries or {},
        "demand": {"product": [0.0] * horizon},
        "utility_prices": {},
        "product_prices": {"product": 1.0},
        "reactant_costs": {},
        "lower_bounds": {"product": 0.0, "equipment": 0.0},
        "upper_bounds": {"product": 1.0, "equipment": 1.0},
        "sanitization_cost_weight": 1.0,
        "cost_coefficient": 1.0,
    }


def _require_gurobi():
    solver = pyo.SolverFactory("gurobi")
    if not solver.available(exception_flag=False):
        pytest.skip("Gurobi is not available in this test environment")
    return solver


def _tiny_stn_env(tmp_path):
    config = {
        "reactants": {},
        "intermediates": {
            "buffer": {"X0": 1.0, "Xmin": 0.0, "Xmax": 1.0, "inventory_cost": 0.0}
        },
        "products": {"product": {"X0": 0.0, "Xmin": 0.0, "Xmax": 2.0, "cost": 10.0}},
        "equipments": {"equipment": {"X0": 1.0, "Xmin": 0.0, "Xmax": 1.0}},
        "tasks": {
            "make": {
                "Vmin": {"equipment": 0.5},
                "Vmax": {"equipment": 1.0},
                "n_raw": 0,
                "raws": {},
                "raw_dist": {},
                "n_prod": 1,
                "prods": {"0": "product"},
                "prod_dist": {"product": 1.0},
                "n_int_react": 1,
                "int_react": {"0": "buffer"},
                "int_react_dist": {"buffer": 1.0},
                "n_int_prod": 0,
                "int_prod": {},
                "int_prod_dist": {},
                "n_equipment": 1,
                "equipments": {"0": "equipment"},
                "n_utility": 1,
                "utilities": {"power": 0.5},
                "p": {"product": 1},
            }
        },
        "demand": {"product": {"1": 0.0, "2": -1.0}},
        "utility_costs": {"power": {"1": 2.0, "2": 2.0}},
        "forecast": {"mode": "deterministic", "forecast_horizon": 2},
    }
    path = tmp_path / "arrival-replay-stn.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    env = _load("State Task Network").STNEnv(
        "stn-arrival-replay", config_file=str(path), device="cpu"
    )
    env.reset(seed=8)
    return env


def test_resource_data_rejects_zero_output_and_return_delays():
    env = SimpleNamespace(
        t=0,
        T=1,
        task_names=["make"],
        resources=["product", "equipment"],
        materials=["product"],
        reactants=[],
        products=["product"],
        equipments=["equipment"],
        task_stoichs=[{"product": 1.0}],
        task_equipments=[["equipment"]],
        task_utilities=[{}],
        task_taus=[0],
        min_batch=np.asarray([0.0]),
        max_batch=np.asarray([1.0]),
        inventory=np.asarray([0.0, 1.0]),
        lower_bounds=np.asarray([0.0, 0.0]),
        upper_bounds=np.asarray([1.0, 1.0]),
        delayed_production_queue={},
        demand={"product": [0.0]},
        utility_costs={},
        prods_dict={"product": {"cost": 1.0}},
        raws_dict={},
        intermediates=[],
    )

    with pytest.raises(UnsupportedMILPOracleError, match="strictly positive"):
        capture_resource_data(env, "rtn")


def test_tau_two_output_due_at_terminal_blocks_early_excess_and_scores_boundary():
    solver = _require_gurobi()
    data = _resource_data(horizon=2, output_delay=2)
    model, _ = _build_resource_model(data)

    results = solver.solve(model, tee=False)
    assert results.solver.termination_condition == TerminationCondition.optimal
    assert pyo.value(model.start[0, 0]) == pytest.approx(0.0, abs=1e-7)
    plan = _encode_plan(data, model)
    assert plan[0, 0] == pytest.approx(-1.0)

    # If that first-period task were accepted, its product and equipment
    # return would both be due at T=2.  Only the product overflows.
    hypothetical = copy.deepcopy(data)
    hypothetical["sanitization_cost_weight"] = 0.0
    _reward, cost, metrics = _score_resource_plan(
        hypothetical, [[1.0], [-1.0]]
    )
    assert cost == pytest.approx(1.0)
    assert metrics["arrival_inventory_violation_cost"] == pytest.approx(1.0)
    assert metrics["terminal_arrival_inventory_violation_cost"] == pytest.approx(1.0)
    assert metrics["inventory_violation_cost"] == pytest.approx(1.0)


def test_intermediate_after_arrival_inventory_is_bounded_before_action():
    solver = _require_gurobi()
    data = _resource_data(
        horizon=2,
        output_delay=2,
        pending_deliveries={1: {"product": 1.0}},
    )
    # The second-period demand could consume the arriving unit and leave the
    # operating end inventory within capacity.  The after-arrival state at
    # that period's action boundary still exceeds capacity and is infeasible.
    data["demand"]["product"][1] = -1.0
    model, _ = _build_resource_model(data)

    results = solver.solve(model, tee=False, options={"DualReductions": 0})
    assert results.solver.termination_condition == TerminationCondition.infeasible


def test_mid_episode_score_does_not_reapply_arrival_already_in_snapshot():
    data = _resource_data(
        time_index=1,
        horizon=1,
        output_delay=2,
        # The live inventory already includes this time-1 arrival.  It must
        # not be applied again when scoring from the published s_1 snapshot.
        pending_deliveries={1: {"product": 0.25}},
    )
    data["sanitization_cost_weight"] = 0.0

    _reward, cost, metrics = _score_resource_plan(data, [[-1.0]])

    assert cost == pytest.approx(0.0)
    assert metrics["arrival_inventory_violation_cost"] == pytest.approx(0.0)
    assert metrics["terminal_arrival_inventory_violation_cost"] == pytest.approx(0.0)
    assert metrics["inventory_violation_cost"] == pytest.approx(0.0)


def test_scorer_keeps_arrival_in_inventory_for_following_native_action(tmp_path):
    env = _tiny_stn_env(tmp_path)
    try:
        product = env.products[0]
        env.delayed_production_queue.setdefault(1, []).append((product, 1.0))
        _snapshot, data = capture_resource_data(env, "stn")
        plan = np.full((2, 1), -1.0, dtype=np.float32)

        predicted_reward, predicted_cost, _metrics = _score_resource_plan(data, plan)
        native_reward = native_cost = 0.0
        first_state = None
        for k, action in enumerate(plan):
            env.step(action)
            native_reward += float(env.reward)
            native_cost += float(env.cost)
            if k == 0:
                first_state = env.inventory[env.resources.index(product)]

        # One unit was already in transit at s_0; the first action also makes
        # half a unit due at s_1. Both must survive into the second action.
        assert first_state == pytest.approx(1.5)
        assert predicted_reward == pytest.approx(native_reward, abs=1e-6)
        assert predicted_cost == pytest.approx(native_cost, abs=1e-6)
    finally:
        env.close()
