"""Shipment-quality regressions for the blending full-horizon oracle."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pyomo.core.expr.visitor import identify_variables

from algorithms.milp_agents import BlendingMILPAgent
from environments.gymnasium_api import _load


FIXTURE_ROOT = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "diagnostic_scenarios"
    / "blending"
)
DIRECTORY = "Multiperiod Blending Problem(BlendingEnv)"


def _blending_data(tmp_path: Path, fixture_name: str):
    config_path = FIXTURE_ROOT / f"{fixture_name}.json"
    expected_path = FIXTURE_ROOT / f"{fixture_name}.expected.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    expected = json.loads(expected_path.read_text(encoding="utf-8"))
    assert expected["directory"] == DIRECTORY

    probe_path = tmp_path / f"{fixture_name}_oracle_probe.json"
    probe_path.write_text(json.dumps(config), encoding="utf-8")
    module = _load(DIRECTORY)
    env_type = getattr(module, expected["class_name"])
    env = env_type(
        expected["env_id"],
        config_file=str(probe_path),
        **expected["env_kwargs"],
    )
    try:
        env.reset(seed=expected["reset_seed"])
        return BlendingMILPAgent(env)._capture_snapshot()[1]
    finally:
        env.close()


def _purchase_transfer_full_shipment(data):
    def empty_step():
        return {
            "source": {tuple(arc): 0.0 for arc in data["source_arcs"]},
            "blend": {tuple(arc): 0.0 for arc in data["blend_arcs"]},
            "demand": {tuple(arc): 0.0 for arc in data["demand_arcs"]},
            "buy": {source: 0.0 for source in data["sources"]},
            "sell": {product: 0.0 for product in data["demands"]},
        }

    plan = [empty_step() for _ in range(3)]
    plan[0]["buy"]["s1"] = 1.0
    plan[1]["source"][("s1", "j1")] = 1.0
    plan[2]["demand"][("j1", "p1")] = 1.0
    plan[2]["sell"]["p1"] = 1.0
    return plan


def test_full_withdrawal_scores_shipped_off_spec_quality_before_empty_reset(tmp_path):
    data = _blending_data(tmp_path, "retained_off_spec_quality")
    plan = _purchase_transfer_full_shipment(data)

    reward, cost = BlendingMILPAgent._independently_score(data, plan)

    assert reward == pytest.approx(2.0)
    assert cost == pytest.approx(10.0)


def test_full_withdrawal_of_valid_quality_has_no_cost_after_empty_reset(tmp_path):
    data = _blending_data(tmp_path, "delayed_purchase_transfer_sale")
    plan = _purchase_transfer_full_shipment(data)

    reward, cost = BlendingMILPAgent._independently_score(data, plan)

    assert reward == pytest.approx(2.0)
    assert cost == pytest.approx(0.0)


def test_quality_sales_constraints_use_predecision_quality(tmp_path):
    data = _blending_data(tmp_path, "delayed_purchase_transfer_sale")
    model = BlendingMILPAgent._build_model(data)

    for period in range(data["horizon"]):
        for offset in (1, 2):
            constraint = model.QualitySales[2 * period + offset]
            quality_indices = {
                variable.index()
                for variable in identify_variables(constraint.body)
                if variable.parent_component() is model.q
            }
            assert quality_indices == {("j1", "q1", period)}
