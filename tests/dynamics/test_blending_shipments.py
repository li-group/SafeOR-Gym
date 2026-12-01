"""Focused three-period shipment checks for the native Blending environment."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch as th

from environments.gymnasium_api import _load


FIXTURE_ROOT = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "diagnostic_scenarios"
    / "blending"
)
ATOL = 1e-5


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _make_env(
    tmp_path: Path,
    fixture_name: str,
    *,
    supply=None,
    demand=None,
    quality_bounds: tuple[float, float] | None = None,
):
    expected_path = FIXTURE_ROOT / f"{fixture_name}.expected.json"
    config_path = FIXTURE_ROOT / f"{fixture_name}.json"
    expected = _read_json(expected_path)
    config = _read_json(config_path)
    fields = config["env_init_cfgs"]

    if supply is not None:
        fields["tau0"]["s1"]["0"] = supply
        fields["benchmark"]["supply_profile"] = [supply, 0, 0, 0]
    if demand is not None:
        fields["delta0"]["p1"]["2"] = demand
        fields["delta0"]["p1"]["3"] = demand
        fields["benchmark"]["demand_profile"] = [0, 0, demand, demand]
    if quality_bounds is not None:
        lower, upper = quality_bounds
        fields["sigma_lb"]["p1"]["q1"] = lower
        fields["sigma_ub"]["p1"]["q1"] = upper

    assert expected["reset_seed"] == 17
    assert expected["horizon"] == 3
    probe_path = tmp_path / f"{fixture_name}_shipment_probe.json"
    probe_path.write_text(json.dumps(config), encoding="utf-8")

    module = _load(expected["directory"])
    env_type = getattr(module, expected["class_name"])
    env = env_type(
        expected["env_id"],
        config_file=str(probe_path),
        **expected["env_kwargs"],
    )
    env.reset(seed=expected["reset_seed"])
    assert env.T == 3
    return env


def _prepare_off_spec_batch(env) -> None:
    env.step(np.asarray([-1, -1, 1, -1], dtype=np.float32))
    env.step(np.asarray([1, -1, -1, -1], dtype=np.float32))
    assert env.state["blenders"]["j1"] == pytest.approx(1, abs=ATOL)
    assert env.state["properties"]["j1"]["q1"] == pytest.approx(2, abs=ATOL)


def _scalar(value) -> float:
    return value.detach().cpu().item() if hasattr(value, "detach") else float(value)


@pytest.mark.parametrize(
    "quality_bounds",
    [(0.0, 1.0), (0.4, 0.6)],
    ids=["zero-lower-bound", "positive-lower-bound"],
)
def test_valid_full_withdrawal_has_no_quality_cost(
    tmp_path: Path,
    quality_bounds: tuple[float, float],
) -> None:
    env = _make_env(
        tmp_path,
        "purchase_required_three_period",
        quality_bounds=quality_bounds,
    )
    try:
        env.step(np.asarray([-1, -1, 1, -1], dtype=np.float32))
        env.step(np.asarray([1, -1, -1, -1], dtype=np.float32))
        _, reward, terminated, truncated, info = env.step(
            np.asarray([-1, 1, -1, 1], dtype=np.float32)
        )

        assert _scalar(reward) == pytest.approx(9.5, abs=ATOL)
        assert env.cost == pytest.approx(0, abs=ATOL)
        assert info["pen_tracker"]["Penalties/Q"] == pytest.approx(0, abs=ATOL)
        assert env.state["blenders"]["j1"] == pytest.approx(0, abs=ATOL)
        assert env.state["properties"]["j1"]["q1"] == pytest.approx(0, abs=ATOL)
        assert _scalar(terminated)
        assert not _scalar(truncated)
    finally:
        env.close()


@pytest.mark.parametrize(
    ("availability", "normalized_outflow", "expected_reward", "remaining_blend"),
    [(0.5, 0, 1.5, 0.5), (1.0, 1, 3.0, 0.0)],
    ids=["partial", "full"],
)
def test_off_spec_partial_and_full_shipments_charge_same_quality_cost(
    tmp_path: Path,
    availability: float,
    normalized_outflow: float,
    expected_reward: float,
    remaining_blend: float,
) -> None:
    env = _make_env(
        tmp_path,
        "retained_off_spec_quality",
        demand=availability,
    )
    try:
        _prepare_off_spec_batch(env)
        _, _, terminated, truncated, info = env.step(
            np.asarray([-1, normalized_outflow, -1, 1], dtype=np.float32)
        )

        assert env.reward == pytest.approx(expected_reward, abs=ATOL)
        assert env.cost == pytest.approx(env.Q, abs=ATOL)
        assert info["pen_tracker"]["Penalties/Q"] == pytest.approx(env.Q, abs=ATOL)
        assert env.state["blenders"]["j1"] == pytest.approx(remaining_blend, abs=ATOL)
        assert env.state["demands"]["p1"] == pytest.approx(0, abs=ATOL)
        assert _scalar(terminated)
        assert not _scalar(truncated)
    finally:
        env.close()


def test_off_spec_stock_without_outflow_has_no_quality_cost(tmp_path: Path) -> None:
    env = _make_env(tmp_path, "retained_off_spec_quality")
    try:
        _prepare_off_spec_batch(env)
        _, reward, terminated, truncated, info = env.step(
            np.asarray([-1, -1, -1, -1], dtype=np.float32)
        )

        assert _scalar(reward) == pytest.approx(0, abs=ATOL)
        assert env.cost == pytest.approx(0, abs=ATOL)
        assert info["pen_tracker"]["Penalties/Q"] == pytest.approx(0, abs=ATOL)
        assert env.state["blenders"]["j1"] == pytest.approx(1, abs=ATOL)
        assert env.state["properties"]["j1"]["q1"] == pytest.approx(2, abs=ATOL)
        assert _scalar(terminated)
        assert not _scalar(truncated)
    finally:
        env.close()


def test_sanitized_attempted_outflow_has_no_quality_cost(tmp_path: Path) -> None:
    env = _make_env(tmp_path, "retained_off_spec_quality", supply=0.5)
    try:
        env.step(np.asarray([-1, -1, 1, -1], dtype=np.float32))
        env.step(np.asarray([0, -1, -1, -1], dtype=np.float32))
        assert env.state["blenders"]["j1"] == pytest.approx(0.5, abs=ATOL)
        assert env.state["properties"]["j1"]["q1"] == pytest.approx(2, abs=ATOL)

        _, _, terminated, truncated, info = env.step(
            np.asarray([-1, 1, -1, -1], dtype=np.float32)
        )

        # The one-unit request exceeds the half-unit inventory and is disabled.
        assert env.cost == pytest.approx(15, abs=ATOL)
        assert info["pen_tracker"]["Penalties/Q"] == pytest.approx(0, abs=ATOL)
        assert env.state["blenders"]["j1"] == pytest.approx(0.5, abs=ATOL)
        assert env.state["properties"]["j1"]["q1"] == pytest.approx(2, abs=ATOL)
        assert _scalar(terminated)
        assert not _scalar(truncated)
    finally:
        env.close()


@pytest.mark.parametrize("input_kind", ["numpy-int64", "torch-int64"])
def test_fractional_supply_purchase_flow_and_sale_preserve_half_units(
    tmp_path: Path,
    input_kind: str,
) -> None:
    env = _make_env(
        tmp_path,
        "purchase_required_three_period",
        supply=0.5,
        demand=0.5,
    )
    try:
        purchase = [-1, -1, 1, -1]
        if input_kind == "numpy-int64":
            purchase_action = np.asarray(purchase, dtype=np.int64)
        else:
            purchase_action = th.tensor(purchase, dtype=th.int64)

        _, purchase_reward, terminated, truncated, _ = env.step(purchase_action)
        assert _scalar(purchase_reward) == pytest.approx(-2.5, abs=ATOL)
        assert env.state["sources"]["s1"] == pytest.approx(0.5, abs=ATOL)
        assert env.pens_step["Performances/units_bought"] == pytest.approx(0.5, abs=ATOL)
        assert np.issubdtype(env.action_low.dtype, np.floating)
        assert np.issubdtype(env.action_high.dtype, np.floating)
        assert env.action_high[2] == pytest.approx(0.5, abs=ATOL)
        assert not _scalar(terminated)
        assert not _scalar(truncated)

        _, flow_reward, terminated, truncated, _ = env.step(
            np.asarray([0, -1, -1, -1], dtype=np.float32)
        )
        assert _scalar(flow_reward) == pytest.approx(-0.25, abs=ATOL)
        assert env.state["sources"]["s1"] == pytest.approx(0, abs=ATOL)
        assert env.state["blenders"]["j1"] == pytest.approx(0.5, abs=ATOL)
        assert env.state["properties"]["j1"]["q1"] == pytest.approx(0.5, abs=ATOL)
        assert not _scalar(terminated)
        assert not _scalar(truncated)

        _, sale_reward, terminated, truncated, _ = env.step(
            np.asarray([-1, 0, -1, 1], dtype=np.float32)
        )
        assert _scalar(sale_reward) == pytest.approx(4.75, abs=ATOL)
        assert env.action_high[3] == pytest.approx(0.5, abs=ATOL)
        assert env.state["blenders"]["j1"] == pytest.approx(0, abs=ATOL)
        assert env.state["demands"]["p1"] == pytest.approx(0, abs=ATOL)
        assert env.pens_step["Performances/units_sold"] == pytest.approx(0.5, abs=ATOL)
        assert env.cost == pytest.approx(0, abs=ATOL)
        assert _scalar(terminated)
        assert not _scalar(truncated)
    finally:
        env.close()
