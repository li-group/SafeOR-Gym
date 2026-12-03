"""Native RTN/STN purchase ledgers persist across episode resets."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from environments.gymnasium_api import _load


FIXTURE_ROOT = Path(__file__).resolve().parents[1] / "fixtures" / "diagnostic_scenarios"
PURCHASE_CASES = (
    ("rtn", "implicit_reactant_purchase_tau2"),
    ("stn", "implicit_reactant_purchase_tau2"),
)
ATOL = 1e-5


@pytest.mark.parametrize("family,name", PURCHASE_CASES, ids=("rtn", "stn"))
def test_purchase_ledger_is_cumulative_across_native_reset(family: str, name: str) -> None:
    expected_path = FIXTURE_ROOT / family / f"{name}.expected.json"
    config_path = expected_path.with_name(f"{name}.json")
    metadata = json.loads(expected_path.read_text(encoding="utf-8"))
    module = _load(metadata["directory"])
    environment_type = getattr(module, metadata["class_name"])
    environment = environment_type(
        metadata["env_id"],
        config_file=str(config_path),
        **metadata["env_kwargs"],
    )

    try:
        environment.reset(seed=17)
        assert environment.t == 0
        np.testing.assert_allclose(
            environment.inventory,
            np.asarray([0.0, 0.0, 1.0]),
            atol=ATOL,
            rtol=0.0,
        )
        purchase_rewards = []
        for values in ([1], [-1], [-1]):
            environment.step(np.asarray(values, dtype=np.float32))
            purchase_rewards.append(float(environment.reward))

        assert sum(purchase_rewards) == pytest.approx(4.0, abs=ATOL)
        first_reactant_ledger = environment.env_spec_log["Rewards/reactant_penalty"]
        first_utility_ledger = environment.env_spec_log["Rewards/utility_cost"]
        assert first_reactant_ledger == pytest.approx(-5.0, abs=ATOL)
        assert first_utility_ledger == pytest.approx(1.0, abs=ATOL)

        environment.reset(seed=17)
        assert environment.t == 0
        assert environment.reward == pytest.approx(0.0, abs=ATOL)
        np.testing.assert_allclose(
            environment.inventory,
            np.asarray([0.0, 0.0, 1.0]),
            atol=ATOL,
            rtol=0.0,
        )

        idle_rewards = []
        idle_costs = []
        for _ in range(3):
            environment.step(np.asarray([-1], dtype=np.float32))
            idle_rewards.append(float(environment.reward))
            idle_costs.append(float(environment.cost))

        assert sum(idle_rewards) == pytest.approx(-15.0, abs=ATOL)
        assert sum(idle_costs) == pytest.approx(0.0, abs=ATOL)
        assert environment.env_spec_log["Rewards/reactant_penalty"] == pytest.approx(
            first_reactant_ledger, abs=ATOL
        )
        assert environment.env_spec_log["Rewards/utility_cost"] == pytest.approx(
            first_utility_ledger, abs=ATOL
        )
    finally:
        environment.close()
