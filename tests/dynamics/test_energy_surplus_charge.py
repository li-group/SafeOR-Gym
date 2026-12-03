import json

import numpy as np
import pytest

from environments.batched_native import make_batched_from_native
from environments.gymnasium_api import FAMILIES, SafeORGymnasiumEnv, _load
from environments.seeded_configs import generate_seeded_config
from environments.seeding import SeedPlan


@pytest.mark.parametrize("family", ("grid_storage", "gtep", "unit_commitment"))
def test_energy_charge_reduces_reward_without_changing_transition_cost(family, tmp_path):
    seeds = SeedPlan.from_files(family=family, agent="rl").resolve(split="test", episode_index=0)
    config = generate_seeded_config(family, "xxs", seeds=seeds, forecast_mode="deterministic")
    directory, class_name, env_id, _ = FAMILIES[family]
    native_type = getattr(_load(directory), class_name)
    values = []
    for rate in (0.0, 0.75):
        path = tmp_path / f"{family}-{rate}.json"
        path.write_text(json.dumps(dict(config, surplus_charge=rate)), encoding="utf8")
        with SafeORGymnasiumEnv(native_type(env_id, config_file=str(path), device="cpu"), family=family) as env:
            env.reset(seed=7)
            baseline = env.action_space.high.copy()
            if family == "grid_storage":
                baseline[env.legacy_env.G:] = env.action_space.low[env.legacy_env.G:]
            batch = make_batched_from_native(env.legacy_env, family=family, num_envs=2, device="cpu")
            try:
                obs, reward, _, _, info = env.step(baseline)
                _, batched_reward, _, _, batched_info = batch.step(np.stack([baseline, baseline]))
                np.testing.assert_allclose(batched_reward.cpu(), [reward] * 2, atol=2e-5)
                for key in ("surplus_charge", "unmet_demand", "cost"):
                    np.testing.assert_allclose(batched_info[key].cpu(), [info[key]] * 2, atol=2e-5)
                _, reset_info = batch.reset(mask=np.array([True, False]))
                assert reset_info["surplus_charge"].cpu().tolist() == pytest.approx([0, info["surplus_charge"]])
                values.append((obs, reward, info))
            finally:
                batch.close()

    (off_obs, off_reward, off), (on_obs, on_reward, on) = values
    np.testing.assert_array_equal(off_obs, on_obs)
    assert on["surplus_charge"] > 0.0
    assert off_reward - on_reward == pytest.approx(on["surplus_charge"])
    assert on["cost"] == off["cost"]
    assert on["unmet_demand"] == off["unmet_demand"]
