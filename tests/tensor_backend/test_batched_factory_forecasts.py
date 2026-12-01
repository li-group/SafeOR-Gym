"""Configuration factory must preserve native seeded synthetic forecasts."""
from copy import deepcopy
from types import SimpleNamespace
import json

import numpy as np
import pytest

from Benchmarks.overestimate_diagnostics import load_group_cases
from environments.batched_native import make_batched_from_native, make_batched_native_env
from environments.gymnasium_api import FAMILIES, _load
from environments.batched_forecasting import compile_native_forecast_trace

CASES = [case for group in ("network", "process", "energy") for case in load_group_cases(group)]


def test_forecast_compiler_never_runs_custom_learned_callbacks_ahead():
    class Learned:
        calls = 0
        def forecast(self, *args, **kwargs):
            self.calls += 1
            raise AssertionError("a learned model was called during future precompilation")
    model = Learned()
    native = SimpleNamespace(custom=model)
    with pytest.raises(ValueError, match="future issue times"):
        compile_native_forecast_trace(native, "rtn", horizon=3, forecast_horizon=2, channel_names=("demand.p",))
    assert model.calls == 0


def _stochastic_config(case):
    config = deepcopy(case["config"])
    family = case["family"]
    settings = {"mode": "biased", "known_steps": 1, "noise_std": 0.2, "bias": 0.7}
    if family in ("rtn", "stn"):
        config["forecast"] = {**config.get("forecast", {}), **settings}
    elif family in ("asu", "gasu", "blending"):
        parent = config.get("env_init_cfgs", config)
        parent["benchmark"]["forecast"] = settings
    elif family in ("gtep", "grid_storage"):
        config["env_init_cfgs"].update(forecast_mode="biased", forecast_known_steps=1, forecast_noise_std=0.2, forecast_bias=0.7)
    elif family == "supply_chain":
        config["env_init_cfgs"]["demand_parameters"].update(forecast_mode="biased", forecast_known_steps=1, forecast_noise_std=0.2, forecast_bias=0.7)
    else:
        config["common"].update(forecast_mode="biased", forecast_known_steps=1, forecast_noise_std=0.2, forecast_bias=0.7)
    return config


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["family"])
def test_config_factory_preserves_seeded_native_forecasts_and_prototype(tmp_path, case):
    family = case["family"]
    config = _stochastic_config(case)
    path = tmp_path / f"{family}.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    directory, class_name, env_id, _ = FAMILIES[family]
    native = getattr(_load(directory), class_name)(env_id, config_file=str(path), device="cpu")
    try:
        observation, _ = native.reset(seed=19)
        batch = make_batched_native_env(family, config_file=path, num_envs=2, seed=19)
        # Directly compiling the current prototype must not advance its clock,
        # change inventories, or refresh its live observation.
        copy_batch = make_batched_from_native(native, family=family, num_envs=2)
        first, _ = batch.reset()
        np.testing.assert_allclose(first[0].numpy(), np.asarray(observation), rtol=1e-6, atol=1e-5)
        np.testing.assert_allclose(copy_batch.observe()[0].numpy(), np.asarray(observation), rtol=1e-6, atol=1e-5)
        native_obs = native._get_state() if family == "grid_storage" else getattr(native, "flatt_state", observation)
        np.testing.assert_allclose(np.asarray(native_obs), np.asarray(observation), rtol=1e-6, atol=1e-5)
        # Compare a second issue time using a safe all-low action.
        action = np.asarray(native.action_space.low, dtype=np.float32)
        native_next, *_ = native.step(action)
        next_obs, *_ = batch.step(np.broadcast_to(action, (2, len(action))).copy())
        np.testing.assert_allclose(next_obs[0].numpy(), np.asarray(native_next), rtol=1e-6, atol=1e-5)
    finally:
        native.close()
