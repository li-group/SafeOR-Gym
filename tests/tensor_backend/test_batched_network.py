"""Parity and lane-independence contracts for batched network kernels."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from conftest import load_environment_module
from environments.tool_forecasting import mask_terminal_forecasts


_CASES = (
    (
        "Resource Task Network",
        "RTNEnv",
        "easy_zero_environment_config.json",
        "rtn",
    ),
    (
        "State Task Network",
        "STNEnv",
        "easy_zero_environment_config.json",
        "stn",
    ),
    (
        "Multi-Echelon Supply Chain (InvMgmtEnv)",
        "InvMgmtEnv",
        "supply_chain_config.json",
        "supply_chain",
    ),
)


def _assert_close(actual, expected, *, atol=1e-5, rtol=1e-6):
    torch.testing.assert_close(
        torch.as_tensor(actual, dtype=torch.float32),
        torch.as_tensor(expected, dtype=torch.float32),
        atol=atol,
        rtol=rtol,
    )


def _process_pending(env, batched):
    expected = np.zeros(
        (env.max_tau, len(env.resources)), dtype=np.float32
    )
    resource_index = {name: i for i, name in enumerate(env.resources)}
    for due_time, deliveries in env.delayed_production_queue.items():
        offset = int(due_time) - int(env.t) - 1
        if 0 <= offset < env.max_tau:
            for resource, amount in deliveries:
                expected[offset, resource_index[resource]] += float(amount)
    return expected


def _assert_physical_parity(family, native, batched, lane):
    physical = batched.physical_tensors()
    if family in ("rtn", "stn"):
        _assert_close(physical["inventory"][lane], native.inventory)
        _assert_close(physical["pending_all"][lane], _process_pending(native, batched))
        return

    _assert_close(
        physical["inventory"][lane],
        [native.state["on_hand_inventory"][node] for node in native.main_nodes],
    )
    for route_index, route in enumerate(native.reordering_routes):
        lead = int(native.lead_times[route])
        _assert_close(
            physical["pipeline"][lane, route_index, :lead],
            native.state["pipeline_inventory"][route],
        )
    _assert_close(
        physical["sales"][lane],
        [native.state["sales"][route] for route in native.retailer_routes],
    )
    _assert_close(
        physical["backlog"][lane],
        [native.state["backlog"][route] for route in native.retailer_routes],
    )


@pytest.mark.parametrize(
    ("directory", "class_name", "config_name", "family"),
    _CASES,
)
def test_batched_network_matches_independent_native_action_traces(
    repo_root, directory, class_name, config_name, family
):
    native_module = load_environment_module(directory)
    batched_module = load_environment_module(directory, "gym_env_batched")
    config = repo_root / "environments" / "envs" / directory / config_name
    batch_size = 3
    natives = [
        getattr(native_module, class_name)(
            f"batched-parity-{lane}", config_file=str(config), device="cpu"
        )
        for lane in range(batch_size)
    ]
    for native in natives:
        native.reset(seed=13)

    batched = batched_module.BatchedEnv(
        natives[0], num_envs=batch_size, device="cpu"
    )
    observations, _info = batched.reset()
    for lane, native in enumerate(natives):
        native_observation, _native_info = native.reset(seed=13)
        _assert_close(observations[lane], native_observation)
        _assert_physical_parity(family, native, batched, lane)

    action_shape = natives[0].action_space.shape
    generator = torch.Generator(device="cpu").manual_seed(20261012)
    steps = min(int(natives[0].T), 5)
    for step in range(steps):
        actions = 1.4 * torch.randn(
            (batch_size, *action_shape), generator=generator
        )
        # Include saturation and no-op requests alongside independent random
        # traces; supply actions intentionally exceed normalized bounds too.
        if step % 2 == 0:
            actions[0].fill_(-2.0)
            actions[1].fill_(2.0)
        else:
            actions[0].fill_(1.0)
            actions[1].fill_(-1.0)

        batched_observation, raw_reward, terminated, truncated, info = batched.step(
            actions
        )
        for lane, native in enumerate(natives):
            native_observation, penalized_reward, native_terminated, native_truncated, _ = (
                native.step(actions[lane].numpy())
            )
            if bool(native_terminated) or bool(native_truncated):
                native_observation = mask_terminal_forecasts(native, family)
            _assert_close(batched_observation[lane], native_observation)
            _assert_close(raw_reward[lane], native.reward)
            _assert_close(info["cost"][lane], native.cost)
            _assert_close(info["penalized_reward"][lane], penalized_reward)
            assert bool(terminated[lane]) == bool(native_terminated)
            assert bool(truncated[lane]) == bool(native_truncated)
            _assert_physical_parity(family, native, batched, lane)

        # Since each native lane receives only its own action row, any lane
        # coupling in the batched transition is exposed by the comparisons.
        assert torch.isfinite(raw_reward).all()


@pytest.mark.parametrize(
    ("directory", "class_name", "config_name", "family"),
    _CASES,
)
def test_batched_network_policy_views_export_current_lane_only(
    repo_root, directory, class_name, config_name, family
):
    native_module = load_environment_module(directory)
    batched_module = load_environment_module(directory, "gym_env_batched")
    config = repo_root / "environments" / "envs" / directory / config_name
    native = getattr(native_module, class_name)(
        "batched-view", config_file=str(config), device="cpu"
    )
    native.reset(seed=29)
    batched = batched_module.BatchedEnv(native, num_envs=2, device="cpu")
    initial, _info = batched.reset()
    actions = torch.zeros((2, *native.action_space.shape), dtype=torch.float32)
    batched.step(actions)
    native.step(actions[0].numpy())

    for lane in range(2):
        view = batched.policy_view(lane)
        assert view.t == 1
        assert view.exogenous_data is None
        if family == "supply_chain":
            assert view.state["t"] == 1
            assert view.I.shape == native.I.shape
            _assert_close(
                [view.state["on_hand_inventory"][node] for node in native.main_nodes],
                batched.inventory[lane],
            )
            _assert_close(view.I, native.I)
            for route in native.reordering_routes:
                _assert_close(view.Rp[route], native.Rp[route])
            for route in native.retailer_routes:
                assert np.count_nonzero(view.Dd[route][2:]) == 0
        else:
            assert np.asarray(view.inventory).shape == np.asarray(native.inventory).shape
            _assert_close(view.inventory, native.inventory)
            assert all(len(series) == native.T for series in view.demand.values())
    assert torch.equal(initial[0], initial[1])


@pytest.mark.parametrize(
    ("directory", "class_name", "config_name", "family"),
    _CASES,
)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_batched_network_cuda_state_and_outputs_stay_on_device(
    repo_root, directory, class_name, config_name, family
):
    native_module = load_environment_module(directory)
    batched_module = load_environment_module(directory, "gym_env_batched")
    config = repo_root / "environments" / "envs" / directory / config_name
    native = getattr(native_module, class_name)(
        "batched-cuda", config_file=str(config), device="cpu"
    )
    native.reset(seed=37)
    env = batched_module.BatchedEnv(native, num_envs=2, device="cuda")

    assert env.truth.device.type == "cuda"
    assert env.time.device.type == "cuda"
    assert env.window().device.type == "cuda"
    assert all(value.device.type == "cuda" for value in env.physical_tensors().values())

    actions = torch.zeros(
        (2, *native.action_space.shape), device="cuda", dtype=torch.float32
    )
    observation, reward, terminated, truncated, info = env.step(actions)
    assert observation.device.type == "cuda"
    assert reward.device.type == "cuda"
    assert terminated.device.type == "cuda"
    assert truncated.device.type == "cuda"
    assert info["cost"].device.type == "cuda"
    assert info["penalized_reward"].device.type == "cuda"
    assert all(
        value.device.type == "cuda"
        for value in info["diagnostics"].values()
    )
    assert all(value.device.type == "cuda" for value in env.physical_tensors().values())


@pytest.mark.parametrize(
    ("directory", "class_name", "config_name", "family"),
    _CASES,
)
def test_batched_network_hotpaths_do_not_export_tensors_to_host(
    repo_root, directory, class_name, config_name, family, monkeypatch
):
    native_module = load_environment_module(directory)
    batched_module = load_environment_module(directory, "gym_env_batched")
    config = repo_root / "environments" / "envs" / directory / config_name
    native = getattr(native_module, class_name)(
        "batched-host-export-guard", config_file=str(config), device="cpu"
    )
    native.reset(seed=41)
    env = batched_module.BatchedEnv(native, num_envs=2, device="cpu")

    def reject_export(*_args, **_kwargs):
        raise AssertionError("batched hot path attempted a host tensor export")

    with monkeypatch.context() as guard:
        for method in ("cpu", "numpy", "item"):
            guard.setattr(torch.Tensor, method, reject_export)
        observation, _info = env.reset()
        actions = torch.zeros((2, *native.action_space.shape), dtype=torch.float32)
        next_observation, reward, terminated, truncated, step_info = env.step(actions)
        observed = env.observe()
        masked_observation, _masked_info = env.reset(
            mask=torch.tensor([True, False], dtype=torch.bool)
        )

        assert observation.shape[0] == 2
        assert next_observation.shape[0] == 2
        assert observed.shape == next_observation.shape
        assert masked_observation.shape == next_observation.shape
        assert reward.shape == terminated.shape == truncated.shape == (2,)
        assert step_info["cost"].shape == (2,)


@pytest.mark.parametrize(
    ("directory", "class_name", "config_name", "family"),
    _CASES,
)
def test_batched_network_partial_reset_after_terminal_preserves_other_lanes(
    repo_root, directory, class_name, config_name, family
):
    native_module = load_environment_module(directory)
    batched_module = load_environment_module(directory, "gym_env_batched")
    config = repo_root / "environments" / "envs" / directory / config_name
    native = getattr(native_module, class_name)(
        "batched-partial-reset", config_file=str(config), device="cpu"
    )
    native.reset(seed=43)
    env = batched_module.BatchedEnv(native, num_envs=2, device="cpu")
    initial_observation, _initial_info = env.reset()
    initial_state = {
        name: value[0].clone() for name, value in env.physical_tensors().items()
    }
    actions = torch.zeros((2, *native.action_space.shape), dtype=torch.float32)

    for _ in range(env.horizon):
        terminal_observation, _reward, terminated, truncated, _info = env.step(actions)

    assert bool(terminated.all())
    assert not bool(truncated.any())
    terminal_state = {
        name: value[1].clone() for name, value in env.physical_tensors().items()
    }
    terminal_stats = {
        name: getattr(env, name)[1].clone()
        for name in (
            "cumulative_reward",
            "cumulative_cost",
            "effective_cumulative_cost",
            "violation_count",
            "_last_reward",
            "_last_cost",
        )
    }

    reset_observation, _reset_info = env.reset(
        mask=torch.tensor([True, False], dtype=torch.bool)
    )
    torch.testing.assert_close(reset_observation[0], initial_observation[0])
    torch.testing.assert_close(reset_observation[1], terminal_observation[1])
    assert torch.equal(env.time, torch.tensor([0, env.horizon]))
    reset_terminated, reset_truncated = env.terminal_flags()
    assert torch.equal(reset_terminated, torch.tensor([False, True]))
    assert not bool(reset_truncated.any())
    for name, value in env.physical_tensors().items():
        torch.testing.assert_close(value[0], initial_state[name])
        torch.testing.assert_close(value[1], terminal_state[name])
    for name, value in terminal_stats.items():
        assert getattr(env, name)[0] == 0
        torch.testing.assert_close(getattr(env, name)[1], value)

    frozen_state = {
        name: value[1].clone() for name, value in env.physical_tensors().items()
    }
    post_observation, post_reward, post_terminated, post_truncated, post_info = env.step(
        actions
    )

    assert torch.equal(env.time, torch.tensor([1, env.horizon]))
    assert torch.equal(post_terminated, torch.tensor([False, True]))
    assert not bool(post_truncated.any())
    torch.testing.assert_close(post_observation[1], reset_observation[1])
    torch.testing.assert_close(post_reward[1], torch.zeros_like(post_reward[1]))
    torch.testing.assert_close(
        post_info["cost"][1], torch.zeros_like(post_info["cost"][1])
    )
    for name, value in env.physical_tensors().items():
        torch.testing.assert_close(value[1], frozen_state[name])
    for name in (
        "cumulative_reward",
        "cumulative_cost",
        "effective_cumulative_cost",
        "violation_count",
    ):
        torch.testing.assert_close(getattr(env, name)[1], terminal_stats[name])
    torch.testing.assert_close(env._last_reward[1], torch.zeros_like(env._last_reward[1]))
    torch.testing.assert_close(env._last_cost[1], torch.zeros_like(env._last_cost[1]))
