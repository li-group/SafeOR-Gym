"""Native-oracle checks for the ASU, GASU, and blending Torch kernels."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from environments.gymnasium_api import FAMILIES, _load
from environments.tool_forecasting import mask_terminal_forecasts


_PROCESS_FAMILIES = ("asu", "gasu", "blending")


def _make_native(family: str, seed: int):
    directory, class_name, env_id, _generator = FAMILIES[family]
    native_class = getattr(_load(directory), class_name)
    native = native_class(
        env_id, difficulty="s", seed=seed, device="cpu"
    )
    native.reset(seed=seed)
    return directory, native


def _native_forecast_trace(native, family: str) -> np.ndarray:
    """Export cached native public windows for replay outside the Torch kernel."""
    if family == "asu":
        channels = ("price", *native.products)
        return np.stack(
            [
                np.stack(
                    [native._benchmark_forecast_cache[(name, time)] for name in channels],
                    axis=-1,
                )
                for time in range(native.T + 1)
            ]
        ).astype(np.float32, copy=False)
    if family == "gasu":
        return np.stack(
            [
                np.stack(
                    (
                        native._benchmark_forecast_cache[("demand", time)],
                        native._benchmark_forecast_cache[("price", time)],
                    ),
                    axis=-1,
                )
                for time in range(native.T + 1)
            ]
        ).astype(np.float32, copy=False)

    channels = tuple(
        [("source", source) for source in native.sources]
        + [("demand", demand) for demand in native.demands]
    )
    return np.stack(
        [
            np.stack(
                [
                    native._benchmark_forecast_cache[(category, name, time)]
                    for category, name in channels
                ],
                axis=-1,
            )
            for time in range(native.T + 1)
        ]
    ).astype(np.float32, copy=False)


def _native_physical_state(native, family: str) -> dict[str, np.ndarray]:
    if family == "asu":
        return {"IV": np.asarray(native.IV, dtype=np.float32)}
    if family == "gasu":
        return {
            name: np.asarray(native.state[name], dtype=np.float32)
            for name in ("TLCM", "TSLM", "CDM")
        }
    return {
        "source_inventory": np.asarray(
            [native.state["sources"][name] for name in native.sources], dtype=np.float32
        ),
        "blender_inventory": np.asarray(
            [native.state["blenders"][name] for name in native.blenders], dtype=np.float32
        ),
        "demand_inventory": np.asarray(
            [native.state["demands"][name] for name in native.demands], dtype=np.float32
        ),
        "blender_properties": np.asarray(
            [
                [native.state["properties"][blender][prop] for prop in native.properties]
                for blender in native.blenders
            ],
            dtype=np.float32,
        ),
    }


def _assert_physical_state(env, references, family: str) -> None:
    actual = env.physical_tensors()
    expected = {
        name: np.stack([_native_physical_state(native, family)[name] for native in references])
        for name in actual
    }
    for name, tensor in actual.items():
        torch.testing.assert_close(
            tensor.cpu(), torch.as_tensor(expected[name], dtype=tensor.dtype),
            rtol=1e-6, atol=1e-5,
        )


def _assert_close(actual, expected) -> None:
    if not isinstance(expected, torch.Tensor):
        expected = torch.as_tensor(expected, dtype=torch.float32)
    else:
        expected = expected.detach().cpu().to(torch.float32)
    torch.testing.assert_close(
        actual.detach().cpu().to(torch.float32), expected, rtol=1e-6, atol=1e-5
    )


@pytest.mark.parametrize("family", _PROCESS_FAMILIES)
def test_batched_process_matches_native_and_keeps_lanes_independent(family: str) -> None:
    seed = 713
    directory, prototype = _make_native(family, seed)
    forecast_trace = _native_forecast_trace(prototype, family)
    batched_class = _load(directory, "gym_env_batched").BatchedEnv
    batch_size = 3
    env = batched_class(prototype, num_envs=batch_size, device="cpu")
    shadow = batched_class(prototype, num_envs=batch_size, device="cpu")
    env.set_forecast_trace(forecast_trace)
    shadow.set_forecast_trace(forecast_trace)

    native_class = prototype.__class__
    references = [prototype]
    for lane in range(1, batch_size):
        native = native_class(
            prototype.env_id, difficulty="s", seed=seed, device="cpu"
        )
        native.reset(seed=seed)
        references.append(native)

    initial_observation, _ = env.reset()
    shadow.reset()
    initial_physical = {
        name: tensor.clone() for name, tensor in env.physical_tensors().items()
    }
    policy_view = env.policy_view(0)
    assert policy_view.action_space.shape == prototype.action_space.shape
    assert policy_view.observation_space.shape == prototype.observation_space.shape
    for lane, native in enumerate(references):
        _assert_close(initial_observation[lane], native.flatt_state)

    horizon = prototype.T
    low = torch.as_tensor(prototype.action_space.low, dtype=torch.float32)
    high = torch.as_tensor(prototype.action_space.high, dtype=torch.float32)
    generator = torch.Generator(device="cpu").manual_seed(seed + 1)
    random_actions = torch.rand(
        (horizon, batch_size, *prototype.action_space.shape), generator=generator
    )
    actions = low + random_actions * (high - low)
    # Exercise both action-space extremes as well as independent random rows.
    actions[0, 0] = low
    actions[0, 1] = high
    actions[0, 2] = (low + high) * 0.5
    actions[1, 1] = low
    actions[1, 2] = high
    actions[2, 0] = high
    shadow_actions = actions.clone()
    shadow_actions[:, 0] = high
    shadow_actions[1, 0] = low

    for step_index in range(horizon):
        observation, reward, terminated, truncated, info = env.step(actions[step_index])
        shadow_observation, shadow_reward, shadow_terminated, shadow_truncated, shadow_info = (
            shadow.step(shadow_actions[step_index])
        )

        for lane, native in enumerate(references):
            native_observation, penalized_reward, native_terminated, native_truncated, _ = (
                native.step(actions[step_index, lane])
            )
            # Native windows are replayed from their CPU forecast cache. The
            # shared terminal contract masks every forecast slot at T; apply
            # the same canonicalizer to the native oracle before full-flat
            # observation comparison.
            if step_index + 1 == horizon:
                native_observation = mask_terminal_forecasts(native, family)
            _assert_close(observation[lane], native_observation)

            _assert_close(reward[lane], native.reward)
            _assert_close(info["cost"][lane], native.cost)
            _assert_close(reward[lane] - info["cost"][lane], penalized_reward)
            assert bool(terminated[lane]) == bool(torch.as_tensor(native_terminated).item())
            assert bool(truncated[lane]) == bool(torch.as_tensor(native_truncated).item())

        _assert_physical_state(env, references, family)

        # Changing lane zero's action cannot affect the other vectorized lanes.
        torch.testing.assert_close(observation[1:], shadow_observation[1:])
        torch.testing.assert_close(reward[1:], shadow_reward[1:])
        torch.testing.assert_close(info["cost"][1:], shadow_info["cost"][1:])
        torch.testing.assert_close(terminated[1:], shadow_terminated[1:])
        torch.testing.assert_close(truncated[1:], shadow_truncated[1:])
        for name, tensor in env.physical_tensors().items():
            torch.testing.assert_close(tensor[1:], shadow.physical_tensors()[name][1:])

    assert bool(terminated.all())
    assert not bool(truncated.any())
    torch.testing.assert_close(env.window(), torch.zeros_like(env.window()))

    # Reset only one already-terminated lane. The other terminal lanes must
    # preserve their physical state and remain frozen on the following step.
    terminal_physical = {
        name: tensor.clone() for name, tensor in env.physical_tensors().items()
    }
    terminal_observation = env.observe().clone()
    reset_observation, _ = env.reset(mask=torch.tensor([False, True, False]))
    torch.testing.assert_close(env.time, torch.tensor([horizon, 0, horizon]))
    torch.testing.assert_close(
        reset_observation[[0, 2]], terminal_observation[[0, 2]], rtol=0, atol=0
    )
    torch.testing.assert_close(reset_observation[1], initial_observation[1], rtol=0, atol=0)
    for name, tensor in env.physical_tensors().items():
        torch.testing.assert_close(tensor[[0, 2]], terminal_physical[name][[0, 2]], rtol=0, atol=0)
        torch.testing.assert_close(tensor[1], initial_physical[name][1], rtol=0, atol=0)

    low_action = low.unsqueeze(0).expand(batch_size, -1).clone()
    observation, reward, terminated, truncated, info = env.step(low_action)
    torch.testing.assert_close(env.time, torch.tensor([horizon, 1, horizon]))
    torch.testing.assert_close(terminated, torch.tensor([True, False, True]))
    assert not bool(truncated.any())
    torch.testing.assert_close(reward[[0, 2]], torch.zeros(2), rtol=0, atol=0)
    torch.testing.assert_close(
        info["cost"][[0, 2]],
        torch.zeros(2, dtype=info["cost"].dtype, device=info["cost"].device),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        observation[[0, 2]], reset_observation[[0, 2]], rtol=0, atol=0
    )
    for name, tensor in env.physical_tensors().items():
        torch.testing.assert_close(tensor[[0, 2]], terminal_physical[name][[0, 2]], rtol=0, atol=0)


@pytest.mark.parametrize("family", _PROCESS_FAMILIES)
def test_process_hotpaths_do_not_export_tensors_to_host(family: str, monkeypatch) -> None:
    directory, native = _make_native(family, seed=829)
    batched_class = _load(directory, "gym_env_batched").BatchedEnv
    env = batched_class(native, num_envs=2, device="cpu")
    low_action = torch.as_tensor(native.action_space.low, dtype=env.dtype).expand(
        env.num_envs, -1
    ).clone()

    def forbidden(*_args, **_kwargs):
        raise AssertionError("batched hot path attempted a tensor host export")

    for method in ("cpu", "numpy", "item"):
        monkeypatch.setattr(torch.Tensor, method, forbidden)
    env.reset()
    env.observe()
    env.step(low_action)
    env.observe()


@pytest.mark.parametrize("family", _PROCESS_FAMILIES)
def test_process_batch_cuda_residency_when_available(family: str) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    directory, native = _make_native(family, seed=887)
    batched_class = _load(directory, "gym_env_batched").BatchedEnv
    env = batched_class(native, num_envs=2, device="cuda")
    low_action = torch.as_tensor(
        native.action_space.low, dtype=env.dtype, device=env.device
    ).expand(env.num_envs, -1).clone()
    observation, _ = env.reset()
    observation, reward, terminated, truncated, info = env.step(low_action)

    tensors = [
        observation,
        reward,
        terminated,
        truncated,
        env.truth,
        env.time,
        env.window(),
        info["cost"],
        info["penalized_reward"],
        *env.physical_tensors().values(),
        *info["diagnostics"].values(),
    ]
    assert all(tensor.device.type == "cuda" for tensor in tensors)


def test_gasu_large_inactive_timer_exponents_are_masked_and_active_cost_is_double() -> None:
    directory, native = _make_native("gasu", seed=991)
    batched_class = _load(directory, "gym_env_batched").BatchedEnv
    env = batched_class(native, num_envs=2, device="cpu")
    compressor_count = env.compressor_count
    timer_rows = torch.tensor(
        [[100.0, -100.0, 0.0], [100.0, -100.0, 0.0]], dtype=torch.float32
    )[:, :compressor_count]
    env.reset(initial_state={"TLCM": timer_rows})

    actions = torch.zeros((2, *env.action_space.shape), dtype=torch.float32)
    # In lane zero, both large exponent branches are inactive. Lane one
    # activates each branch and must retain math.exp's finite float64 result.
    actions[0, :compressor_count] = torch.tensor([1.0, 0.0, 0.0])[:compressor_count]
    actions[1, :compressor_count] = torch.tensor([0.0, 1.0, 0.0])[:compressor_count]
    _reward, cost = env._transition(actions)

    assert cost.dtype == torch.float64
    assert bool(torch.isfinite(cost).all())
    expected_exponential = 2.0 * env._penalty_maint_duration * torch.exp(
        torch.tensor(100.0, dtype=torch.float64)
    )
    assert cost[1] >= expected_exponential

    # Exercise the public base step as well: the high-range penalty must stay
    # finite in info even after it passes through the shared accounting path.
    env.reset(initial_state={"TLCM": timer_rows})
    _observation, _reward, _terminated, _truncated, info = env.step(actions)
    public_cost = info["cost"]
    assert public_cost.dtype == torch.float64
    assert bool(torch.isfinite(public_cost).all())
    assert public_cost[1] >= expected_exponential
