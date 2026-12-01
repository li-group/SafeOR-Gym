"""Scalar-native parity and lane-isolation checks for energy Torch kernels.

These tests deliberately keep native environments outside the batched hot path:
each batched lane is compared with an independently stepped scalar instance.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import REPO_ROOT, load_environment_module
from environments.config_generators.energy import (
    generate_gtep_config,
    generate_grid_storage_config,
    generate_unit_commitment_config,
)
from environments.tool_forecasting import mask_terminal_forecasts


GTEP_DIRECTORY = "Generation and Transmission Expansion Planning(GTEPEnv)"
GRID_DIRECTORY = "Grid Integrated Energy Storage (GridStorageEnv)"


def _load_batched(directory: str):
    source = REPO_ROOT / "environments" / "envs" / directory / "gym_env_batched.py"
    module_name = "safeor_batched_test_" + str(abs(hash(directory)))
    spec = importlib.util.spec_from_file_location(module_name, source)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load batched kernel from {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.BatchedEnv


def _make_batched_energy_env(
    tmp_path: Path, family: str, *, num_envs: int = 2, device: str = "cpu", seed: int = 107
):
    if family == "gtep":
        directory = GTEP_DIRECTORY
        config = generate_gtep_config("xxs", seed=seed)
        config_name = "gtep"
        native_type = load_environment_module(directory).Generator_transmission_expansion_env
        env_id = "gtep-batched-shared-check"
    elif family == "grid_storage":
        directory = GRID_DIRECTORY
        config = generate_grid_storage_config("xxs", seed=seed)
        config_name = "grid-storage"
        native_type = load_environment_module(directory).BatteryOperationEnv
        env_id = "Battery-v0"
    elif family == "unit_commitment":
        directory = "UnitCommitment"
        config = generate_unit_commitment_config("xxs", seed=seed, env_id="UC-v0")
        config_name = "unit-commitment"
        native_type = load_environment_module(directory).UnitCommitmentMasterEnv
        env_id = "UC-v0"
    else:
        raise ValueError(f"unknown energy family {family!r}")

    config_path = _write_config(tmp_path, f"{config_name}-shared.json", config)
    native = native_type(
        env_id, config_file=config_path, device="cpu", seed=seed
    )
    # Batched compilation reads a reset native state, but subsequent batched
    # transitions never call into the native environment.
    native.reset(seed=seed)
    batch = _load_batched(directory)(
        native, num_envs=num_envs, device=device, seed=seed
    )
    batch.reset(seed=seed)
    return native, batch


def _stable_batch_actions(batch) -> torch.Tensor:
    if batch.family == "unit_commitment":
        commitment = batch.commitment
        dispatch = batch.dispatch
        if batch.scale_action:
            commitment = 2.0 * commitment - 1.0
            dispatch = 2.0 * (dispatch - batch._p_min) / (
                batch._p_max - batch._p_min
            ) - 1.0
        return torch.cat((commitment, dispatch), dim=1)
    return torch.zeros(
        (batch.num_envs, *batch.action_space.shape),
        device=batch.device,
        dtype=batch.dtype,
    )


def _write_config(tmp_path: Path, name: str, config: dict) -> str:
    path = tmp_path / name
    path.write_text(json.dumps(config), encoding="utf-8")
    return str(path)


def _numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _assert_close(actual, expected):
    np.testing.assert_allclose(
        _numpy(actual), _numpy(expected), rtol=1e-6, atol=1e-5
    )


def _actions(rng, steps: int, lanes: int, width: int, *, extreme: float = 1.0):
    values = rng.uniform(-extreme, extreme, size=(steps, lanes, width)).astype(
        np.float32
    )
    if width:
        values[0, 0, :] = -extreme
        values[0, -1, :] = extreme
        if lanes > 2:
            values[0, 1, :] = 0.0
    return values


def _run_scalar_parity(native_factory, batched_type, action_trace, state_check):
    prototype = native_factory()
    prototype.reset(seed=23)
    batch = batched_type(prototype, num_envs=action_trace.shape[1], device="cpu")
    batch_obs, _ = batch.reset(seed=23)
    native_envs = [prototype] + [native_factory() for _ in range(action_trace.shape[1] - 1)]
    native_observations = [env.reset(seed=23)[0] for env in native_envs]
    for lane, native_obs in enumerate(native_observations):
        _assert_close(batch_obs[lane], native_obs)

    for actions in action_trace:
        batch_obs, batch_reward, terminated, truncated, info = batch.step(
            torch.as_tensor(actions, dtype=batch.dtype, device=batch.device)
        )
        for lane, native in enumerate(native_envs):
            native_obs, native_return, native_terminated, native_truncated, _ = native.step(
                actions[lane]
            )
            _assert_close(batch_reward[lane], native.reward)
            _assert_close(info["cost"][lane], native.cost)
            _assert_close(
                batch_reward[lane] - info["cost"][lane], native_return
            )
            assert bool(terminated[lane]) == bool(np.asarray(native_terminated).item())
            assert bool(truncated[lane]) == bool(np.asarray(native_truncated).item())
            state_check(batch, lane, native)
            if bool(terminated[lane] | truncated[lane]):
                native_obs = mask_terminal_forecasts(native, batch.family)
            _assert_close(batch_obs[lane], native_obs)


def test_gtep_batched_matches_scalar_traces_and_keeps_lanes_independent(tmp_path):
    config_path = _write_config(
        tmp_path, "gtep-s.json", generate_gtep_config("s", seed=11)
    )
    native_type = load_environment_module(GTEP_DIRECTORY).Generator_transmission_expansion_env

    def factory():
        return native_type(
            "gtep-batched-parity", config_file=config_path, device="cpu", seed=23
        )

    prototype = factory()
    actions = _actions(
        np.random.default_rng(51), prototype.T, 3, prototype.action_space.shape[0]
    )

    def check_state(batch, lane, native):
        expected_gen = np.asarray(
            [
                [native.state["num_gen"][generator, region] for region in native.regions]
                for generator in native.generators
            ],
            dtype=np.float32,
        )
        expected_lines = np.asarray(
            [native.state["num_tl"][line] for line in native.transmission_lines],
            dtype=np.float32,
        )
        _assert_close(batch.num_gen[lane], expected_gen)
        _assert_close(batch.num_tl[lane], expected_lines)

    _run_scalar_parity(
        factory,
        _load_batched(GTEP_DIRECTORY),
        actions,
        check_state,
    )


@pytest.mark.parametrize("generated", [False, True], ids=["empty-lines", "network"])
def test_grid_storage_batched_matches_scalar_traces(tmp_path, generated):
    if generated:
        config = generate_grid_storage_config("s", seed=19)
    else:
        fixture = REPO_ROOT / "tests" / "fixtures" / "energy" / "grid_one_bus.json"
        config = json.loads(fixture.read_text(encoding="utf-8"))
    config_path = _write_config(tmp_path, f"grid-{generated}.json", config)
    native_type = load_environment_module(GRID_DIRECTORY).BatteryOperationEnv

    def factory():
        return native_type(
            "Battery-v0", config_file=config_path, device="cpu", seed=29
        )

    prototype = factory()
    actions = _actions(
        np.random.default_rng(83), prototype.T, 3, prototype.action_space.shape[0],
        extreme=1.7,
    )

    def check_state(batch, lane, native):
        _assert_close(batch.energy[lane], native.E)
        _assert_close(batch.theta[lane], native.theta)
        _assert_close(batch.last_flow[lane], native.last_flow)
        _assert_close(batch.slack[lane], native.slack)
        ratio_indices = [
            index
            for index, path in native.mapping_obs
            if path and path[0] == "flow_ratio"
        ]
        if batch.L:
            assert len(ratio_indices) == batch.L
            observed = _numpy(batch.observe()[lane]).reshape(-1)[ratio_indices]
            native_flow = np.asarray(native.last_flow)
            # Compatibility diagnostic: the native locals `fℓ` and `fl`
            # collide after Python NFKC normalization, so native observes
            # flow/flow (one for nonzero flow, zero otherwise).
            expected_quirk = np.where(native_flow != 0.0, 1.0, 0.0)
            _assert_close(observed, expected_quirk)
            view = batch.policy_view(lane)
            view_ratio = np.asarray(
                [view.state["flow_ratio"][line] for line in batch.TransmissionLines]
            )
            _assert_close(view_ratio, expected_quirk)
        else:
            assert len(ratio_indices) == 1

    _run_scalar_parity(
        factory,
        _load_batched(GRID_DIRECTORY),
        actions,
        check_state,
    )


@pytest.mark.parametrize(
    ("env_id", "scaled"),
    [
        ("UC-v0", False),
        ("UC-v0", True),
        ("UC-v1", False),
    ],
    ids=["single-bus", "scaled-single-bus", "networked"],
)
def test_unit_commitment_batched_matches_scalar_traces(
    tmp_path, env_id, scaled
):
    config = generate_unit_commitment_config(
        "xxs",
        seed=31,
        env_id=env_id,
        production_price_profile=[0.8, 1.4, 1.0],
    )
    config["common"]["scale_action"] = scaled
    config_path = _write_config(tmp_path, f"{env_id}-{scaled}.json", config)
    native_type = load_environment_module("UnitCommitment").UnitCommitmentMasterEnv

    def factory():
        return native_type(
            env_id, config_file=config_path, device="cpu", seed=37
        )

    prototype = factory()
    action_width = 2 * prototype.num_gen + (
        prototype.num_bus - 1 if env_id == "UC-v1" else 0
    )
    actions = _actions(
        np.random.default_rng(101),
        prototype.T,
        3,
        action_width,
        extreme=1.0 if scaled else 2.0,
    )
    if not scaled:
        actions[:, :, : prototype.num_gen] = np.where(
            actions[:, :, : prototype.num_gen] >= 0.0, 1.0, 0.0
        )

    def check_state(batch, lane, native):
        _assert_close(batch.commitment[lane], native.u)
        _assert_close(batch.previous_commitment[lane], native.u_prev)
        _assert_close(batch.startup[lane], native.v)
        _assert_close(batch.shutdown[lane], native.w)
        _assert_close(batch.dispatch[lane], native.p)
        _assert_close(batch.previous_dispatch[lane], native.p_prev)
        _assert_close(batch.angle[lane], native.pi)
        for generator in native.generators:
            _assert_close(
                batch.u_history[lane, generator, : batch._u_lengths[generator]],
                native.u_seq[generator],
            )
            _assert_close(
                batch.startup_history[lane, generator, : batch._ut_values[generator]],
                native.v_seq[generator],
            )
            _assert_close(
                batch.shutdown_history[lane, generator, : batch._dt_values[generator]],
                native.w_seq[generator],
            )

    _run_scalar_parity(
        factory,
        _load_batched("UnitCommitment"),
        actions,
        check_state,
    )


def _zero_minimum_time_uc_config(tmp_path: Path) -> str:
    config = generate_unit_commitment_config(
        "xxs", seed=79, env_id="UC-v0"
    )
    generator_count = config["common"]["num_gen"]
    config["common"]["UT"] = [0] * generator_count
    config["common"]["DT"] = [0] * generator_count
    config["common"]["T"] = max(4, int(config["common"]["T"]))
    config_path = _write_config(tmp_path, "uc-zero-min-times.json", config)
    return config_path


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA is unavailable"
            ),
        ),
    ],
)
def test_unit_commitment_zero_min_times_torch_path(tmp_path, device):
    config_path = _zero_minimum_time_uc_config(tmp_path)
    native_type = load_environment_module("UnitCommitment").UnitCommitmentMasterEnv
    native = native_type(
        "UC-v0", config_file=config_path, device="cpu", seed=83
    )
    native.reset(seed=83)
    assert all(len(native.v_seq[g]) == 0 for g in native.generators)
    assert all(len(native.w_seq[g]) == 0 for g in native.generators)

    batch = _load_batched("UnitCommitment")(
        native, num_envs=2, device=device
    )
    batch.reset(seed=83)
    # Toggle the initially-on unit off, on, then off. The intervening positive
    # startup-history pad must not act like a positive minimum-up-time buffer
    # when UT is zero.
    for desired_commitment in (0.0, 1.0, 0.0):
        actions = torch.zeros(
            (2, native.action_space.shape[0]), dtype=batch.dtype, device=batch.device
        )
        actions[:, : batch.G] = batch.commitment
        actions[:, batch.G : 2 * batch.G] = batch.dispatch
        actions[1, 0] = desired_commitment
        _obs, reward, terminated, truncated, info = batch.step(actions)
        assert torch.isfinite(reward).all()
        assert torch.isfinite(info["cost"]).all()
        assert not terminated.any()
        assert not truncated.any()
        assert batch.commitment[0, 0] == 1.0
        assert batch.commitment[1, 0] == desired_commitment
        if desired_commitment == 1.0:
            assert batch.startup_history[1, 0, 0] == 1.0
        else:
            assert batch.shutdown_history[1, 0, 0] == 1.0
    assert batch.startup_history.shape[-1] == 1  # inert shape-preserving pad
    assert all(batch.startup_history[:, g, :0].shape[-1] == 0 for g in range(batch.G))
    assert all(batch.shutdown_history[:, g, :0].shape[-1] == 0 for g in range(batch.G))


def test_unit_commitment_zero_min_times_native_cpu_empty_history_raises_index_error(
    tmp_path,
):
    config_path = _zero_minimum_time_uc_config(tmp_path)
    native_type = load_environment_module("UnitCommitment").UnitCommitmentMasterEnv
    native = native_type(
        "UC-v0", config_file=config_path, device="cpu", seed=83
    )
    native.reset(seed=83)
    assert all(len(native.v_seq[g]) == 0 for g in native.generators)
    assert all(len(native.w_seq[g]) == 0 for g in native.generators)
    # Native reset accepts UT=DT=0 and creates empty v_seq/w_seq arrays, but
    # its subsequent _roll_seq indexes element zero of those empty arrays.
    native_action = np.concatenate((native.u, native.p)).astype(np.float32)
    with pytest.raises(IndexError):
        native.step(native_action)


def test_energy_batched_hotpaths_do_not_export_tensors_to_host(monkeypatch, tmp_path):
    scenarios = [
        _make_batched_energy_env(
            tmp_path, family, num_envs=4, device="cpu", seed=131 + index
        )[1]
        for index, family in enumerate(
            ("gtep", "grid_storage", "unit_commitment")
        )
    ]
    actions = [_stable_batch_actions(env) for env in scenarios]

    def forbidden(*_args, **_kwargs):
        raise AssertionError("batched hot path attempted a tensor host export")

    for method in ("cpu", "numpy", "item"):
        monkeypatch.setattr(torch.Tensor, method, forbidden)
    for env, action in zip(scenarios, actions):
        env.reset()
        env.step(action)
        env.observe()


@pytest.mark.parametrize(
    "family", ["gtep", "grid_storage", "unit_commitment"]
)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_energy_batched_cuda_state_and_outputs_stay_on_device(tmp_path, family):
    _native, batch = _make_batched_energy_env(
        tmp_path, family, num_envs=2, device="cuda", seed=149
    )
    assert batch.truth.device.type == "cuda"
    assert all(
        value.device.type == "cuda"
        for value in batch.physical_tensors().values()
    )
    reset_obs, reset_info = batch.reset()
    assert reset_obs.device.type == "cuda"
    assert reset_info["cost"].device.type == "cuda"

    obs, reward, terminated, truncated, info = batch.step(
        _stable_batch_actions(batch)
    )
    assert obs.device.type == "cuda"
    assert reward.device.type == "cuda"
    assert terminated.device.type == "cuda"
    assert truncated.device.type == "cuda"
    assert info["cost"].device.type == "cuda"
    assert all(
        value.device.type == "cuda"
        for value in info["diagnostics"].values()
    )
    assert all(
        value.device.type == "cuda"
        for value in batch.physical_tensors().values()
    )


@pytest.mark.parametrize(
    "family", ["gtep", "grid_storage", "unit_commitment"]
)
def test_energy_batched_masked_reset_preserves_completed_lane(tmp_path, family):
    _native, batch = _make_batched_energy_env(
        tmp_path, family, num_envs=2, device="cpu", seed=163
    )
    actions = _stable_batch_actions(batch)
    terminal_info = None
    for _ in range(batch.horizon):
        _obs, _reward, terminated, truncated, terminal_info = batch.step(actions)
    assert torch.equal(batch.time, torch.full_like(batch.time, batch.horizon))
    assert terminated.all()
    assert not truncated.any()

    completed_state = {
        name: value[0].clone()
        for name, value in batch.physical_tensors().items()
    }
    old_diagnostics = terminal_info["diagnostics"]
    old_diagnostic_values = {
        name: value.clone() for name, value in old_diagnostics.items()
    }

    batch.reset(mask=torch.tensor([False, True], device=batch.device))
    assert torch.equal(
        batch.time, torch.tensor([batch.horizon, 0], device=batch.device)
    )
    for name, value in batch.physical_tensors().items():
        assert torch.equal(value[0], completed_state[name])
        assert torch.equal(value[1], batch._initial[name][1])
    for name, value in old_diagnostics.items():
        assert torch.equal(value, old_diagnostic_values[name])

    _obs, reward, terminated, truncated, info = batch.step(actions)
    assert torch.equal(
        batch.time, torch.tensor([batch.horizon, 1], device=batch.device)
    )
    assert terminated[0] and not terminated[1]
    assert not truncated.any()
    assert reward[0] == torch.zeros_like(reward[0])
    assert info["cost"][0] == torch.zeros_like(info["cost"][0])
    for name, value in batch.physical_tensors().items():
        assert torch.equal(value[0], completed_state[name])
    for name, value in old_diagnostics.items():
        assert torch.equal(value, old_diagnostic_values[name])


def test_energy_policy_views_exclude_full_future_exogenous_series(tmp_path):
    gtep_config = _write_config(
        tmp_path, "gtep-policy-view.json", generate_gtep_config("xxs", seed=53)
    )
    gtep_type = load_environment_module(GTEP_DIRECTORY).Generator_transmission_expansion_env
    gtep_native = gtep_type(
        "gtep-policy-view", config_file=gtep_config, device="cpu", seed=59
    )
    gtep_native.reset(seed=59)
    gtep_batch = _load_batched(GTEP_DIRECTORY)(gtep_native, num_envs=1, device="cpu")
    gtep_view = gtep_batch.policy_view()
    assert "Dem" in gtep_view.state
    for name in (
        "actual_truth", "demand", "exogenous", "forecast_model", "config_file"
    ):
        assert not hasattr(gtep_view, name)

    grid_config = _write_config(
        tmp_path, "grid-policy-view.json", generate_grid_storage_config("xxs", seed=61)
    )
    grid_type = load_environment_module(GRID_DIRECTORY).BatteryOperationEnv
    grid_native = grid_type(
        "Battery-v0", config_file=grid_config, device="cpu", seed=67
    )
    grid_native.reset(seed=67)
    grid_batch = _load_batched(GRID_DIRECTORY)(grid_native, num_envs=1, device="cpu")
    grid_view = grid_batch.policy_view()
    assert "demand_window" in grid_view.state
    for name in (
        "actual_truth", "PowerDemandAtBus", "demand", "exogenous",
        "forecast_model", "_config_document", "config_file",
    ):
        assert not hasattr(grid_view, name)

    uc_config = generate_unit_commitment_config(
        "xxs", seed=71, env_id="UC-v0", production_price_profile=[0.8, 1.4, 1.0]
    )
    uc_path = _write_config(tmp_path, "uc-policy-view.json", uc_config)
    uc_type = load_environment_module("UnitCommitment").UnitCommitmentMasterEnv
    uc_native = uc_type("UC-v0", config_file=uc_path, device="cpu", seed=73)
    uc_native.reset(seed=73)
    uc_batch = _load_batched("UnitCommitment")(uc_native, num_envs=1, device="cpu")
    uc_view = uc_batch.policy_view()
    assert uc_view.D_forecast.shape[0] == uc_batch.forecast_length
    assert uc_view.production_price_forecast.shape[0] == uc_batch.forecast_length
    for name in (
        "actual_truth", "deterministic_demand", "production_price_profile",
        "_configured_production_price_profile", "exogenous", "forecast_model",
        "price_forecast_model", "env_config", "config_file",
    ):
        assert not hasattr(uc_view, name)
