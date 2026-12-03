"""Independent contracts for the native-family batched base."""
from types import SimpleNamespace

import gymnasium.spaces as spaces
import numpy as np
import pytest
import torch

from environments.batched_native import BatchedNativeEnv
from environments.exogenous import EpisodeExogenousData


class _Toy(BatchedNativeEnv):
    family = "rtn"

    def _compile(self, native):
        self.register_state(inventory=self.expand([1.0, 2.0]))

    def _transition(self, actions):
        self.inventory = self.inventory + actions
        return actions.sum(1), self.threshold((self.inventory - 4).clamp_min(0)).sum(1)

    def observe(self):
        return torch.cat((self.inventory, self.window().flatten(1), self.time[:, None].to(self.dtype)), dim=1)

    def policy_view(self, index=0):
        return self._base_policy_view(index)


def _prototype():
    return SimpleNamespace(
        T=3, t=0, forecast_horizon=2, demand={"product": [-1.0, -2.0, -3.0]},
        action_space=spaces.Box(-1, 1, (2,), dtype=np.float32),
        observation_space=spaces.Box(-np.inf, np.inf, (5,), dtype=np.float32),
        exogenous_data=EpisodeExogenousData({"utility_prices": np.zeros((3, 0))}),
        exogenous_series_layout={"utility_prices": ()},
    )


def test_base_batched_steps_masks_forecasts_and_freezes_terminal_lanes():
    env = _Toy(_prototype(), num_envs=3)
    obs, info = env.reset()
    assert obs.shape == (3, 5)
    torch.testing.assert_close(obs[:, 2:4], torch.tensor([[-1., -2.]]).expand(3, -1))
    action = torch.tensor([[1., 1.], [0., 0.], [-1., -1.]])
    for _ in range(3):
        obs, reward, term, trunc, info = env.step(action)
    assert term.tolist() == [True] * 3
    assert not trunc.any()
    torch.testing.assert_close(obs[:, 2:4], torch.zeros(3, 2))
    torch.testing.assert_close(info["cost"], torch.tensor([1., 0., 0.], dtype=torch.float64))
    frozen = env.inventory.clone()
    obs, reward, term, trunc, info = env.step(action)
    torch.testing.assert_close(env.inventory, frozen)
    torch.testing.assert_close(reward, torch.zeros(3))
    torch.testing.assert_close(env.cumulative_reward, torch.tensor([6., 0., -6.], dtype=torch.float64))
    env.reset(mask=torch.tensor([False, True, False]))
    torch.testing.assert_close(env.time, torch.tensor([3, 0, 3]))
    torch.testing.assert_close(env.inventory[1], torch.tensor([1., 2.]))
    env.step(action)
    torch.testing.assert_close(env.time, torch.tensor([3, 1, 3]))


def test_supplied_windows_cannot_replace_known_immediate_data():
    env = _Toy(_prototype(), num_envs=2)
    env.set_forecast_trace(torch.full((4, 2, 1), 99.))
    window = env.window()
    torch.testing.assert_close(window[:, 0, 0], torch.tensor([-1., -1.]))
    torch.testing.assert_close(window[:, 1, 0], torch.tensor([99., 99.]))


def test_noise_replay_and_masked_reset_do_not_change_other_lanes():
    env = _Toy(_prototype(), num_envs=2, forecast_mode="unbiased", noise_std=1., seed=9)
    other = _Toy(_prototype(), num_envs=2, forecast_mode="unbiased", noise_std=1., seed=9)
    torch.testing.assert_close(env.window(), other.window())
    before = env.window()[1].clone()
    env.reset(mask=[True, False], seed=10)
    torch.testing.assert_close(env.window()[1], before)
    torch.testing.assert_close(env.window()[:, 0, 0], torch.tensor([-1., -1.]))


def test_rtn_overestimate_is_negative_with_exact_current_and_padding():
    env = _Toy(_prototype(), forecast_mode="overestimate", forecast_bias=1.)
    torch.testing.assert_close(env.window(), torch.tensor([[[-1.], [-3.]]]))
    env.time[:] = 2
    torch.testing.assert_close(env.window(), torch.tensor([[[-3.], [0.]]]))


def test_base_hot_path_never_exports_tensors_to_host(monkeypatch):
    env = _Toy(_prototype(), num_envs=8)
    actions = torch.zeros(8, 2)
    def forbid(*args, **kwargs):
        raise AssertionError("host tensor export in batched hot path")
    for name in ("cpu", "numpy", "item"):
        monkeypatch.setattr(torch.Tensor, name, forbid)
    env.reset()
    env.step(actions)
    env.window()


def test_reset_can_supply_independent_initial_points():
    env = _Toy(_prototype(), num_envs=2)
    env.reset(initial_state={"inventory": [[3., 4.], [5., 6.]]})
    torch.testing.assert_close(env.inventory, torch.tensor([[3., 4.], [5., 6.]]))
    with pytest.raises(ValueError):
        env.reset(initial_state={"unknown": [[1.], [2.]]})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_base_hot_path_stays_cuda_resident():
    env = _Toy(_prototype(), num_envs=64, device="cuda")
    obs, info = env.reset()
    obs, reward, term, trunc, info = env.step(torch.zeros(64, 2, device="cuda"))
    tensors = [obs, reward, term, trunc, env.truth, env.time, env.inventory, info["cost"]]
    assert all(value.device.type == "cuda" for value in tensors)
