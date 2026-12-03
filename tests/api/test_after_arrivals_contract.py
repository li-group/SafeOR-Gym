"""Decision-boundary inventory contracts through the formal CPU API."""

import numpy as np
import pytest

from algorithms.random_agents.base import RandomAgent
from environments.gymnasium_api import make_gymnasium_env


@pytest.mark.parametrize("family", ["rtn", "stn", "supply_chain"])
@pytest.mark.parametrize("difficulty", ["xxs", "m"])
@pytest.mark.parametrize("forecast_mode", ["deterministic", "unbiased"])
def test_random_rollouts_publish_after_arrivals_states(family, difficulty, forecast_mode):
    env = make_gymnasium_env(
        family, difficulty=difficulty, seed=17, forecast_mode=forecast_mode
    )
    try:
        observation, _ = env.reset(seed=17)
        native = env.legacy_env
        agent = RandomAgent(env.action_space, seed=42)
        for transition in range(native.T + 1):
            assert env.observation_space.contains(observation)
            if family in {"rtn", "stn"}:
                np.testing.assert_allclose(
                    observation[:len(native.resources)], native.inventory
                )
                assert all(
                    int(due) > native.t
                    for due, entries in native.delayed_production_queue.items()
                    if entries
                ), "returned observation has unprocessed due-now deliveries"
            else:
                for index, node in enumerate(native.main_nodes):
                    assert native.state["on_hand_inventory"][node] == pytest.approx(
                        native.I[native.t, index]
                    )
                for route in native.reordering_routes:
                    assert sum(native.state["pipeline_inventory"][route]) == pytest.approx(
                        native.Tt[route][native.t], abs=1e-5
                    )
                for route in native.retailer_routes:
                    assert native.state["backlog"][route] == pytest.approx(
                        native.Bb[route][native.t + 1]
                    )
                np.testing.assert_allclose(observation, native._get_state())
            if transition == native.T:
                break
            observation, reward, terminated, truncated, info = env.step(agent.act(observation))
            assert np.isfinite(reward) and np.isfinite(info["cost"])
            assert not truncated
            assert terminated == (transition + 1 == native.T)
    finally:
        env.close()
