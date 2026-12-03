"""Sequential PettingZoo forecaster/controller supply-chain benchmark."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
from gymnasium import spaces
from pettingzoo import AECEnv

from ..config_generators.network import generate_supply_chain_config
from ..gymnasium_api import _load
from .scenarios import HISTORY, WINDOW, generate_scenario, split_seed
from .tools import LEADS, TOOL_NAMES, ToolResult, run_tool


SUPPLY_DIRECTORY = "Multi-Echelon Supply Chain (InvMgmtEnv)"


class SupplyChainForecastAECEnv(AECEnv):
    """Forecaster queries tools, publishes one result, then controller orders."""

    metadata = {"name": "safeor_supply_forecast_v0", "render_modes": []}
    possible_agents = ["forecaster", "controller"]

    def __init__(
        self,
        *,
        difficulty: str = "l",
        split: str = "train",
        scenario_index: int = 0,
        regime: str = "mixed",
        query_budget: int = 2,
    ) -> None:
        super().__init__()
        if query_budget != 2:
            raise ValueError("benchmark-v0 uses exactly two forecast-tool queries per period")
        self.split = split
        self.scenario_index = int(scenario_index)
        self.regime = regime
        self.query_budget = query_budget
        self._owned = tempfile.TemporaryDirectory(prefix="safeor-marl-")
        config = generate_supply_chain_config(difficulty, seed=split_seed(split, scenario_index))
        init = config["env_init_cfgs"]
        init["lookahead_horizon"] = WINDOW
        for node in init["initial_inv"]:
            init["initial_inv"][node] = min(init["initial_inv"][node], 10.0)
        for index, route in enumerate(init["lead_times"]):
            init["lead_times"][route] = 2 + index % 4
        path = Path(self._owned.name) / "config.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        cls = _load(SUPPLY_DIRECTORY).InvMgmtEnv
        self._legacy = cls("SupplyChain-v0", config_file=str(path), device="cpu")
        self.routes = tuple(self._legacy.retailer_routes)
        self.order_routes = tuple(self._legacy.reordering_routes)
        self.horizon = int(self._legacy.T)
        self.route_count = len(self.routes)
        self.order_count = len(self.order_routes)
        self.main_count = len(self._legacy.main_nodes)
        self._route_capacity = np.asarray(
            [self._legacy.reordering_route_capacity[route] for route in self.order_routes], dtype=np.float32
        )
        self._lead_times = np.asarray(
            [self._legacy.lead_times[route] for route in self.order_routes], dtype=np.int32
        )
        self._destinations = np.asarray(
            [self._legacy.main_nodes.index(route[1]) for route in self.order_routes], dtype=np.int32
        )
        self._retailer_nodes = np.asarray([route[0] for route in self.routes], dtype=np.int32)
        self._forecast_space = spaces.Box(0, np.inf, shape=(self.route_count, WINDOW), dtype=np.float32)
        self._observation_spaces = {
            "forecaster": spaces.Dict({
                "history": spaces.Box(0, np.inf, shape=(self.route_count, HISTORY), dtype=np.float32),
                "exact_demand": spaces.Box(0, np.inf, shape=(self.route_count,), dtype=np.float32),
                "tool_forecasts": spaces.Box(0, np.inf, shape=(4, self.route_count, LEADS), dtype=np.float32),
                "tool_backtest_mae": spaces.Box(0, np.inf, shape=(4,), dtype=np.float32),
                "queried": spaces.MultiBinary(4),
                "action_mask": spaces.MultiBinary(8),
                "time": spaces.Discrete(self.horizon + 1),
            }),
            "controller": spaces.Dict({
                "forecast": self._forecast_space,
                "on_hand": spaces.Box(-np.inf, np.inf, shape=(self.main_count,), dtype=np.float32),
                "pipeline": spaces.Box(-np.inf, np.inf, shape=(self.order_count, 5), dtype=np.float32),
                "backlog": spaces.Box(0, np.inf, shape=(self.route_count,), dtype=np.float32),
                "route_capacity": spaces.Box(0, np.inf, shape=(self.order_count,), dtype=np.float32),
                "lead_times": spaces.Box(0, 5, shape=(self.order_count,), dtype=np.int32),
                "destination_index": spaces.Box(0, self.main_count, shape=(self.order_count,), dtype=np.int32),
                "retailer_index": spaces.Box(0, self.main_count, shape=(self.route_count,), dtype=np.int32),
                "time": spaces.Discrete(self.horizon + 1),
            }),
        }
        self._action_spaces = {
            "forecaster": spaces.Discrete(8),
            "controller": self._legacy.action_space,
        }
        self.reset()

    def observation_space(self, agent: str) -> spaces.Space:
        return self._observation_spaces[agent]

    def action_space(self, agent: str) -> spaces.Space:
        return self._action_spaces[agent]

    def _context(self) -> np.ndarray:
        offset = self._legacy.t
        return self._scenario.series[:, offset + 1:offset + HISTORY + 1].copy()

    def _exact(self) -> np.ndarray:
        return self._scenario.series[:, HISTORY + self._legacy.t].copy()

    def _action_mask(self) -> np.ndarray:
        mask = np.zeros(8, dtype=np.int8)
        if self._period_query_count < self.query_budget:
            mask[:4] = 1
        for index in self._queried:
            mask[4 + index] = 1
        return mask

    def observe(self, agent: str) -> dict:
        if agent == "forecaster":
            results = np.zeros((4, self.route_count, LEADS), dtype=np.float32)
            scores = np.zeros(4, dtype=np.float32)
            for index, result in self._queried.items():
                results[index] = result.forecast
                scores[index] = result.backtest_mae
            return {
                "history": self._context() if self._legacy.t < self.horizon else np.zeros((self.route_count, HISTORY), dtype=np.float32),
                "exact_demand": self._exact() if self._legacy.t < self.horizon else np.zeros(self.route_count, dtype=np.float32),
                "tool_forecasts": results,
                "tool_backtest_mae": scores,
                "queried": np.asarray([index in self._queried for index in range(4)], dtype=np.int8),
                "action_mask": self._action_mask(),
                "time": self._legacy.t,
            }
        if agent != "controller":
            raise ValueError(f"unknown agent {agent!r}")
        state = self._legacy.state
        pipeline = np.zeros((self.order_count, 5), dtype=np.float32)
        for index, route in enumerate(self.order_routes):
            values = np.asarray(state["pipeline_inventory"][route], dtype=np.float32)
            pipeline[index, : min(5, len(values))] = values[:5]
        forecast = self._published.copy() if self._published is not None else np.zeros(
            (self.route_count, WINDOW), dtype=np.float32
        )
        on_hand = np.asarray([state["on_hand_inventory"][node] for node in self._legacy.main_nodes], dtype=np.float32)
        return {
            "forecast": forecast,
            "on_hand": on_hand,
            "pipeline": pipeline,
            "backlog": np.asarray([state["backlog"][route] for route in self.routes], dtype=np.float32),
            "route_capacity": self._route_capacity.copy(),
            "lead_times": self._lead_times.copy(),
            "destination_index": self._destinations.copy(),
            "retailer_index": np.asarray(
                [self._legacy.main_nodes.index(node) for node in self._retailer_nodes], dtype=np.int32
            ),
            "time": self._legacy.t,
        }

    def reset(self, seed: int | None = None, options: dict | None = None) -> None:
        # PettingZoo's API probe passes unrelated options; v0 has no options.
        index = self.scenario_index if seed is None else int(seed)
        scenario_seed = split_seed(self.split, index)
        self._legacy.reset(seed=scenario_seed)
        self._scenario = generate_scenario(
            scenario_seed, routes=self.route_count, horizon=self.horizon, regime=self.regime
        )
        for route_index, route in enumerate(self.routes):
            self._legacy.demand[route] = self._scenario.series[route_index, HISTORY:].copy()
        self._legacy._reset_forecast_models()
        self._legacy._refresh_demand_window()
        self._queried: dict[int, ToolResult] = {}
        self._published: np.ndarray | None = None
        self._predictions: list[tuple[int, np.ndarray]] = []
        self._lead_errors = np.zeros(LEADS, dtype=np.float64)
        self._lead_counts = np.zeros(LEADS, dtype=np.int64)
        self._selection_counts = np.zeros(4, dtype=np.int64)
        self._query_count = 0
        self._period_query_count = 0
        self._tool_runtime = 0.0
        self._episode_reward = 0.0
        self._episode_cost = 0.0
        self._violation_count = 0
        self.agents = self.possible_agents[:]
        self.agent_selection = "forecaster"
        self.rewards = {agent: 0.0 for agent in self.agents}
        self._cumulative_rewards = {agent: 0.0 for agent in self.agents}
        self.terminations = {agent: False for agent in self.agents}
        self.truncations = {agent: False for agent in self.agents}
        self.infos = {agent: {} for agent in self.agents}

    def _diagnostics(self) -> dict:
        steps = max(1, self._legacy.t)
        return {
            "episode_reward": self._episode_reward,
            "episode_cost": self._episode_cost,
            "operating_steps": self._legacy.t,
            "violation_magnitude_mean": self._episode_cost / steps,
            "violation_rate": self._violation_count / steps,
            "forecast_mae_by_lead": np.divide(
                self._lead_errors, np.maximum(1, self._lead_counts)
            ).astype(np.float32),
            "forecast_counts_by_lead": self._lead_counts.copy(),
            "model_selections": self._selection_counts.copy(),
            "tool_calls": self._query_count,
            "tool_runtime_seconds": self._tool_runtime,
        }

    def step(self, action) -> None:
        if self.terminations[self.agent_selection] or self.truncations[self.agent_selection]:
            self._was_dead_step(action)
            return
        agent = self.agent_selection
        self._cumulative_rewards[agent] = 0.0
        self._clear_rewards()
        if agent == "forecaster":
            command = int(action)
            if command != action or not 0 <= command < 8 or not self._action_mask()[command]:
                raise ValueError("forecast command is not allowed by action_mask")
            if command < 4:
                result = run_tool(TOOL_NAMES[command], self._context())
                self._queried[command] = result
                self._query_count += 1
                self._period_query_count += 1
                self._tool_runtime += result.runtime_seconds
            else:
                index = command - 4
                self._published = np.concatenate(
                    (self._exact()[:, None], self._queried[index].forecast), axis=1
                )
                self._selection_counts[index] += 1
                self._predictions.append((self._legacy.t, self._queried[index].forecast.copy()))
                self.agent_selection = "controller"
        else:
            values = np.asarray(action, dtype=np.float32)
            if values.shape != self._legacy.action_space.shape or not np.isfinite(values).all():
                raise ValueError("controller action has invalid shape or non-finite values")
            if not self._legacy.action_space.contains(values):
                raise ValueError("controller action is outside its action space")
            self._legacy.step(values)
            reward, cost = float(self._legacy.reward), float(self._legacy.cost)
            self._episode_reward += reward
            self._episode_cost += cost
            self._violation_count += int(cost > 0.0)
            current = self._legacy.t
            if current < self.horizon:
                target = self._scenario.series[:, HISTORY + current]
                for issue, prediction in self._predictions:
                    lead = current - issue
                    if 1 <= lead <= LEADS:
                        self._lead_errors[lead - 1] += float(np.abs(prediction[:, lead - 1] - target).sum())
                        self._lead_counts[lead - 1] += self.route_count
            self._predictions = [entry for entry in self._predictions if current - entry[0] < LEADS]
            self.rewards = {member: reward for member in self.agents}
            public_info = {"cost": cost, "diagnostics": self._diagnostics()}
            self.infos = {member: public_info.copy() for member in self.agents}
            ended = current >= self.horizon
            self.terminations = {member: ended for member in self.agents}
            self._queried = {}
            self._period_query_count = 0
            self._published = None
            self.agent_selection = "forecaster"
        self._accumulate_rewards()

    def _evaluator_publish_oracle(self) -> None:
        """Evaluator-only upper bound; never exposed in agent observations."""

        if self.agent_selection != "forecaster" or self.terminations["forecaster"]:
            raise RuntimeError("oracle can only publish on a live forecaster turn")
        current = self._legacy.t
        target = np.minimum(current + np.arange(1, WINDOW), self.horizon - 1)
        future = self._scenario.series[:, HISTORY + target]
        self._published = np.concatenate((self._exact()[:, None], future), axis=1)
        self._predictions.append((current, future.copy()))
        self._clear_rewards()
        self.agent_selection = "controller"
        self._accumulate_rewards()

    def close(self) -> None:
        self._legacy.close()
        self._owned.cleanup()


def make_supply_chain_forecast_env(**kwargs) -> SupplyChainForecastAECEnv:
    return SupplyChainForecastAECEnv(**kwargs)


__all__ = ["SupplyChainForecastAECEnv", "make_supply_chain_forecast_env"]
