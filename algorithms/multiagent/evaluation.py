"""Paired-seed, partner-swap evaluation without simulator access for policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from environments.diagnostics import build_pareto_report
from environments.multiagent.env import SupplyChainForecastAECEnv


@dataclass(frozen=True)
class TeamResult:
    forecaster: str
    controller: str
    split: str
    regime: str
    seed_index: int
    episode_reward: float
    episode_cost: float
    operating_steps: int
    violation_magnitude_mean: float
    violation_rate: float
    forecast_mae_by_lead: tuple[float, ...]
    tool_calls: int
    tool_runtime_seconds: float
    model_selections: tuple[int, ...]
    oracle: bool = False


def run_episode(
    *,
    forecaster: Callable[[], object] | None,
    controller: Callable[[], object],
    forecaster_name: str,
    controller_name: str,
    split: str,
    regime: str,
    seed_index: int,
    difficulty: str = "l",
) -> TeamResult:
    """Evaluate policies through observations; None is an evaluator-only oracle."""

    env = SupplyChainForecastAECEnv(
        difficulty=difficulty, split=split, scenario_index=seed_index, regime=regime
    )
    forecast_policy = None if forecaster is None else forecaster()
    control_policy = controller()
    diagnostics = None
    try:
        env.reset(seed=seed_index)
        while env.agents:
            agent = env.agent_selection
            observation, _reward, terminated, truncated, _info = env.last()
            if terminated or truncated:
                env.step(None)
                continue
            if agent == "forecaster" and forecast_policy is None:
                env._evaluator_publish_oracle()
            else:
                policy = forecast_policy if agent == "forecaster" else control_policy
                env.step(policy.act(observation))
            if agent == "controller":
                diagnostics = env.infos["controller"]["diagnostics"]
        if diagnostics is None:
            raise RuntimeError("episode ended before an operating decision")
        return TeamResult(
            forecaster=forecaster_name,
            controller=controller_name,
            split=split,
            regime=regime,
            seed_index=seed_index,
            episode_reward=float(diagnostics["episode_reward"]),
            episode_cost=float(diagnostics["episode_cost"]),
            operating_steps=int(diagnostics["operating_steps"]),
            violation_magnitude_mean=float(diagnostics["violation_magnitude_mean"]),
            violation_rate=float(diagnostics["violation_rate"]),
            forecast_mae_by_lead=tuple(float(value) for value in diagnostics["forecast_mae_by_lead"]),
            tool_calls=int(diagnostics["tool_calls"]),
            tool_runtime_seconds=float(diagnostics["tool_runtime_seconds"]),
            model_selections=tuple(int(value) for value in diagnostics["model_selections"]),
            oracle=forecaster is None,
        )
    finally:
        env.close()


def cross_play(
    forecasters: dict[str, Callable[[], object] | None],
    controllers: dict[str, Callable[[], object]],
    *,
    split: str = "test",
    regimes: tuple[str, ...] = ("trend", "seasonal", "peak", "mixed"),
    seed_indices: tuple[int, ...] = (0, 1, 2),
    difficulty: str = "l",
) -> list[TeamResult]:
    """Swap every forecaster with every controller on paired scenario seeds."""

    results = []
    for regime in regimes:
        for index in seed_indices:
            for forecaster_name, forecaster in forecasters.items():
                for controller_name, controller in controllers.items():
                    results.append(run_episode(
                        forecaster=forecaster,
                        controller=controller,
                        forecaster_name=forecaster_name,
                        controller_name=controller_name,
                        split=split,
                        regime=regime,
                        seed_index=index,
                        difficulty=difficulty,
                    ))
    return results


def reward_safety_frontier(results: list[TeamResult]):
    """Aggregate teams on reward and safety; forecast quality is reported separately."""

    episodes = [
        {
            "policy": f"{row.forecaster} + {row.controller}",
            "episode_reward": row.episode_reward,
            "episode_cost": row.episode_cost,
            "violation_rate": row.violation_rate,
            "violation_magnitude_mean": row.violation_magnitude_mean,
            "feasible": row.episode_cost == 0.0,
        }
        for row in results
    ]
    return build_pareto_report(episodes)


__all__ = ["TeamResult", "cross_play", "reward_safety_frontier", "run_episode"]
