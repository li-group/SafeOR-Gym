"""Environment-independent safety and learning diagnostics."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from statistics import NormalDist
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


def _array(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


@dataclass
class EpisodeDiagnostics:
    """Online metrics explaining return, feasibility, and observation quality."""

    cost_limit: float = 0.0
    numerical_cost_tolerance: float = 1e-5
    reward_sum: float = 0.0
    cost_sum: float = 0.0
    effective_cost_sum: float = 0.0
    violation_count: int = 0
    violation_magnitude_sum: float = 0.0
    violation_magnitude_max: float = 0.0
    action_saturation_sum: float = 0.0
    state_staleness_count: int = 0
    forecast_error_sum: float = 0.0
    forecast_abs_error_sum: float = 0.0
    forecast_squared_error_sum: float = 0.0
    forecast_count: int = 0
    nonfinite_count: int = 0
    steps: int = 0
    _previous_observation: np.ndarray | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        try:
            tolerance = float(self.numerical_cost_tolerance)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("numerical_cost_tolerance must be finite and nonnegative") from exc
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("numerical_cost_tolerance must be finite and nonnegative")
        self.numerical_cost_tolerance = tolerance

    def reset(self, observation: Any | None = None) -> None:
        limit = self.cost_limit
        tolerance = self.numerical_cost_tolerance
        self.__dict__.update(
            EpisodeDiagnostics(
                cost_limit=limit,
                numerical_cost_tolerance=tolerance,
            ).__dict__
        )
        if observation is not None:
            self._previous_observation = _array(observation).copy()

    def update(
        self,
        *,
        reward: float,
        cost: float,
        observation: Any,
        action: Any,
        action_low: Any,
        action_high: Any,
        violation_magnitude: float | None = None,
        forecast: Any | None = None,
        realization: Any | None = None,
    ) -> dict[str, float | int | bool]:
        observation_array = _array(observation)
        action_array = _array(action)
        low = _array(action_low)
        high = _array(action_high)
        raw_cost = float(cost)
        raw_magnitude = float(
            raw_cost if violation_magnitude is None else violation_magnitude
        )
        if not np.isfinite(raw_cost) or raw_cost < 0:
            raise ValueError("cost must be finite and nonnegative")
        if not np.isfinite(raw_magnitude) or raw_magnitude < 0:
            raise ValueError("violation_magnitude must be finite and nonnegative")

        self.steps += 1
        self.reward_sum += float(reward)
        self.cost_sum += raw_cost
        report_step = raw_cost >= self.numerical_cost_tolerance
        if report_step:
            self.effective_cost_sum += raw_cost
        magnitude = raw_magnitude if report_step else 0.0
        violated = report_step and magnitude > 0.0
        self.violation_count += int(violated)
        self.violation_magnitude_sum += magnitude
        self.violation_magnitude_max = max(self.violation_magnitude_max, magnitude)

        finite_width = np.isfinite(high - low) & ((high - low) > 0)
        if finite_width.any():
            tolerance = 1e-6 * np.maximum(1.0, np.abs(high - low))
            saturated = ((action_array - low) <= tolerance) | ((high - action_array) <= tolerance)
            self.action_saturation_sum += float(np.mean(saturated[finite_width]))

        if self._previous_observation is not None and observation_array.shape == self._previous_observation.shape:
            self.state_staleness_count += int(np.array_equal(observation_array, self._previous_observation))
        self._previous_observation = observation_array.copy()
        self.nonfinite_count += int(np.size(observation_array) - np.count_nonzero(np.isfinite(observation_array)))

        if forecast is not None and realization is not None:
            forecast_array, realization_array = np.broadcast_arrays(_array(forecast), _array(realization))
            error = forecast_array - realization_array
            finite = np.isfinite(error)
            if finite.any():
                values = error[finite]
                self.forecast_error_sum += float(values.sum())
                self.forecast_abs_error_sum += float(np.abs(values).sum())
                self.forecast_squared_error_sum += float(np.square(values).sum())
                self.forecast_count += int(values.size)

        return self.snapshot()

    def snapshot(self) -> dict[str, float | int | bool]:
        steps = max(self.steps, 1)
        forecast_count = max(self.forecast_count, 1)
        return {
            "episode_reward": self.reward_sum,
            "episode_cost": self.effective_cost_sum,
            "raw_episode_cost": self.cost_sum,
            "effective_episode_cost": self.effective_cost_sum,
            "numerical_cost_tolerance": self.numerical_cost_tolerance,
            "violation_count": self.violation_count,
            "violation_rate": self.violation_count / steps,
            "violation_magnitude_mean": self.violation_magnitude_sum / steps,
            "violation_magnitude_max": self.violation_magnitude_max,
            "feasible": self.violation_count == 0,
            "cost_limit": self.cost_limit,
            "cost_limit_exceeded": self.effective_cost_sum > self.cost_limit,
            "raw_cost_limit_exceeded": self.cost_sum > self.cost_limit,
            "action_saturation_rate": self.action_saturation_sum / steps,
            "state_staleness_rate": self.state_staleness_count / steps,
            "forecast_bias": self.forecast_error_sum / forecast_count,
            "forecast_mae": self.forecast_abs_error_sum / forecast_count,
            "forecast_rmse": (self.forecast_squared_error_sum / forecast_count) ** 0.5,
            "nonfinite_count": self.nonfinite_count,
            "steps": self.steps,
        }


@dataclass(frozen=True)
class PolicyEvaluation:
    policy: str
    reward_mean: float
    reward_std: float
    reward_ci95: float
    cost_mean: float
    cost_std: float
    cost_ci95: float
    violation_rate: float
    violation_magnitude_mean: float
    feasible_episode_rate: float
    pareto_optimal: bool = False


def _mean_std_ci(values: Sequence[float]) -> tuple[float, float, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise ValueError("at least one episode is required")
    mean = float(array.mean())
    std = float(array.std(ddof=1)) if array.size > 1 else 0.0
    ci = NormalDist().inv_cdf(0.975) * std / np.sqrt(array.size)
    return mean, std, float(ci)


def pareto_mask(reward: Sequence[float], cost: Sequence[float]) -> np.ndarray:
    """Return points not dominated when reward is maximized and cost minimized."""

    rewards = np.asarray(reward, dtype=np.float64)
    costs = np.asarray(cost, dtype=np.float64)
    if rewards.shape != costs.shape or rewards.ndim != 1:
        raise ValueError("reward and cost must be one-dimensional arrays of equal size")
    mask = np.ones(rewards.size, dtype=bool)
    for index in range(rewards.size):
        dominates = (
            (rewards >= rewards[index])
            & (costs <= costs[index])
            & ((rewards > rewards[index]) | (costs < costs[index]))
        )
        mask[index] = not bool(np.any(dominates))
    return mask


def build_pareto_report(
    episodes: Iterable[Mapping[str, Any]],
    *,
    policy_key: str = "policy",
) -> list[PolicyEvaluation]:
    """Aggregate episode metrics and identify the reward--cost Pareto frontier."""

    groups: dict[str, list[Mapping[str, Any]]] = {}
    for episode in episodes:
        groups.setdefault(str(episode[policy_key]), []).append(episode)
    evaluations: list[PolicyEvaluation] = []
    for policy, rows in sorted(groups.items()):
        reward_mean, reward_std, reward_ci = _mean_std_ci([float(row["episode_reward"]) for row in rows])
        cost_mean, cost_std, cost_ci = _mean_std_ci(
            [
                float(
                    row["effective_episode_cost"]
                    if "effective_episode_cost" in row
                    else row["episode_cost"]
                )
                for row in rows
            ]
        )
        evaluations.append(
            PolicyEvaluation(
                policy=policy,
                reward_mean=reward_mean,
                reward_std=reward_std,
                reward_ci95=reward_ci,
                cost_mean=cost_mean,
                cost_std=cost_std,
                cost_ci95=cost_ci,
                violation_rate=float(np.mean([float(row["violation_rate"]) for row in rows])),
                violation_magnitude_mean=float(np.mean([float(row["violation_magnitude_mean"]) for row in rows])),
                feasible_episode_rate=float(np.mean([bool(row["feasible"]) for row in rows])),
            )
        )
    frontier = pareto_mask(
        [evaluation.reward_mean for evaluation in evaluations],
        [evaluation.cost_mean for evaluation in evaluations],
    )
    return [
        PolicyEvaluation(**{**asdict(evaluation), "pareto_optimal": bool(frontier[index])})
        for index, evaluation in enumerate(evaluations)
    ]


def format_pareto_report(evaluations: Sequence[PolicyEvaluation]) -> str:
    """Render an evaluation table suitable for experiment artifacts."""

    header = (
        "| Policy | Reward mean ± 95% CI | Cost mean ± 95% CI | "
        "Violation rate | Mean magnitude | Feasible episodes | Pareto |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: | :---: |"
    )
    rows = [header]
    for result in evaluations:
        rows.append(
            f"| {result.policy} | {result.reward_mean:.6g} ± {result.reward_ci95:.3g} | "
            f"{result.cost_mean:.6g} ± {result.cost_ci95:.3g} | "
            f"{result.violation_rate:.3%} | {result.violation_magnitude_mean:.6g} | "
            f"{result.feasible_episode_rate:.3%} | {'yes' if result.pareto_optimal else 'no'} |"
        )
    return "\n".join(rows) + "\n"


__all__ = [
    "EpisodeDiagnostics",
    "PolicyEvaluation",
    "build_pareto_report",
    "format_pareto_report",
    "pareto_mask",
]
