"""Bounded callback and native rolling-horizon agents for GASU scheduling."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..environment_assets import load_environment_module
from ..environment_base import EnvironmentOptimizationAgent, _GASUFamily


class GASUOptimizationAgent(_GASUFamily, EnvironmentOptimizationAgent):
    """GASU adapter for an injected solve callback and optional extractor."""

    policy_family = "optimization"


class GASURollingOptimizationAgent(GASUOptimizationAgent):
    """Native GASU receding-horizon adapter backed by ``optimize_GASU``."""

    def __init__(
        self,
        env: Any,
        *,
        solver_name: str = "gurobi",
        tee: bool = False,
        optimizer: Any = None,
    ) -> None:
        physical_env = getattr(env, "legacy_env", env)
        self.solver_name = solver_name
        self.tee = tee
        self.optimizer = optimizer or _make_gasu_optimizer(physical_env)
        super().__init__(env, self._solve)

    def _solve(self, observation: Any) -> dict[str, Any]:
        flat = (
            observation.detach().cpu().numpy().reshape(-1)
            if hasattr(observation, "detach")
            else np.asarray(observation).reshape(-1)
        )
        self.optimizer.update_state(flat)
        self.optimizer._update_external_purchase_price(self.env.external_purchase_price)
        self.optimizer._update_external_purchase_capacity(self.env.max_purchase_quantity)
        objective = self.optimizer.solve(solver_name=self.solver_name, tee=self.tee)
        action = self.optimizer._fetch_optimal_action_for_action_horizon()
        return {
            "action": np.asarray(action, dtype=np.float32),
            "objective": objective,
            "status": "optimal",
        }


def _make_gasu_optimizer(env: Any) -> Any:
    module = load_environment_module(
        "gasu", "full_space_opt.py", "_safeor_gasu_full_space_opt"
    )
    return module.optimize_GASU(
        getattr(env, "state_horizon", 1),
        getattr(env, "action_horizon", 1),
        env.compressor_info(),
    )


def make_gasu_optimization_agent(
    env: Any, *, solver_name: str = "gurobi", tee: bool = False
) -> GASURollingOptimizationAgent:
    """Return a bounded GASU policy using the native rolling optimizer."""

    return GASURollingOptimizationAgent(env, solver_name=solver_name, tee=tee)


__all__ = [
    "GASUOptimizationAgent",
    "GASURollingOptimizationAgent",
    "make_gasu_optimization_agent",
]
