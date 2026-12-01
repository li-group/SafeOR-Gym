"""Bounded callback and native rolling-horizon agents for ASU scheduling."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..environment_assets import environment_asset_path, load_environment_module
from ..environment_base import EnvironmentOptimizationAgent, _ASUFamily


class ASUOptimizationAgent(_ASUFamily, EnvironmentOptimizationAgent):
    """ASU adapter for an injected solve callback and optional extractor."""

    policy_family = "optimization"


class ASURollingOptimizationAgent(ASUOptimizationAgent):
    """Native ASU receding-horizon adapter backed by ``optimize_ASU``."""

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
        self.optimizer = optimizer or _make_asu_optimizer(physical_env)
        super().__init__(env, self._solve)

    def _solve(self, _observation: Any) -> dict[str, Any]:
        state = self.env._get_state(mode="dict")
        self.optimizer._reset_model()
        self.optimizer.update_state(state)
        objective = self.optimizer.solve(solver_name=self.solver_name, tee=self.tee)
        lambdas = self.optimizer.extract_optimal_lambda()
        first = np.array(
            [float(lambdas[1].get(index + 1, 0.0)) for index in range(self.env.row_liqprod)],
            dtype=np.float32,
        )
        return {"action": first, "objective": objective, "status": "optimal"}


def _make_asu_optimizer(env: Any) -> Any:
    module = load_environment_module(
        "asu", "full_space_opt.py", "_safeor_asu_full_space_opt"
    )
    config_path = getattr(env, "optimizer_config_path", None)
    if config_path is None:
        config_path = environment_asset_path("asu", "asuopt_config.json")
    return module.optimize_ASU(
        getattr(env, "env_id", "ASU1"),
        lookahead=getattr(env, "lookahead_days", 1),
        config_file=config_path,
    )


def make_asu_optimization_agent(
    env: Any, *, solver_name: str = "gurobi", tee: bool = False
) -> ASURollingOptimizationAgent:
    """Return a bounded ASU policy using the native rolling optimizer."""

    return ASURollingOptimizationAgent(env, solver_name=solver_name, tee=tee)


__all__ = [
    "ASUOptimizationAgent",
    "ASURollingOptimizationAgent",
    "make_asu_optimization_agent",
]
