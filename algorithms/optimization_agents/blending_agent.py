"""Bounded callback and native rolling-horizon agents for blending."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..environment_assets import load_environment_module
from ..environment_base import EnvironmentOptimizationAgent, _BlendingFamily
from .causal_snapshot import make_blending_snapshot
from .energy_common import ValidatingSolver, resolve_solver


class BlendingOptimizationAgent(_BlendingFamily, EnvironmentOptimizationAgent):
    """Blending adapter for an injected solve callback and optional extractor."""

    policy_family = "optimization"


def _extract_blending_action(model: Any, env: Any, period: int = 1) -> np.ndarray:
    action: dict[str, Any] = {
        "source_blend": {},
        "blend_blend": {},
        "blend_demand": {},
        "tau": {},
        "delta": {},
    }
    for source in model.sources:
        action["source_blend"][source] = {}
        for blender in model.blenders:
            if blender in env.connections["source_blend"].get(source, []):
                action["source_blend"][source][blender] = float(
                    model.source_blend_flow[source, blender, period].value or 0.0
                )
    for first in model.blenders:
        action["blend_blend"][first] = {}
        for second in model.blenders:
            if second in env.connections["blend_blend"].get(first, []):
                action["blend_blend"][first][second] = float(
                    model.blend_blend_flow[first, second, period].value or 0.0
                )
    for blender in model.blenders:
        action["blend_demand"][blender] = {}
        for demand in model.demands:
            if demand in env.connections["blend_demand"].get(blender, []):
                action["blend_demand"][blender][demand] = float(
                    model.blend_demand_flow[blender, demand, period].value or 0.0
                )
    for source in model.sources:
        quantity = float(model.offer_bought[source, period].value or 0.0)
        action["tau"][source] = quantity
    for demand in model.demands:
        action["delta"][demand] = float(model.demand_sold[demand, period].value or 0.0)

    raw = np.full(len(env.mapping_act), -1.0, dtype=np.float32)
    for index, path in env.mapping_act:
        value = action
        for key in path:
            if not isinstance(value, dict) or key not in value:
                value = 0.0
                break
            value = value[key]
        if path[0] == "tau":
            high = float(env.state["sources_avail"][path[1]].get("0", 0.0))
        elif path[0] == "delta":
            high = float(env.state["demands_avail"][path[1]].get("0", 0.0))
        else:
            high = float(env.MAXFLOW)
        value = float(value)
        # Only remove solver-scale noise; never conceal an infeasible plan
        # by projecting a materially oversized physical action into the Box.
        if not np.isfinite(high) or high < 0:
            raise ValueError(f"invalid physical action limit for {path}: {high}")
        if not np.isfinite(value) or value < -1e-5 or value > high + 1e-5:
            raise ValueError(f"optimized action {path}={value} exceeds physical bounds [0, {high}]")
        if high > 0:
            raw[index] = 2.0 * np.clip(value, 0.0, high) / high - 1.0
    return raw


class BlendingRollingOptimizationAgent(BlendingOptimizationAgent):
    """Native blending receding-horizon adapter backed by the Pyomo model."""

    def __init__(
        self, env: Any, *, solver_name: str = "gurobi", tee: bool = False
    ) -> None:
        self.solver_name = solver_name
        self.tee = tee
        super().__init__(env, self._solve)

    def _solve(self, _observation: Any) -> dict[str, Any]:
        physical_env = self.env
        snapshot = make_blending_snapshot(physical_env)
        model_env = snapshot.model_env
        module = load_environment_module(
            "blending", "full_space_opt.py", "_safeor_blending_full_space_opt"
        )
        from pyomo.environ import value

        model = module.build_optimization_model(model_env)
        if snapshot.horizon == snapshot.remaining:
            surplus_charge = float(getattr(physical_env, "surplus_charge", 0.0))
            if surplus_charge > 0.0:
                terminal_period = snapshot.horizon
                ending_owned_material = (
                    sum(model.source_inv[source, terminal_period] for source in model.sources)
                    + sum(model.blend_inv[blender, terminal_period] for blender in model.blenders)
                    + sum(model.demand_inv[demand, terminal_period] for demand in model.demands)
                )
                model.obj.set_value(
                    model.obj.expr - surplus_charge * ending_owned_material
                )
        for source in model.sources:
            model.material_balance_rule1_1[source, 0].set_value(
                model.source_inv[source, 0]
                == model_env.initial_source_inventory[source]
            )
        for blender in model.blenders:
            model.material_balance_rule2[blender, 0].set_value(
                model.blend_inv[blender, 0]
                == model_env.initial_blend_inventory[blender]
            )
        for demand in model.demands:
            model.material_balance_rule3_1[demand, 0].set_value(
                model.demand_inv[demand, 0]
                == model_env.initial_demand_inventory[demand]
            )
        for property_name in model.properties:
            for blender in model.blenders:
                inventory = model_env.initial_blend_inventory[blender]
                quality = model_env.initial_blend_quality[blender][property_name]
                model.material_balance_rule6[property_name, blender, 0].set_value(
                    model.prop_blend_inv[property_name, blender, 0]
                    * model.blend_inv[blender, 0]
                    == float(quality) * float(inventory)
                )

        solver = ValidatingSolver(resolve_solver(self.solver_name))
        solver.solve(model, tee=self.tee)
        action = _extract_blending_action(model, physical_env, period=1)
        return {"action": action, "objective": float(value(model.obj)), "status": "optimal"}


def make_blending_optimization_agent(
    env: Any, *, solver_name: str = "gurobi", tee: bool = False
) -> BlendingRollingOptimizationAgent:
    """Return a bounded blending policy using the native rolling optimizer."""

    return BlendingRollingOptimizationAgent(env, solver_name=solver_name, tee=tee)


__all__ = [
    "BlendingOptimizationAgent",
    "BlendingRollingOptimizationAgent",
    "make_blending_optimization_agent",
]
