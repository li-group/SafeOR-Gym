"""Solver adapter for the causal rolling-horizon and LP comparison policies."""

from pyomo.environ import Constraint, Objective, SolverFactory, TransformationFactory, value
from pyomo.repn import generate_standard_repn
import numpy as np


class RollingSolver:
    def __init__(self, name: str, *, lp: bool, seconds: float):
        self.solver = SolverFactory(name)
        if not self.solver.available(False):
            raise RuntimeError(f"Pyomo solver {name!r} is unavailable")
        self.lp = lp
        self.linearized_terms = 0
        self.last_solve = None
        self.solver.options["TimeLimit" if name.startswith("gurobi") else "time_limit"] = seconds
        self.solver.options["Threads" if name.startswith("gurobi") else "threads"] = 1
        if name.startswith("gurobi") and not lp:
            self.solver.options["NonConvex"] = 2

    def _affine(self, expression):
        repn = generate_standard_repn(expression)
        if repn.nonlinear_expr is not None:
            raise ValueError("LP approximation supports linear and quadratic expressions only")
        result = repn.constant + sum(c * v for c, v in zip(repn.linear_coefs, repn.linear_vars))
        for coefficient, (x, y) in zip(repn.quadratic_coefs, repn.quadratic_vars):
            a, b = self._point(x), self._point(y)
            result += coefficient * (a * y + b * x - a * b)
            self.linearized_terms += 1
        return result, bool(repn.quadratic_vars)

    @staticmethod
    def _point(variable):
        if variable.value is not None:
            return variable.value
        return min(variable.ub if variable.ub is not None else float("inf"),
                   max(variable.lb if variable.lb is not None else float("-inf"), 0.0))

    def solve(self, model, **kwargs):
        self.linearized_terms = 0
        self.last_solve = None
        if self.lp:
            TransformationFactory("core.relax_integer_vars").apply_to(model)
            for constraint in model.component_data_objects(Constraint, active=True):
                body, changed = self._affine(constraint.body)
                if changed:
                    constraint.set_value((constraint.lower, body, constraint.upper))
            for objective in model.component_data_objects(Objective, active=True):
                expr, changed = self._affine(objective.expr)
                if changed:
                    objective.set_value(expr)
        result = self.solver.solve(model, **kwargs)
        self.last_solve = {
            "status": str(result.solver.status),
            "termination": str(result.solver.termination_condition),
            "affine_replacement_terms": self.linearized_terms,
        }
        return result


def asu_lp_action(env, observation, solver):
    """Extract the relaxed mix; native ASU applies its normal dispatch rules."""
    from algorithms.milp_agents.asu_agent import ASUMILPAgent
    from algorithms.milp_agents.base import solve_to_global_optimality
    from algorithms.optimization_agents.process_forecast_bridge import _asu_namespace

    oracle = ASUMILPAgent(_asu_namespace(env.legacy_env, observation), solver=solver)
    _, data = oracle._capture_snapshot()
    model = oracle._build_model(data)
    solve_to_global_optimality(model, solver, tee=False, problem_class="ASU LP relaxation")
    return np.array([value(model.mix[v, 0]) for v in model.V], dtype=np.float32)


def _encode_network_batches(batches, lower, upper):
    from algorithms.milp_agents.network_common import _ACTIVE_TOL

    action = np.full(batches.shape, -1.0, dtype=np.float32)
    active = (batches > _ACTIVE_TOL) & (upper > lower)
    action[active] = np.clip(
        2.0 * (batches[active] - lower[active]) / (upper[active] - lower[active]) - 1.0,
        -1.0, 1.0,
    )
    return action


def resource_network_lp_action(family, env, observation, solver):
    """Solve the public-window LP and repair its first action in native units."""
    from algorithms.milp_agents.base import MILPOracleError, solve_to_global_optimality
    from algorithms.milp_agents.network_common import (
        _build_resource_model, _resource_data, _score_resource_plan,
    )
    from algorithms.optimization_agents.network_forecast_bridge import _resource_namespace

    _, data = _resource_data(_resource_namespace(env.legacy_env, observation), family)
    model, _ = _build_resource_model(data)
    solve_to_global_optimality(model, solver, tee=False, problem_class=f"{family.upper()} LP relaxation")
    relaxed_batches = np.array([value(model.batch[d, 0]) for d in model.D])
    relaxed_starts = [float(value(model.start[d, 0])) for d in model.D]
    lower, upper = np.asarray(data["min_batch"]), np.asarray(data["max_batch"])
    raw = _encode_network_batches(relaxed_batches, lower, upper)

    # Replay only the proposed action. Every positive batch takes a whole
    # equipment unit in the native simulator. Re-encoding accepted batches
    # avoids requesting starts that native sanitization would drop or shrink.
    current_step = {**data, "horizon": 1}
    _, _, projected = _score_resource_plan(current_step, raw[None, :])
    action = _encode_network_batches(np.asarray(projected["physical_batch_plan"][0]), lower, upper)
    _, cost, checked = _score_resource_plan(current_step, action[None, :])
    fallback = None
    if cost > 1e-5:
        action.fill(-1.0)
        _, cost, checked = _score_resource_plan(current_step, action[None, :])
        fallback = "projected LP action would incur safety cost; used feasible idle action"
        if cost > 1e-5:
            raise MILPOracleError(f"{family.upper()} LP repair found no safe proposed or idle action")

    solver.last_solve.update(
        relaxed_objective=float(value(model.obj)),
        relaxed_first_starts=relaxed_starts,
        relaxed_first_batches=relaxed_batches.tolist(),
        executable_first_batches=checked["physical_batch_plan"][0],
        repair_fallback=fallback,
    )
    return action.reshape(data["action_shape"])


class RollingPolicy:
    """Use the solver's first action or a logged no-order Supply Chain fallback."""

    def __init__(self, family, env, solver, agent):
        self.family, self.env, self.solver, self.agent = family, env, solver, agent
        self.fallback_reason = None

    def act(self, observation):
        from algorithms.milp_agents.base import MILPOracleError

        self.fallback_reason = None
        self.solver.last_solve = None
        try:
            return self.agent.act(observation)
        except MILPOracleError as error:
            reason = str(error)
            if self.family != "supply_chain" or not any(
                marker in reason for marker in (
                    "already exceeds an inventory capacity",
                    "below its zero-safety lower bound",
                    "termination=infeasible",
                )
            ):
                raise
            self.fallback_reason = reason
            return self.env.action_space.low.copy()
