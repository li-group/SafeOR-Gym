"""Solver adapter for the causal rolling-horizon and LP comparison policies."""

from pyomo.environ import Constraint, Objective, SolverFactory, TransformationFactory
from pyomo.repn import generate_standard_repn
import numpy as np


class Stage2Solver:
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
    from pyomo.environ import value
    from algorithms.milp_agents.asu_agent import ASUMILPAgent
    from algorithms.milp_agents.base import solve_to_global_optimality
    from algorithms.optimization_agents.process_forecast_bridge import _asu_namespace

    oracle = ASUMILPAgent(_asu_namespace(env.legacy_env, observation), solver=solver)
    _, data = oracle._capture_snapshot()
    model = oracle._build_model(data)
    solve_to_global_optimality(model, solver, tee=False, problem_class="ASU LP relaxation")
    return np.array([value(model.mix[v, 0]) for v in model.V], dtype=np.float32)
