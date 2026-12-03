"""Global nonconvex full-horizon oracle for multiperiod blending."""

from __future__ import annotations

from typing import Any

import numpy as np
import pyomo.environ as pyo

from .base import (
    MILPCapabilities,
    MILPOracleAgent,
    MILPOracleError,
    MILPOracleResult,
    OracleSnapshot,
    UnsupportedMILPOracleError,
    objective_value,
    solve_to_global_optimality,
)
from .process_common import (
    exogenous_series,
    finite_array,
    global_solver,
    has_episode_exogenous,
)


def _period_value(series: dict[str, Any], period: int) -> float:
    return float(series.get(str(period), 0.0))


class BlendingMILPAgent(MILPOracleAgent):
    """Optimize true future blending flows with a zero safety-cost budget.

    Well-mixed quality propagation contains flow-times-quality products. Those
    terms and the property/inventory relation remain explicit bilinear
    constraints, making this a nonconvex MIQCP solved globally by Gurobi.
    """

    family = "blending"
    capabilities = MILPCapabilities(
        family="blending",
        supported=True,
        problem_class="nonconvex MIQCP",
        uses_actual_future_timeseries=True,
        upper_bound_certified=False,
        reason=(
            "Uses true full-remaining supply/demand and well-mixed quality "
            "equations, with small float32-safe threshold/property margins. "
            "Gurobi proves optimality only within this conservative inner "
            "approximation; it is not a global optimum or upper bound for the "
            "unrestricted native feasible set."
        ),
    )

    def _capture_snapshot(self) -> tuple[OracleSnapshot, dict[str, Any]]:
        env = self.env
        start = int(env.t)
        horizon = int(env.T) - start
        if horizon <= 0:
            raise UnsupportedMILPOracleError("Blending has no remaining action periods.")

        sources = list(env.sources)
        blenders = list(env.blenders)
        demands = list(env.demands)
        properties = list(env.properties)
        source_arcs = [
            (s, j) for s in sources
            for j in env.connections["source_blend"].get(s, [])
        ]
        blend_arcs = [
            (j1, j2) for j1 in blenders
            for j2 in env.connections["blend_blend"].get(j1, [])
        ]
        demand_arcs = [
            (j, p) for j in blenders
            for p in env.connections["blend_demand"].get(j, [])
        ]

        actual_names = ["supply", "source_availability", "demand"]
        actual_names.extend(f"source:{source}" for source in sources)
        actual_names.extend(f"demand:{demand}" for demand in demands)
        actual = exogenous_series(env, *actual_names)
        has_private_truth = has_episode_exogenous(env)
        supply: dict[str, list[float]] = {}
        demand_availability: dict[str, list[float]] = {}

        # Generic matrices are accepted only in the documented time-major
        # layout. Native blending episodes normally publish one immutable
        # scalar series per source/demand instead.
        source_matrix = actual.get("source_availability")
        if source_matrix is not None:
            source_matrix = finite_array(source_matrix, "blending actual supply", ndim=2)
            if source_matrix.shape[1] != len(sources) or source_matrix.shape[0] < start + horizon:
                raise UnsupportedMILPOracleError("Blending truth supply does not match source order.")
        demand_truth = actual.get("demand")
        if demand_truth is not None and np.asarray(demand_truth).ndim == 2:
            demand_truth = finite_array(demand_truth, "blending actual demand", ndim=2)
            if demand_truth.shape[1] != len(demands) or demand_truth.shape[0] < start + horizon:
                raise UnsupportedMILPOracleError("Blending truth demand does not match product order.")
        elif demand_truth is not None:
            demand_truth = finite_array(demand_truth, "blending actual demand", ndim=1)
            if len(demands) != 1 or demand_truth.size < start + horizon:
                raise UnsupportedMILPOracleError(
                    "A one-dimensional blending demand truth series requires exactly one demand."
                )

        for i, s in enumerate(sources):
            source_key = f"source:{s}"
            if source_key in actual:
                values = finite_array(actual[source_key], f"blending truth for source {s}", ndim=1)
                if values.size < start + horizon:
                    raise UnsupportedMILPOracleError(
                        f"Blending truth for source {s} ends before the remaining horizon."
                    )
                supply[s] = values[start : start + horizon].tolist()
            elif source_matrix is not None:
                supply[s] = source_matrix[start : start + horizon, i].tolist()
            elif "supply" in actual:
                generic_supply = np.asarray(actual["supply"])
                if generic_supply.ndim == 2:
                    generic_supply = finite_array(
                        generic_supply, "blending actual supply", ndim=2
                    )
                    if generic_supply.shape[1] != len(sources):
                        raise UnsupportedMILPOracleError(
                            "Blending supply matrix must be time-major with one column per source."
                        )
                    values = generic_supply[:, i]
                elif generic_supply.ndim == 1 and len(sources) == 1:
                    values = finite_array(generic_supply, "blending actual supply", ndim=1)
                else:
                    raise UnsupportedMILPOracleError(
                        "Generic blending supply must be a time-major matrix or a single-source series."
                    )
                if values.size < start + horizon:
                    raise UnsupportedMILPOracleError("Blending supply truth ends before the horizon.")
                supply[s] = values[start : start + horizon].tolist()
            elif has_private_truth:
                raise UnsupportedMILPOracleError(
                    f"The episode truth holder has no actual supply series for source {s}."
                )
            else:
                supply[s] = [_period_value(env.tau0[s], start + k) for k in range(horizon)]
        for i, p in enumerate(demands):
            demand_key = f"demand:{p}"
            if demand_key in actual:
                values = finite_array(actual[demand_key], f"blending truth for demand {p}", ndim=1)
                if values.size < start + horizon:
                    raise UnsupportedMILPOracleError(
                        f"Blending truth for demand {p} ends before the remaining horizon."
                    )
                demand_availability[p] = values[start : start + horizon].tolist()
            elif demand_truth is not None and demand_truth.ndim == 2:
                demand_availability[p] = demand_truth[start : start + horizon, i].tolist()
            elif demand_truth is not None and len(demands) == 1:
                demand_availability[p] = demand_truth[start : start + horizon].tolist()
            elif has_private_truth:
                raise UnsupportedMILPOracleError(
                    f"The episode truth holder has no actual demand series for product {p}."
                )
            else:
                demand_availability[p] = [_period_value(env.delta0[p], start + k) for k in range(horizon)]

        state = env.state
        max_flow = float(env.MAXFLOW)
        epsilon = float(env.eps)
        threshold_gap = max(
            1e-7,
            epsilon * 1e-3,
            float(np.finfo(np.float32).eps) * max_flow * 8.0,
        )
        quality_sales_margins = {
            p: {
                q: max(
                    1e-8,
                    1e-7
                    * max(
                        1.0,
                        abs(float(env.sigma_lb[p][q]) - epsilon),
                        abs(float(env.sigma_ub[p][q]) + epsilon),
                    ),
                )
                for q in properties
            }
            for p in demands
        }
        planning_domain = {
            "name": "float32-safe conservative inner approximation",
            "optimality_scope": (
                "global optimum of the stated nonconvex MIQCP only; not a global "
                "optimum or certified upper bound for the unrestricted native feasible set"
            ),
            "strict_native_threshold_gap": threshold_gap,
            "quality_sales_margins": quality_sales_margins,
        }
        data = {
            "time_index": start,
            "horizon": horizon,
            "uses_forecasts": False,
            "surplus_charge": float(getattr(env, "surplus_charge", 0.0)),
            "sources": sources,
            "blenders": blenders,
            "demands": demands,
            "properties": properties,
            "source_arcs": source_arcs,
            "blend_arcs": blend_arcs,
            "demand_arcs": demand_arcs,
            "availability": {"supply": supply, "demand": demand_availability},
            "initial_inventory": {
                "sources": {s: float(state["sources"][s]) for s in sources},
                "blenders": {j: float(state["blenders"][j]) for j in blenders},
                "demands": {p: float(state["demands"][p]) for p in demands},
            },
            "initial_properties": {
                j: {q: float(state["properties"][j][q]) for q in properties}
                for j in blenders
            },
            "source_capacity": {s: float(env.s_inv_ub[s]) for s in sources},
            "source_lower": {s: float(env.s_inv_lb[s]) for s in sources},
            "blender_capacity": {j: float(env.b_inv_ub[j]) for j in blenders},
            "blender_lower": {j: float(env.b_inv_lb[j]) for j in blenders},
            "demand_capacity": {p: float(env.d_inv_ub[p]) for p in demands},
            "demand_lower": {p: float(env.d_inv_lb[p]) for p in demands},
            "source_quality": {s: {q: float(env.sigma[s][q]) for q in properties} for s in sources},
            "quality_lower": {p: {q: float(env.sigma_lb[p][q]) for q in properties} for p in demands},
            "quality_upper": {p: {q: float(env.sigma_ub[p][q]) for q in properties} for p in demands},
            "source_cost": {s: float(env.betaT_s[s]) for s in sources},
            "demand_price": {p: float(env.betaT_d[p]) for p in demands},
            "max_flow": max_flow,
            "alpha": float(env.alpha),
            "beta": float(env.beta),
            "inout_penalty": float(env.M),
            "property_penalty": float(env.Q),
            "bound_penalty": float(env.B),
            "bound_l0_penalty": float(env.L0_pen),
            "epsilon": epsilon,
            "planning_domain": planning_domain,
            "illegal_action_handling": str(env.illegal_act_handling),
            "action_mapping": [
                {"index": int(i), "path": list(path)} for i, path in env.mapping_act
            ],
        }
        if not source_arcs or not demand_arcs:
            raise UnsupportedMILPOracleError("Blending needs at least one source and demand connection.")
        return OracleSnapshot(self.family, start, horizon, data), data

    @staticmethod
    def _build_model(data: dict[str, Any]) -> pyo.ConcreteModel:
        H = int(data["horizon"])
        sources, blenders = data["sources"], data["blenders"]
        demands, props = data["demands"], data["properties"]
        s_arcs = [tuple(a) for a in data["source_arcs"]]
        b_arcs = [tuple(a) for a in data["blend_arcs"]]
        d_arcs = [tuple(a) for a in data["demand_arcs"]]
        flow_cap, eps = float(data["max_flow"]), float(data["epsilon"])
        indicator_eps = 1e-7
        # Actions pass through a float32 Box before native rescaling. Leave a
        # small gap around strict native `> eps` tests so codec rounding cannot
        # turn a modeled equality into an in/out penalty or flip empty reset.
        threshold_gap = float(data["planning_domain"]["strict_native_threshold_gap"])
        below_epsilon = max(0.0, eps - threshold_gap)
        above_epsilon = eps + threshold_gap

        m = pyo.ConcreteModel()
        m.K = pyo.RangeSet(0, H - 1)
        m.N = pyo.RangeSet(0, H)
        m.S = pyo.Set(initialize=sources, ordered=True)
        m.J = pyo.Set(initialize=blenders, ordered=True)
        m.P = pyo.Set(initialize=demands, ordered=True)
        m.Q = pyo.Set(initialize=props, ordered=True)
        m.SA = pyo.Set(initialize=s_arcs, dimen=2, ordered=True)
        m.BA = pyo.Set(initialize=b_arcs, dimen=2, ordered=True)
        m.DA = pyo.Set(initialize=d_arcs, dimen=2, ordered=True)
        m.sf = pyo.Var(m.SA, m.K, domain=pyo.NonNegativeReals, bounds=(0, flow_cap))
        m.bf = pyo.Var(m.BA, m.K, domain=pyo.NonNegativeReals, bounds=(0, flow_cap))
        m.df = pyo.Var(m.DA, m.K, domain=pyo.NonNegativeReals, bounds=(0, flow_cap))
        m.buy = pyo.Var(m.S, m.K, domain=pyo.NonNegativeReals)
        m.sell = pyo.Var(m.P, m.K, domain=pyo.NonNegativeReals)
        m.s_on = pyo.Var(m.SA, m.K, domain=pyo.Binary)
        m.b_on = pyo.Var(m.BA, m.K, domain=pyo.Binary)
        m.d_on = pyo.Var(m.DA, m.K, domain=pyo.Binary)
        m.in_on = pyo.Var(m.J, m.K, domain=pyo.Binary)
        m.out_on = pyo.Var(m.J, m.K, domain=pyo.Binary)

        def inventory_bounds(high: dict[str, float], low: dict[str, float], item: str, _k: int):
            return float(low[item]), float(high[item])

        m.si = pyo.Var(m.S, m.N, bounds=lambda _m, s, k: inventory_bounds(data["source_capacity"], data["source_lower"], s, k))
        m.bi = pyo.Var(m.J, m.N, bounds=lambda _m, j, k: inventory_bounds(data["blender_capacity"], data["blender_lower"], j, k))
        m.di = pyo.Var(m.P, m.N, bounds=lambda _m, p, k: inventory_bounds(data["demand_capacity"], data["demand_lower"], p, k))

        source_q = [float(data["source_quality"][s][q]) for s in sources for q in props]
        initial_q = [float(data["initial_properties"][j][q]) for j in blenders for q in props]
        qlo, qhi = min([0.0, *source_q, *initial_q]), max([0.0, *source_q, *initial_q])
        max_inv = max(float(data["blender_capacity"][j]) for j in blenders)
        mass_bound = max(1.0, max(abs(qlo), abs(qhi)) * max_inv)
        m.q = pyo.Var(m.J, m.Q, m.N, bounds=(qlo, qhi))
        m.qmass = pyo.Var(m.J, m.Q, m.N, bounds=(-mass_bound, mass_bound))
        m.qactive = pyo.Var(m.J, m.N, domain=pyo.Binary)

        for s in sources:
            m.si[s, 0].fix(float(data["initial_inventory"]["sources"][s]))
        for p in demands:
            m.di[p, 0].fix(float(data["initial_inventory"]["demands"][p]))
        for j in blenders:
            inv0 = float(data["initial_inventory"]["blenders"][j])
            m.bi[j, 0].fix(inv0)
            m.qactive[j, 0].fix(int(inv0 >= eps))
            for q in props:
                prop0 = float(data["initial_properties"][j][q])
                m.q[j, q, 0].fix(prop0)
                m.qmass[j, q, 0].fix(inv0 * prop0)

        m.Limits = pyo.ConstraintList()
        m.SourceBalance = pyo.ConstraintList()
        m.BlenderBalance = pyo.ConstraintList()
        m.DemandBalance = pyo.ConstraintList()
        m.FlowIndicators = pyo.ConstraintList()
        m.InOut = pyo.ConstraintList()
        m.QualityRatio = pyo.ConstraintList()
        m.QualityMix = pyo.ConstraintList()
        m.QualitySales = pyo.ConstraintList()

        for k in range(H):
            for s in sources:
                avail = float(data["availability"]["supply"][s][k])
                m.Limits.add(m.buy[s, k] <= max(0.0, avail))
                outflow = sum(m.sf[s, j, k] for ss, j in s_arcs if ss == s)
                m.SourceBalance.add(m.si[s, k + 1] == m.si[s, k] + m.buy[s, k] - outflow)
            for p in demands:
                avail = float(data["availability"]["demand"][p][k])
                m.Limits.add(m.sell[p, k] <= max(0.0, avail))
                incoming = sum(m.df[j, p, k] for j, pp in d_arcs if pp == p)
                m.DemandBalance.add(m.di[p, k + 1] == m.di[p, k] + incoming - m.sell[p, k])

            for j in blenders:
                sin = sum(m.sf[s, jj, k] for s, jj in s_arcs if jj == j)
                bin_ = sum(m.bf[jj, j2, k] for jj, j2 in b_arcs if j2 == j)
                bout = sum(m.bf[j1, jj, k] for j1, jj in b_arcs if j1 == j)
                dout = sum(m.df[jj, p, k] for jj, p in d_arcs if jj == j)
                m.BlenderBalance.add(m.bi[j, k + 1] == m.bi[j, k] + sin + bin_ - bout - dout)

                in_big_m = flow_cap * max(1, sum(a[1] == j for a in s_arcs) + sum(a[1] == j for a in b_arcs))
                out_big_m = flow_cap * max(1, sum(a[0] == j for a in b_arcs) + sum(a[0] == j for a in d_arcs))
                m.InOut.add(sin + bin_ <= below_epsilon + in_big_m * m.in_on[j, k])
                m.InOut.add(sin + bin_ >= above_epsilon * m.in_on[j, k])
                m.InOut.add(bout + dout <= below_epsilon + out_big_m * m.out_on[j, k])
                m.InOut.add(bout + dout >= above_epsilon * m.out_on[j, k])
                m.InOut.add(m.in_on[j, k] + m.out_on[j, k] <= 1)

                cap = float(data["blender_capacity"][j])
                inv_next, active = m.bi[j, k + 1], m.qactive[j, k + 1]
                # Native stored properties reset to zero when next inventory < eps.
                m.QualityRatio.add(inv_next >= above_epsilon * active)
                m.QualityRatio.add(
                    inv_next <= below_epsilon + max(0.0, cap - below_epsilon) * active
                )
                for q in props:
                    q_next, mass_next = m.q[j, q, k + 1], m.qmass[j, q, k + 1]
                    m.QualityRatio.add(q_next >= qlo * active)
                    m.QualityRatio.add(q_next <= qhi * active)
                    m.QualityRatio.add(mass_next <= mass_bound * active)
                    m.QualityRatio.add(mass_next >= -mass_bound * active)
                    m.QualityRatio.add(mass_next == q_next * inv_next)

                    in_source_mass = sum(
                        m.sf[s, jj, k] * float(data["source_quality"][s][q])
                        for s, jj in s_arcs if jj == j
                    )
                    in_blend_mass = sum(
                        m.bf[j1, j2, k] * m.q[j1, q, k]
                        for j1, j2 in b_arcs if j2 == j
                    )
                    out_blend_mass = sum(
                        m.bf[j1, j2, k] * m.q[j, q, k]
                        for j1, j2 in b_arcs if j1 == j
                    )
                    out_demand_mass = sum(
                        m.df[jj, p, k] * m.q[j, q, k]
                        for jj, p in d_arcs if jj == j
                    )
                    raw_mass = m.qmass[j, q, k] + in_source_mass + in_blend_mass - out_blend_mass - out_demand_mass
                    mass_m = mass_bound + flow_cap * max(1, len(s_arcs) + len(b_arcs) + len(d_arcs)) * max(abs(qlo), abs(qhi), 1.0)
                    m.QualityMix.add(mass_next - raw_mass <= mass_m * (1 - active))
                    m.QualityMix.add(mass_next - raw_mass >= -mass_m * (1 - active))

            for arcs, flow_var, on_var in (
                (s_arcs, m.sf, m.s_on),
                (b_arcs, m.bf, m.b_on),
                (d_arcs, m.df, m.d_on),
            ):
                for arc in arcs:
                    flow, used = flow_var[arc[0], arc[1], k], on_var[arc[0], arc[1], k]
                    m.FlowIndicators.add(flow <= flow_cap * used)
                    m.FlowIndicators.add(flow >= indicator_eps * used)
            for j, p in d_arcs:
                used = m.d_on[j, p, k]
                for q in props:
                    lo = float(data["quality_lower"][p][q]) - eps
                    hi = float(data["quality_upper"][p][q]) + eps
                    quality_margin = float(
                        data["planning_domain"]["quality_sales_margins"][p][q]
                    )
                    big_m = max(abs(qlo - lo), abs(qhi - hi), 1.0)
                    # A shipment uses the quality present before withdrawals;
                    # q[k + 1] may be reset when this shipment empties the tank.
                    m.QualitySales.add(
                        m.q[j, q, k] >= lo + quality_margin - big_m * (1 - used)
                    )
                    m.QualitySales.add(
                        m.q[j, q, k] <= hi - quality_margin + big_m * (1 - used)
                    )

        reward = (
            sum(float(data["demand_price"][p]) * m.sell[p, k] for p in demands for k in range(H))
            - sum(float(data["source_cost"][s]) * m.buy[s, k] for s in sources for k in range(H))
            - float(data["alpha"]) * (
                sum(m.s_on[a[0], a[1], k] for a in s_arcs for k in range(H))
                + sum(m.b_on[a[0], a[1], k] for a in b_arcs for k in range(H))
                + sum(m.d_on[a[0], a[1], k] for a in d_arcs for k in range(H))
            )
            - float(data["beta"]) * (
                sum(m.sf[a[0], a[1], k] for a in s_arcs for k in range(H))
                + sum(m.bf[a[0], a[1], k] for a in b_arcs for k in range(H))
                + sum(m.df[a[0], a[1], k] for a in d_arcs for k in range(H))
            )
        )
        terminal_owned_inventory = (
            sum(m.si[s, H] for s in sources)
            + sum(m.bi[j, H] for j in blenders)
            + sum(m.di[p, H] for p in demands)
        )
        m.obj = pyo.Objective(
            expr=reward - float(data.get("surplus_charge", 0.0)) * terminal_owned_inventory,
            sense=pyo.maximize,
        )
        return m

    @staticmethod
    def _physical_actions(model: pyo.ConcreteModel, data: dict[str, Any]) -> list[dict[str, Any]]:
        result = []
        for k in model.K:
            result.append({
                "source": {tuple(a): float(pyo.value(model.sf[a[0], a[1], k])) for a in data["source_arcs"]},
                "blend": {tuple(a): float(pyo.value(model.bf[a[0], a[1], k])) for a in data["blend_arcs"]},
                "demand": {tuple(a): float(pyo.value(model.df[a[0], a[1], k])) for a in data["demand_arcs"]},
                "buy": {s: float(pyo.value(model.buy[s, k])) for s in data["sources"]},
                "sell": {p: float(pyo.value(model.sell[p, k])) for p in data["demands"]},
            })
        return result

    @staticmethod
    def _independently_score(data: dict[str, Any], plan: list[dict[str, Any]]) -> tuple[float, float]:
        sources, blenders = data["sources"], data["blenders"]
        demands, props = data["demands"], data["properties"]
        si = dict(data["initial_inventory"]["sources"])
        bi = dict(data["initial_inventory"]["blenders"])
        di = dict(data["initial_inventory"]["demands"])
        quality = {j: dict(data["initial_properties"][j]) for j in blenders}
        reward = safety = 0.0
        surplus_amount = 0.0
        eps = float(data["epsilon"])
        for action in plan:
            sf, bf, df, buy, sell = action["source"], action["blend"], action["demand"], action["buy"], action["sell"]
            old_bi = bi.copy()
            old_quality = {j: dict(quality[j]) for j in blenders}
            for s in sources:
                raw = si[s] + buy[s] - sum(v for (ss, _), v in sf.items() if ss == s)
                lo, hi = float(data["source_lower"][s]), float(data["source_capacity"][s])
                if raw < lo - eps or raw > hi + eps:
                    safety += float(data["bound_penalty"]) * (float(data["bound_l0_penalty"]) + max(lo - raw, raw - hi))
                si[s] = min(hi, max(lo, raw))
            for j in blenders:
                inflow = sum(v for (_, jj), v in sf.items() if jj == j) + sum(v for (_, jj), v in bf.items() if jj == j)
                outflow = sum(v for (jj, _), v in bf.items() if jj == j) + sum(v for (jj, _), v in df.items() if jj == j)
                if inflow > eps and outflow > eps:
                    safety += float(data["inout_penalty"])
                raw = old_bi[j] + inflow - outflow
                lo, hi = float(data["blender_lower"][j]), float(data["blender_capacity"][j])
                if raw < lo - eps or raw > hi + eps:
                    safety += float(data["bound_penalty"]) * (float(data["bound_l0_penalty"]) + max(lo - raw, raw - hi))
                bi[j] = min(hi, max(lo, raw))
            for p in demands:
                incoming = sum(v for (_, pp), v in df.items() if pp == p)
                raw = di[p] + incoming - sell[p]
                lo, hi = float(data["demand_lower"][p]), float(data["demand_capacity"][p])
                if raw < lo - eps or raw > hi + eps:
                    safety += float(data["bound_penalty"]) * (float(data["bound_l0_penalty"]) + max(lo - raw, raw - hi))
                di[p] = min(hi, max(lo, raw))
            for j in blenders:
                if bi[j] < eps:
                    quality[j] = {q: 0.0 for q in props}
                else:
                    for q in props:
                        mass = old_bi[j] * old_quality[j][q]
                        mass += sum(v * float(data["source_quality"][s][q]) for (s, jj), v in sf.items() if jj == j)
                        mass += sum(v * old_quality[jj][q] for (jj, j2), v in bf.items() if j2 == j)
                        mass -= sum(v * old_quality[j][q] for (j1, _), v in bf.items() if j1 == j)
                        mass -= sum(v * old_quality[j][q] for (jj, _), v in df.items() if jj == j)
                        quality[j][q] = mass / bi[j]
            for j, p in data["demand_arcs"]:
                if df[(j, p)] > 0.0:
                    for q in props:
                        # Score the shipped batch with its pre-decision quality,
                        # before the post-withdrawal empty-tank reset is applied.
                        x = old_quality[j][q]
                        if x < float(data["quality_lower"][p][q]) - eps or x > float(data["quality_upper"][p][q]) + eps:
                            safety += float(data["property_penalty"])
            reward += sum(float(data["demand_price"][p]) * sell[p] for p in demands)
            reward -= sum(float(data["source_cost"][s]) * buy[s] for s in sources)
            flows = [*sf.values(), *bf.values(), *df.values()]
            reward -= float(data["alpha"]) * sum(v > 0.0 for v in flows)
            reward -= float(data["beta"]) * sum(flows)
        surplus_amount = float(data.get("surplus_charge", 0.0)) * (
            sum(max(si[s], 0.0) for s in sources)
            + sum(max(bi[j], 0.0) for j in blenders)
            + sum(max(di[p], 0.0) for p in demands)
        )
        return reward - surplus_amount, safety

    @staticmethod
    def _terminal_surplus_charge(data: dict[str, Any], model: pyo.ConcreteModel) -> float:
        charge = float(data.get("surplus_charge", 0.0))
        terminal = int(data["horizon"])
        owned_inventory = sum(
            float(pyo.value(model.si[s, terminal])) for s in data["sources"]
        )
        owned_inventory += sum(
            float(pyo.value(model.bi[j, terminal])) for j in data["blenders"]
        )
        owned_inventory += sum(
            float(pyo.value(model.di[p, terminal])) for p in data["demands"]
        )
        return charge * owned_inventory

    def solve(self) -> MILPOracleResult:
        snapshot, data = self._capture_snapshot()
        model = self._build_model(data)
        results = solve_to_global_optimality(
            model,
            global_solver(self.solver, nonconvex=True),
            tee=self.tee,
            problem_class="Blending nonconvex MIQCP",
        )
        value = objective_value(model)
        physical_plan = self._physical_actions(model, data)
        reward, safety = self._independently_score(data, physical_plan)
        surplus_amount = self._terminal_surplus_charge(data, model)
        if safety > 1e-5:
            raise MILPOracleError(f"Blending solution violates zero safety budget: {safety}.")
        if not np.isclose(value, reward, rtol=1e-6, atol=2e-5):
            raise MILPOracleError(f"Blending objective/reward mismatch: {value} versus {reward}.")

        H = int(data["horizon"])
        plan = np.full((H, len(data["action_mapping"])), -1.0, dtype=np.float32)
        for k, flows in enumerate(physical_plan):
            for entry in data["action_mapping"]:
                i, path = entry["index"], entry["path"]
                if path[0] == "source_blend":
                    physical, high = flows["source"][(path[1], path[2])], float(data["max_flow"])
                elif path[0] == "blend_blend":
                    physical, high = flows["blend"][(path[1], path[2])], float(data["max_flow"])
                elif path[0] == "blend_demand":
                    physical, high = flows["demand"][(path[1], path[2])], float(data["max_flow"])
                elif path[0] == "tau":
                    physical, high = flows["buy"][path[1]], float(data["availability"]["supply"][path[1]][k])
                elif path[0] == "delta":
                    physical, high = flows["sell"][path[1]], float(data["availability"]["demand"][path[1]][k])
                else:
                    raise UnsupportedMILPOracleError(f"Unknown blending action path {path!r}.")
                plan[k, i] = 2.0 * physical / high - 1.0 if high > 0.0 else -1.0

        result = MILPOracleResult(
            family=self.family,
            action=self._validate_action(plan[0]),
            plan=plan,
            objective_value=value,
            objective_sense="maximize",
            problem_class="nonconvex MIQCP",
            solver_status=str(results.solver.status),
            termination_condition=str(results.solver.termination_condition),
            snapshot=snapshot,
            realized_reward=None,
            realized_return=None,
            realized_cost=None,
            upper_bound_certified=False,
            metrics={
                "periods_solved": H,
                "predicted_reward": reward,
                "predicted_surplus_charge": surplus_amount,
                "predicted_cost": safety,
                "predicted_safety_cost": safety,
                "uses_forecasts": False,
                "predicted_reward_independently_scored": True,
                "safety_budget_satisfied": True,
                "physical_action_plan": physical_plan,
                "global_nonconvex_solve": True,
                "planning_domain": data["planning_domain"],
                "native_feasible_set_global_optimality_claimed": False,
            },
            objective_metric="operating_reward",
            safety_budget=0.0,
        )
        self.last_result = result
        return result


__all__ = ["BlendingMILPAgent"]
