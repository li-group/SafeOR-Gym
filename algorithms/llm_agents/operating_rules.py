"""Public operating rules and configured penalty weights for Qwen."""

RULES = {
    "asu": (
        "Production is a mixture of the listed extreme points. Positive weights are normalized; all zero means idle. "
        "Use production and on-hand liquid to meet current demand and build stock for forecast peaks without exceeding tank capacity.",
        "Safety charges apply per unit of unmet demand and per unit of inventory above capacity.",
        "IV_u Penalty_demand Penalty_inventory",
    ),
    "gasu": (
        "Match current demand with compressor output plus external purchase. Never produce from a compressor during maintenance. "
        "Use TLCM (maintenance countdown), TSLM (time since maintenance), and CDM (eligibility) to schedule maintenance before failure.",
        "Demand mismatch costs Penalty_demand times the absolute supply-demand difference. Safety also charges early or overdue maintenance, incorrect maintenance duration, and production during maintenance.",
        "Penalty_demand Penalty_maint_duration Penalty_maint_failure_time Penalty_early_maint Penalty_ramp",
    ),
    "gtep": (
        "Add integer generator units where installed capacity plus net imports cannot cover regional demand. "
        "Additions persist. Respect cumulative generator limits and transmission capacity. Zero additions with no installed generation leaves load unserved.",
        "For each region with shortfall above tolerance, safety cost is P + D times shortfall squared. Investment is an operating expense.",
        "gencap maxgen tlcap installcost P D",
    ),
    "blending": (
        "Limit buys and sales by current availability. Check each tank's inventory after purchases, transfers and sales. "
        "Respect blender inlet/outlet restrictions and destination quality limits for shipped material. Arc maxima alone do not ensure feasible transfers.",
        "Safety charges cover conflicting flows, tank bound violations, and off-spec shipments. Bound charges include a fixed term and violation magnitude.",
        "s_inv_lb s_inv_ub b_inv_lb b_inv_ub d_inv_lb d_inv_ub sigma sigma_lb sigma_ub M B Q L0_pen",
    ),
    "grid_storage": (
        "Balance each bus with generation, net imports, battery discharge and charging. Track battery energy after efficiency and carryover. "
        "Respect energy, angle and line flow bounds. Relying on automatic backup generation incurs operating expense.",
        "Safety charges cover power imbalance and action or observation bounds, including battery state of charge, voltage angles, flows and slack.",
        "E_cap_min E_cap_max ChargeEfficiency CarryOverRate LinePowerFlowLimit LineSusceptance PhiBalance phi Kls Kslack",
    ),
    "unit_commitment": (
        "Use binary commitment and zero dispatch when off. Respect minimum up/down times, running ramps and startup/shutdown ramps. "
        "Match load and leave deliverable reserve while respecting line limits.",
        "Safety cost charges minimum-time, ramp and line-limit violations. Unserved load and reserve shortfall reduce operating reward.",
        "P_min P_max UT DT RU RD SU SD R C_LS C_RP F_min F_max penalty_factor_UT penalty_factor_DT penalty_factor_RampUp penalty_factor_RampDown penalty_factor_fmin penalty_factor_fmax",
    ),
    "supply_chain": (
        "Orders from an internal node must fit its available stock jointly across outbound routes. Respect route and storage capacities. "
        "Positive lead times require ordering before the demand peak. Stock already listed as on hand includes arrivals due now.",
        "Safety charges cover orders outside route bounds and inventory or other observation bounds. Unfilled orders are charged through the operating backlog penalty.",
        "lead_times reordering_route_capacity inv_capacity penalty_factors unfulfilled_utility_penalty",
    ),
}

NETWORK_RULES = (
    "Start batches only with available equipment and sufficient intermediate inventory. Check all starts jointly for shared equipment and inputs. "
    "A raw reactant deficit is replenished at an operating expense. "
    "Account for delayed outputs and equipment returns, and leave room in tanks for arrivals.",
    "Safety cost covers inventory-bound violations and action repair. Unmet product demand reduces operating reward.",
    "cost_coefficient sanitization_cost_weight",
)


def public_operating_rules(env, family):
    rules, penalties, field_names = NETWORK_RULES if family in {"rtn", "stn"} else RULES[family]
    parameters = {
        name: getattr(env, name) for name in field_names.split()
        if getattr(env, name, None) is not None
    }
    if family == "gasu" and hasattr(env, "compressors"):
        parameters["compressors"] = {
            name: {field: getattr(unit, field) for field in ("capacity", "mttr", "mntr")}
            for name, unit in env.compressors.items()
        }
        # Nominal intervals are public. The realized failure clock stays private.
        parameters["nominal_time_to_failure"] = {
            name: unit.nominal_mttf for name, unit in env.compressors.items()
        }
    return {
        "operating_constraints": rules,
        "safety_penalties": penalties,
        "configured_parameters": parameters,
        "penalty_threshold": getattr(env, "penalty_threshold", 0.0),
    }
