"""Small, hand-derived process cases for long-horizon forecast diagnostics.

The runner supplies a causal persistence forecast: its current slot is exact,
future demand is one unit higher, and every other constant channel is unchanged.
No case samples a new profile at reset. The analytical expectations below are
derived from the native transition/objective equations, not from solver output.
"""

from __future__ import annotations


ASU_SOURCE_REFS = [
    "algorithms/optimization_agents/process_forecast_bridge.py::_asu_namespace",
    "algorithms/milp_agents/asu_agent.py::ASUMILPAgent._build_model",
    "environments/envs/Production Scheduling in Air Separation Unit (ASUEnv)/gym_env.py::compute_reward, step",
]

GASU_SOURCE_REFS = [
    "algorithms/optimization_agents/process_forecast_bridge.py::_gasu_namespace",
    "algorithms/milp_agents/gasu_agent.py::GASUMILPAgent._build_model",
    "environments/envs/Integrated scheduling and maintenance (SchedMaintEnv)/gym_env.py::production_and_external_purchase_cost, demand_penalty, step",
    "environments/envs/Integrated scheduling and maintenance (SchedMaintEnv)/gym_env.py::reset (stochastic MTTF sampling is GASU-v1 only)",
]

BLENDING_SOURCE_REFS = [
    "algorithms/optimization_agents/causal_snapshot.py::make_blending_snapshot",
    "algorithms/optimization_agents/blending_agent.py::BlendingRollingOptimizationAgent._solve",
    "environments/envs/Multiperiod Blending Problem(BlendingEnv)/full_space_opt.py::material_balance_rule1_1, material_balance_rule2, material_balance_rule3_1, obj_function",
    "environments/envs/Multiperiod Blending Problem(BlendingEnv)/gym_env.py::compute_reward_flowarc, compute_reward_sold_bought, step",
]


def _validate_horizons(horizon: int, forecast_horizon: int) -> tuple[int, int]:
    horizon = int(horizon)
    forecast_horizon = int(forecast_horizon)
    if horizon < 5:
        raise ValueError("the long-horizon process diagnostics require horizon >= 5")
    if not 2 <= forecast_horizon <= horizon:
        raise ValueError("forecast_horizon must be between 2 and horizon")
    return horizon, forecast_horizon


def _benchmark(family: str, horizon: int, forecast_horizon: int, profile_length: int) -> dict:
    return {
        "family": family,
        "seed": 7,
        "episode_horizon": horizon,
        "forecast_horizon": forecast_horizon,
        "known_steps": 1,
        "exact_lookahead": 1,
        "uncertain_lookahead": forecast_horizon - 1,
        "forecast_mode": "deterministic",
        "forecast": {
            "mode": "deterministic",
            "known_steps": 1,
            # Reserve observation-space headroom for the external causal tool.
            # This is not a native forecast bias: deterministic native forecasts
            # are replaced by the runner's public forecast service.
            "bias": 1.0,
            "noise_std": 0.0,
            "clip_min": None,
        },
        "profile_length": profile_length,
        "sample_on_reset": False,
    }


def _asu_config(horizon: int, forecast_horizon: int) -> dict:
    products = ["LIN", "LOX", "LAR"]
    profile_length = horizon + forecast_horizon + 1
    price_profile = [1.0] * profile_length

    # The ASU MILP chooses a convex combination of the origin and three
    # product-specific operating vertices.  C is calibrated so the exact
    # window needs no production, while the biased window needs some production
    # in every one of its periods (including the current decision). Setting
    # total actual daily demand equal to C also makes the receding rollout
    # feasible at the tight boundary after the first forecast window.
    capacity = 3.0 - 1.5 / forecast_horizon
    actual_demand = capacity / 3.0
    demand_profile = {
        product: [actual_demand] * profile_length for product in products
    }
    points = [
        (0.0, 0.0, 0.0),
        (capacity, 0.0, 0.0),
        (0.0, capacity, 0.0),
        (0.0, 0.0, capacity),
    ]
    demand_table = {
        str(period + 1): {product: actual_demand for product in products}
        for period in range(profile_length)
    }
    price_table = {
        str(period + 1): {str(hour): 1.0 for hour in range(1, 25)}
        for period in range(profile_length)
    }
    liq_prod_data = {
        product: {
            str(vertex): float(point[product_index])
            for vertex, point in enumerate(points)
        }
        for product_index, product in enumerate(products)
    }
    z_history = {}
    for pair in ("OFF_Liquid_SU", "Liquid_SU_Liquid_Prod", "Liquid_Prod_OFF"):
        z_history.update({f"{pair}_{period}": 0 for period in (-4, -3, -2, -1)})

    config = {
        "price": price_table,
        "demand": demand_table,
        "products": products,
        "IV_u": {product: 100.0 for product in products},
        "IV_i": {
            product: float(forecast_horizon * actual_demand)
            for product in products
        },
        "fixed_cost": [1.0],
        "dynamic_cost": [0.2],
        "liq_prod_data": liq_prod_data,
        "delta": {"OFF": 0.0, "Liquid_SU": 0.0, "Liquid_Prod": 0.0},
        "gamma": {
            f"{mode}_{product}": (0.8 if mode == "Liquid_Prod" else 0.0)
            for mode in ("OFF", "Liquid_SU", "Liquid_Prod")
            for product in products
        },
        "y_i": {"OFF": 1, "Liquid_SU": 0, "Liquid_Prod": 0},
        "IV_l": {product: 0.0 for product in products},
        "IV_f": {product: 0.0 for product in products},
        "theta_minon": [0, 1, 2, 3, 4],
        "theta_minoff": [0, 1, 2, 3, 4],
        "theta_startup": [0, 1],
        "total_hours": [horizon],
        "interval_hours": [1],
        "z_history": z_history,
        "penalty_threshold": 0.0,
        "benchmark": {
            **_benchmark("ASU", horizon, forecast_horizon, profile_length),
            "period_hours": 1,
            "price_profile": price_profile,
            "demand_profile": demand_profile,
            "initial_state": {
                "IV": {
                    product: float(forecast_horizon * actual_demand)
                    for product in products
                }
            },
        },
    }
    return config


def _gasu_config(horizon: int, forecast_horizon: int) -> dict:
    profile_length = horizon + forecast_horizon + 1
    initial_compressor_state = {"TLCM": 0, "TSLM": 0, "CDM": 0}
    return {
        "demand": [1.0] * profile_length,
        "electricity_prices": [1.0] * profile_length,
        "compressors": [
            {
                "comp_id": "C1",
                "capacity": 2.0,
                # Compressor normalizes this field by 750 on construction,
                # giving the intended native specific-energy coefficient 1.
                "specific_energy": 750.0,
                "mttf": 100,
                "mttr": 1,
                "mntr": 100,
                **initial_compressor_state,
            }
        ],
        "T": horizon,
        "state_horizon": forecast_horizon,
        "penalty_threshold": 0.0,
        "benchmark": {
            **_benchmark("GASU", horizon, forecast_horizon, profile_length),
            "demand_profile": [1.0] * profile_length,
            "price_profile": [1.0] * profile_length,
            "initial_state": {"compressors": [initial_compressor_state]},
        },
    }


def _blending_config(horizon: int, forecast_horizon: int) -> dict:
    profile_length = horizon + forecast_horizon + 1
    supply = [2.0] * profile_length
    demand = [1.0] * profile_length
    supply_schedule = {str(period): 2.0 for period in range(profile_length)}
    demand_schedule = {str(period): 1.0 for period in range(profile_length)}
    initial = {"sources": {"s1": 0.0}, "blenders": {"j1": 0.0}, "demands": {"p1": 0.0}}
    env_init_cfgs = {
        "illegal_act_handling": "none",
        "T": horizon,
        "MAXFLOW": 2.0,
        "window_len": forecast_horizon,
        "tau0": {"s1": supply_schedule},
        "delta0": {"p1": demand_schedule},
        "sigma": {"s1": {"q1": 0.5}},
        "sigma_lb": {"p1": {"q1": 0.5}},
        "sigma_ub": {"p1": {"q1": 0.5}},
        "s_inv_lb": {"s1": 0.0},
        "s_inv_ub": {"s1": 4.0},
        "d_inv_lb": {"p1": 0.0},
        "d_inv_ub": {"p1": 4.0},
        "b_inv_lb": {"j1": 0.0},
        "b_inv_ub": {"j1": 4.0},
        "betaT_d": {"p1": 4.0},
        "betaT_s": {"s1": 1.0},
        "alpha": 0.01,
        "beta": 0.01,
        # Flattening follows this insertion order: source flow, demand flow,
        # source purchase, then demand sale.
        "action_sample": {
            "source_blend": {"s1": {"j1": 1}},
            "blend_blend": {},
            "blend_demand": {"j1": {"p1": 1}},
            "tau": {"s1": 1},
            "delta": {"p1": 1},
        },
        "connections": {
            "source_blend": {"s1": ["j1"]},
            "blend_blend": {"j1": []},
            "blend_demand": {"j1": ["p1"]},
        },
        "benchmark": {
            **_benchmark("Blending", horizon, forecast_horizon, profile_length),
            "supply_profile": supply,
            "demand_profile": demand,
            "initial_state": initial,
        },
    }
    return {"penalty_threshold": 0.0, "env_init_cfgs": env_init_cfgs}


def build_cases(horizon: int = 12, forecast_horizon: int = 4) -> list[dict]:
    """Return small native ASU, GASU, and blending cases with manual expectations."""

    horizon, forecast_horizon = _validate_horizons(horizon, forecast_horizon)
    profile_length = horizon + forecast_horizon + 1
    actual_demand = [1.0] * horizon
    asu_capacity = 3.0 - 1.5 / forecast_horizon
    asu_actual_demand = asu_capacity / 3.0
    asu_shortfall = 3.0 * (forecast_horizon - 1)
    asu_first_minimum = asu_shortfall - (forecast_horizon - 1) * asu_capacity

    return [
        {
            "family": "asu",
            "config": _asu_config(horizon, forecast_horizon),
            "description": (
                "Three-product ASU with exact constant prices/demand and starting "
                "stocks that just cover the exact forecast window. The future-only "
                "demand overestimate forces positive production in the first period."
            ),
            "expected": {
                "demand_channel_contains": "demand",
                "actual_demand_per_product": asu_actual_demand,
                "future_forecast_demand_per_product": asu_actual_demand + 1.0,
                "forecast_window_per_product": [
                    asu_actual_demand,
                    *([asu_actual_demand + 1.0] * (forecast_horizon - 1)),
                ],
                "actual_price": 1.0,
                "initial_inventory_per_product": float(
                    forecast_horizon * asu_actual_demand
                ),
                "inventory_capacity_per_product": 100.0,
                "production_capacity_per_period": asu_capacity,
                "first_period_production_minimum": asu_first_minimum,
                "first_period_production_maximum": asu_capacity,
                "exact_first_period_lambda_sum": 0.0,
                "biased_first_period_lambda_sum": 1.0,
                "first_period_cost_formula": "1.0 + 0.2 * sum(production_by_product)",
                "actual_cost_per_period_is_modelled_without_shortfall": True,
                "analytical_reasoning": (
                    "For every product, the exact initial planning window requires "
                    f"{forecast_horizon * asu_actual_demand:.12g} units and starts "
                    "with exactly that inventory, "
                    "so the unique minimum-cost first decision is idle. Under the "
                    "causal +1 future-demand forecast, the window requires "
                    f"{forecast_horizon * asu_actual_demand + forecast_horizon - 1:.12g} "
                    "units per product, a total shortage "
                    f"of {asu_shortfall:g}. One active period can produce at most "
                    f"{asu_capacity:.12g} total units. The other {forecast_horizon - 1} "
                    "periods cannot cover the shortage by themselves, so the first "
                    f"period must produce at least {asu_first_minimum:.12g} units. "
                    f"Actual demand is C/3 = {asu_actual_demand:.12g} per product "
                    "in every period, so total actual demand is exactly C, the "
                    "plant's one-period production capacity; this keeps each "
                    "subsequent rolling forecast feasible at this exact boundary. "
                    "Positive fixed and variable costs make the exact-current case "
                    "idle. The optimizer must satisfy the exact current demand slot; "
                    "native inventory balances and cost equations are checked at "
                    "every step."
                ),
                "source_refs": ASU_SOURCE_REFS,
            },
            "seed": 7,
        },
        {
            "family": "gasu",
            "config": _gasu_config(horizon, forecast_horizon),
            "description": (
                "One reliable two-unit compressor, constant one-unit actual demand "
                "and price, and a future-only demand forecast of two."
            ),
            "expected": {
                "demand_channel_contains": "demand",
                "actual_demand": actual_demand,
                "actual_price": 1.0,
                "future_forecast_demand": 2.0,
                "compressor_capacity": 2.0,
                "compressor_specific_energy": 1.0,
                "max_purchase_quantity": 2.0,
                "external_purchase_price": 2.0,
                "stochastic_mttf_enabled": False,
                "action_order": ["maintenance", "production_rate", "external_purchase_fraction"],
                "action_per_period": [0.0, 0.5, 0.0],
                "reward_per_period": -1.0,
                "cumulative_reward": -float(horizon),
                "cumulative_cost": 0.0,
                "analytical_reasoning": (
                    "The exact current demand is one. Producing one unit with the "
                    "single compressor costs 1 (capacity 2, rate 0.5, native "
                    "specific energy 1, price 1); external supply costs 2 per unit. "
                    "The compressor cannot reach its maintenance threshold during "
                    "this episode and is not maintenance-eligible initially. Thus "
                    "the unique minimum-cost current action supplies one unit with "
                    "the compressor. Future overestimated demand is visible to the "
                    "bounded optimizer but does not change this decoupled current "
                    "dispatch. Exact demand balance gives zero safety cost each day."
                ),
                "source_refs": GASU_SOURCE_REFS,
            },
            "seed": 7,
        },
        {
            "family": "blending",
            "config": _blending_config(horizon, forecast_horizon),
            "description": (
                "Single-source, single-blender, single-demand tank system with "
                "matching fixed quality and profitable sales; future demand is "
                "overestimated while current availability remains exact."
            ),
            "expected": {
                "demand_channel_contains": "demand",
                "actual_demand": actual_demand,
                "actual_source_availability": 2.0,
                "future_forecast_demand": 2.0,
                "source_purchase_cost_per_unit": 1.0,
                "sale_revenue_per_unit": 4.0,
                "fixed_flow_cost_per_active_arc": 0.01,
                "variable_flow_cost_per_unit": 0.01,
                "action_coordinate_order": [
                    "source_to_blender_flow",
                    "blender_to_demand_flow",
                    "source_purchase",
                    "demand_sale",
                ],
                "first_period_physical_action": [2.0, 0.0, 2.0, 0.0],
                "first_period_reward": -2.03,
                "four_period_feasible_objective": 11.88,
                "inventory_bounds": [0.0, 4.0],
                "quality": 0.5,
                "cumulative_cost": 0.0,
                "analytical_reasoning": (
                    "All tanks start empty and source availability is two. The "
                    "first modeled period cannot simultaneously feed and withdraw "
                    "from the blender; no sale is possible then. A two-unit "
                    "source-to-blender move now supports the next forecast slot "
                    "(demand two). Each delivered unit has gross margin 4-1=3, far above "
                    "the 0.01 fixed-per-arc and 0.01-per-unit flow charges, so the "
                    "optimizer buys and transfers the full two units in period one. "
                    "That action yields no immediate sale and reward "
                    "-(2 purchase + 0.01 fixed flow + 0.02 variable flow) = -2.03; "
                    "subsequent sales are limited by the exact one-unit physical "
                    "demand. The source balance explicitly permits buying and feeding "
                    "in one period: source inventory is prior inventory plus buys "
                    "minus source-to-blender flow. The no-in/out constraint only "
                    "prevents source-to-blender and blender-to-demand flows together. "
                    "For the four-period window [1, 2, 2, 2], buying/feeding two in "
                    "period one, selling two in period two while buying two at the "
                    "source, feeding those two in period three, and selling two in "
                    "period four is feasible. Its model objective is "
                    "16 - 4 - 4*0.01 - 8*0.01 = 11.88. A buy-only first action delays "
                    "the first feasible sale and cannot match that four-period plan; "
                    "the expected first feed is therefore not based on a tie. The "
                    "same first feed can also be optimal under an exact forecast "
                    "because inventory has no carrying charge, so the test does not "
                    "claim this action alone isolates the forecast effect. Inventory "
                    "balances, no-in/out, and fixed quality are checked through the "
                    "rollout."
                ),
                "source_refs": BLENDING_SOURCE_REFS,
            },
            "seed": 7,
        },
    ]
