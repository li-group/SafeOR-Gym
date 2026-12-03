"""Hand-computable constant-profile cases for the native energy optimizers.

All profiles below are constant in realized time.  The diagnostic runner supplies
the public causal forecast [exact current value, persistence + one unit on future
demand slots]; the solver only receives that public window and current state.
Expected values are derived from the native equations, not sampled solver output.
"""

from __future__ import annotations


def build_cases(horizon: int = 12, forecast_horizon: int = 4) -> list[dict]:
    """Return compact GTEP, storage, and UC cases with analytic expectations."""

    horizon = int(horizon)
    forecast_horizon = int(forecast_horizon)
    if horizon < 5:
        raise ValueError("the long-horizon energy diagnostics require horizon >= 5")
    if not 2 <= forecast_horizon <= horizon:
        raise ValueError("forecast_horizon must be between 2 and horizon")

    demand = 1.0
    overestimated_window = [demand] + [demand + 1.0] * (forecast_horizon - 1)
    actual_profile = [demand] * horizon

    gtep_config = {
        "penalty_threshold": 0.0,
        "env_init_cfgs": {
            "action_sample": {
                "addgen": {"g": {"r": 0}},
                "powflow": {},
            },
            "T": horizon,
            "window_len": forecast_horizon,
            "gencap": {"g": 1.0},
            "maxgen": {"g": {"r": 2}},
            "tlcap": {},
            "installcost": {"generators": {"g": 1.0}, "transmission": {}},
            "demand": {
                "r": {str(period + 1): demand for period in range(horizon)}
            },
            "forecast_mode": "deterministic",
            "forecast_known_steps": forecast_horizon,
            "forecast_noise_std": 0.0,
            "forecast_bias": 0.0,
        },
    }

    grid_config = {
        "penalty_threshold": 0.0,
        "env_init_cfgs": {
            "time_periods": horizon,
            "Buses": [1],
            "Generators": [1],
            "TransmissionLines": [],
            "DeEnergizedLines": [],
            "BusGeneratorLink": {"1": 1},
            "PowerDemandAtBus": {
                "1": {str(period + 1): demand for period in range(horizon)}
            },
            "LineSusceptance": {},
            "LinePowerFlowLimit": {},
            "LineUpperVoltageAngle": {},
            "LineLowerVoltageAngle": {},
            "GeneratorLowerLimit": {"1": 0.0},
            "GeneratorUpperLimit": {"1": 2.0},
            "BatteryLowLimit": {"1": 0.0},
            "BatteryUpLimit": {"1": 0.5},
            "BatteryInitialCharge": {"1": 0.0},
            "LowerBatteryChargeRate": {"1": 0.0},
            "UpperBatteryChargeRate": {"1": 0.5},
            "LowerBatteryDischargeRate": {"1": 0.0},
            "UpperBatteryDischargeRate": {"1": 0.5},
            "ChargeEfficiency": 1.0,
            "CarryOverRate": 1.0,
            "PolynomialDegree": 3,
            "GeneratorCost": {
                "(1,0)": 0.0,
                "(1,1)": 0.0,
                "(1,2)": 1.0,
            },
            "Kslack": 100.0,
            "Kls": 100.0,
            "ThetaMax": 0.3,
            "PhiBalance": 100.0,
            "PhiThetaAction": 1000.0,
            "PhiPower": 10.0,
            "PhiCharge": 1000.0,
            "PhiDischarge": 1000.0,
            "PhiSlack": 100.0,
            "PhiShed": 25.0,
            "PhiSOC": 1000.0,
            "PhiTheta": 1000.0,
            "PhiFlowRatio": 100.0,
            "smax": 10.0,
            "dmax_global": 2.0,
            "DemandForecastHorizon": forecast_horizon,
            "forecast_mode": "deterministic",
            "forecast_known_steps": forecast_horizon,
            "forecast_noise_std": 0.0,
            "forecast_bias": 0.0,
        },
    }

    uc_config = {
        "penalty_threshold": 0.0,
        "common": {
            "penalty_factor_UT": 1.0,
            "penalty_factor_DT": 1.0,
            "penalty_factor_RampUp": 0.1,
            "penalty_factor_RampDown": 0.1,
            "penalty_factor_fmin": 0.1,
            "penalty_factor_fmax": 0.1,
            "penalty_threshold": 0.0,
            "T": horizon,
            "num_gen": 1,
            "model_type": "deterministic",
            "forecast_mode": "deterministic",
            "forecast_known_steps": forecast_horizon,
            "forecast_noise_std": 0.0,
            "forecast_bias": 0.0,
            "forecast_length": forecast_horizon,
            "P_max": [2.0],
            "P_min": [0.0],
            "a": [0.0],
            "b": [1.0],
            "c": [0.0],
            "UT": [2],
            "DT": [1],
            "RU": [2.0],
            "RD": [2.0],
            "SU": [2.0],
            "SD": [2.0],
            "hot_cost": [0.0],
            "cold_cost": [0.0],
            "cold_hrs": [0],
            "C_SD": [0.0],
            "C_LS": 100.0,
            "C_RP": 0.0,
            "R": 0.0,
            "scale_action": False,
            "no_change_before_0": True,
            "u0_seq": {"0": [1, 1, 1]},
            "u0_prev": [1],
            "u0": [1],
            "p0_prev": [1.0],
            "p0": [1.0],
        },
        "UC-v0": {
            "num_bus": 1,
            "gen_bus": {"0": 0},
            "bus_gen": {"0": [0]},
            "num_line": 0,
            "line_bus": {},
            "B": [],
            "F_max": [],
            "F_min": [],
            "Pi_max": [0.0],
            "Pi_min": [0.0],
            "pi0": [0.0],
            "loc": [1.0],
            "scale": [0.0],
            "deterministic_demand": [[demand] for _ in range(horizon)],
        },
    }

    return [
        {
            "family": "gtep",
            "config": gtep_config,
            "description": (
                "One-region discrete generation expansion: actual demand is one; "
                "the public forecast raises only future demand to two."
            ),
            "expected": {
                "demand_channel": "demand.region.r",
                "actual_demand": actual_profile,
                "forecast_window": overestimated_window,
                "generator_capacity": 1.0,
                "installation_cost": 1.0,
                "maximum_generators": 2,
                "planned_minimum_capacity_by_period": [
                    1.0,
                    *([2.0] * (forecast_horizon - 1)),
                ],
                "minimum_total_plan_additions": 2.0,
                "rollout_final_generator_count_range": [1, 2],
                "rollout_total_reward_range": [-2.0, -1.0],
                "analytical_reasoning": (
                    "The current exact slot needs one unit. Each later forecast slot "
                    "needs two units of installed capacity; positive unit installation "
                    "cost therefore makes two total additions necessary in the initial "
                    "plan. Equal per-period installation costs leave addition timing "
                    "degenerate, so the receding rollout may finish with one or two "
                    "units as the forecast horizon moves. Actual demand remains one, "
                    "so any rollout with at least one installed unit has zero physical "
                    "shortfall cost."
                ),
                "source_refs": [
                    "environments/envs/Generation and Transmission Expansion Planning(GTEPEnv)/full_space_opt.py::build_optimization_model",
                    "environments/envs/Generation and Transmission Expansion Planning(GTEPEnv)/gym_env.py::compute_reward_gen, compute_cost_demand_satisfaction",
                ],
            },
        },
        {
            "family": "grid_storage",
            "config": grid_config,
            "description": (
                "Single-bus quadratic generation with a half-unit lossless battery; "
                "the forecast creates an anticipatory first-period charge."
            ),
            "expected": {
                "demand_channel": "demand.bus.1",
                "actual_demand": actual_profile,
                "forecast_window": overestimated_window,
                "initial_energy": 0.0,
                "battery_capacity": 0.5,
                "first_period_physical_action": [1.5, 0.5, 0.0, 0.0],
                "last_period_net_discharge": 0.5,
                "cumulative_reward": -(horizon + 0.5),
                "cumulative_cost": 0.0,
                "analytical_reasoning": (
                    "Let m=forecast_horizon-1 be the number of forecast-high slots. "
                    "If c is charged in the exact current slot, convex generation "
                    "cost distributes its discharge evenly over those m identical "
                    "future slots, giving (1+c)^2 + m*(2-c/m)^2. Its unconstrained "
                    "minimizer c=m/(m+1) is at least 0.5 for every m>=1; the "
                    "battery rate/capacity bound therefore makes the optimum c=0.5, so the "
                    "initial action charges 0.5 and generates 1.5. For m=3, the "
                    "forecast plan can distribute discharge over three periods; it "
                    "need not put all 0.5 into the next one. Receding decisions retain "
                    "the energy while current demand is one and forecast demand is "
                    "two; the terminal actual period discharges 0.5. Actual operating "
                    "cost is therefore 2.25 + (horizon-2)*1 + 0.25 = horizon+0.5."
                ),
                "source_refs": [
                    "environments/envs/Grid Integrated Energy Storage (GridStorageEnv)/full_space_opt.py::create_energy_storage_model",
                    "environments/envs/Grid Integrated Energy Storage (GridStorageEnv)/gym_env.py::step",
                ],
            },
        },
        {
            "family": "unit_commitment",
            "config": uc_config,
            "description": (
                "One already-online generator with two-unit capacity and sufficient "
                "ramp; dispatch follows the exact current slot, not stale future demand."
            ),
            "expected": {
                "demand_channel": "demand",
                "actual_demand": actual_profile,
                "forecast_window": overestimated_window,
                "initial_commitment": 1,
                "initial_dispatch": 1.0,
                "forecast_plan_dispatch": [
                    1.0,
                    *([2.0] * (forecast_horizon - 1)),
                ],
                "rollout_commitment": 1,
                "rollout_dispatch": 1.0,
                "reward_per_period": -1.0,
                "cumulative_reward": -float(horizon),
                "cumulative_cost": 0.0,
                "analytical_reasoning": (
                    "The exact first demand and initial dispatch are one, so the "
                    "causal optimizer's first dispatch is one. The one-unit generator "
                    "can ramp to two for forecast-only future slots, but there is no "
                    "benefit to changing commitment. Actual demand stays one; with "
                    "linear unit production cost and zero startup/shutdown costs, each "
                    "period earns -1 and has zero safety cost."
                ),
                "source_refs": [
                    "environments/envs/UnitCommitment/full_space_opt.py::create_model",
                    "environments/envs/UnitCommitment/gym_env.py::_repair_action, _compute_production_reward, step",
                ],
            },
        },
    ]
