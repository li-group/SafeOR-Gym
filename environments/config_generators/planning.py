"""Matched planning cases for SafeOR's existing topologies."""

from copy import deepcopy
from statistics import mean

from .network_stress import make_network_stress_config


PLANNING_CASES = ("staged_peaks", "late_shift")
LONG_PLANNING_CASES = ("easy", "medium", "hard")
PLANNING_HORIZONS = (12, 24, 48)
_DEMAND_FACTORS = (1.0, 1.10, 0.95, 1.15)
SURPLUS_TERMS = {
    "asu": (0.25, "leftover liquid product at episode end"),
    "gasu": (0.25, "gas produced or purchased above demand"),
    "blending": (0.25, "unsold material left in tanks at episode end"),
    "supply_chain": (0.10, "items on hand or still inbound at episode end"),
    "rtn": (0.25, "finished goods on hand or still due at episode end"),
    "stn": (0.25, "finished goods on hand or still due at episode end"),
    "grid_storage": (0.50, "electricity oversupply after storage and network flows"),
    "unit_commitment": (5.0, "electricity oversupply after dispatch and network flows"),
    "gtep": (0.02, "unused available generation capacity after network flows, per period"),
}


def with_surplus_charge(config, family, enabled):
    """Vary only the operating charge in an already generated world."""
    config = deepcopy(config)
    rate = SURPLUS_TERMS[family][0] if enabled else 0.0
    if family in {"rtn", "stn"}:
        for product in config["products"].values():
            product["disposal_cost"] = rate
    else:
        config["surplus_charge"] = rate
    return config


def _asu(config, peaks):
    benchmark = config["benchmark"]
    prices = benchmark["price_profile"]
    for t in range(len(prices)):
        prices[t] *= 2.5 if t in peaks else (0.35 if t + 1 in peaks else 1.0)
        for hour in config["price"][str(t + 1)]:
            config["price"][str(t + 1)][hour] = prices[t]
    for index, product in enumerate(config["products"]):
        cancelled = peaks == (6, 10) and index == len(config["products"]) - 1
        initial = 0.55 if cancelled else 0.15
        benchmark["initial_state"]["IV"][product] = config["IV_i"][product] = initial
        series = benchmark["demand_profile"][product]
        for t, value in enumerate(series):
            series[t] = 0.7 + 0.3 * value if t == peaks[index % 2] else 0.04 + 0.1 * value
            if cancelled:
                series[t] = 0.0
            config["demand"][str(t + 1)][product] = series[t]


def _gasu(config, peaks):
    benchmark = config["benchmark"]
    for t, demand in enumerate(config["demand"]):
        config["demand"][t] = 3.4 + 0.18 * demand if t in peaks else 0.18 + 0.25 * demand
    # Make maintenance useful before the second peak while keeping a feasible fleet.
    for index, compressor in enumerate(config["compressors"]):
        compressor["mttf"] = 7 + 2 * index
    benchmark["demand_profile"] = config["demand"]


def _blending(data, peaks):
    # The edited schedules are authoritative for these scenarios. Benchmark
    # profiles would otherwise replace the first source and demand at reset.
    benchmark = data["benchmark"]
    benchmark.pop("supply_profile", None)
    benchmark.pop("demand_profile", None)
    benchmark["sample_on_reset"] = False
    for series in data["tau0"].values():
        for t, value in tuple(series.items()):
            k = int(t)
            series[t] = min(2.5, 1.0 + value) if k + 2 in peaks else 0.04 + 0.06 * value
    for series in data["delta0"].values():
        for t, value in tuple(series.items()):
            series[t] = min(2.2, 1.1 + value) if int(t) in peaks else 0.08 * value


def _grid(data, peaks):
    for bus, series in data["PowerDemandAtBus"].items():
        data["BatteryInitialCharge"][bus] = 0.1
        data["BatteryUpLimit"][bus] = 4.0
        for t, value in tuple(series.items()):
            # Simultaneous peaks exhaust instantaneous generation, making stored energy useful.
            k = int(t) - 1
            series[t] = (data["GeneratorUpperLimit"][bus] + 0.6 + 0.08 * value
                         if k in peaks else 0.6 * value)
    data["dmax_global"] = max(max(series.values()) for series in data["PowerDemandAtBus"].values()) * 1.5


def _gtep(data, peaks):
    capacity = min(data["gencap"].values())
    for index, series in enumerate(data["demand"].values()):
        for t, value in tuple(series.items()):
            k = int(t) - 1
            series[t] = ((1.12 * capacity if k == peaks[index % 2] else 0.38 * capacity)
                         + 0.1 * value)
    for line in data["tlcap"]:
        data["tlcap"][line] = 0.8 * capacity


def _unit_commitment(config, peaks):
    common, data = config["common"], config["UC-v0"]
    peak_capacity = common["P_max"][0]
    for t, row in enumerate(data["deterministic_demand"]):
        row[0] = 1.25 * peak_capacity if t in peaks else (0.5 + row[0] * 0.22)
    common["production_price_profile"] = [
        1.45 if t in peaks else 0.8 for t in range(common["T"])
    ]
    common["RU"] = [0.50 * maximum for maximum in common["P_max"]]
    common["RD"] = [0.55 * maximum for maximum in common["P_max"]]
    common["p0"][0] = common["p0_prev"][0] = data["deterministic_demand"][0][0]


def make_planning_config(base, family, case, *, horizon=12):
    """Keep each native graph and four-step forecast contract; alter the physical instance."""
    if horizon not in PLANNING_HORIZONS:
        raise ValueError(f"Unsupported planning horizon {horizon}")
    if horizon != 12:
        if case in LONG_PLANNING_CASES:
            config = _tier_template(base, family, case)
        else:
            config = make_planning_config(base, family, case)
        return _extend_planning_case(config, family, horizon, case=case)
    if case not in PLANNING_CASES:
        raise ValueError(f"Unknown planning case {case!r}")
    if family in {"rtn", "stn"}:
        network_case = "back_to_back" if case == "staged_peaks" else "staged_surge"
        return make_network_stress_config(base, network_case)
    if family == "supply_chain":
        from .supply_planning import make_supply_planning_config

        return make_supply_planning_config(base, case)
    config = deepcopy(base)
    peaks = (4, 7) if case == "staged_peaks" else (6, 10)
    if family in {"asu", "gasu", "unit_commitment"}:
        {"asu": _asu, "gasu": _gasu, "unit_commitment": _unit_commitment}[family](config, peaks)
    else:
        {"blending": _blending, "grid_storage": _grid, "gtep": _gtep}[family](config["env_init_cfgs"], peaks)
    return config


def _tier_template(base, family, tier):
    if tier == "medium":
        config = make_planning_config(base, family, "staged_peaks")
        if family == "supply_chain":
            profile = config["env_init_cfgs"]["demand_parameters"]["profile"]
            profile[3], profile[4] = profile[4], profile[3]
        return config
    if family in {"rtn", "stn"}:
        if tier == "easy":
            return make_network_stress_config(base, "thin_orders")
        return make_network_stress_config(base, "staged_surge", level=2)

    config = make_planning_config(base, family, "late_shift")
    inputs = config.get("env_init_cfgs", config)
    if family == "asu":
        prices = config["benchmark"]["price_profile"]
        prices[:12] = [mean(prices[:12])] * 12 if tier == "easy" else [0.25] * 3 + [3.0] * 9
        for series in config["benchmark"]["demand_profile"].values():
            if tier == "easy":
                series[:12] = [mean(series[:12])] * 12
    elif family == "gasu":
        if tier == "easy":
            config["demand"][:12] = [mean(config["demand"][:12])] * 12
            config["compressors"] = deepcopy(base["compressors"])
        else:
            # An overhaul occupies the full uncertain part of the planning window.
            for compressor in config["compressors"]:
                compressor["mttr"] = 3
            config["demand"][7] = config["demand"][6]
    elif family == "blending":
        for series in inputs["tau0"].values():
            if tier == "easy":
                series.update({str(t): max(series.values()) for t in range(12)})
            else:
                # Buy the same feed before its eventual sales enter the public forecast.
                series["1"], series["4"] = series["4"], series["1"]
                series["7"], series["8"] = series["8"], series["7"]
        if tier == "easy":
            for series in inputs["delta0"].values():
                series.update({str(t): mean(list(series.values())[:12]) for t in range(12)})
    elif family == "grid_storage":
        for bus, series in inputs["PowerDemandAtBus"].items():
            if tier == "easy":
                level = 0.5 * inputs["GeneratorUpperLimit"][bus]
                series.update({str(t): level for t in range(1, 13)})
            else:
                # Saturated shoulders block recharging once the first peak is visible.
                upper = inputs["GeneratorUpperLimit"][bus]
                series.update({str(t): upper for t in (3, 4, 5, 6, 9, 10)})
                series["8"] = series["7"]
    elif family == "gtep":
        for line in inputs["tlcap"]:
            inputs["tlcap"][line] *= 2 if tier == "easy" else 0.45
        for series in inputs["demand"].values():
            if tier == "easy":
                level = mean(series.values())
                series.update({str(t): level for t in range(1, 13)})
            else:
                # Keep demand elevated after a capacity expansion becomes attractive.
                series["8"] = max(series["7"], series["8"])
                series["12"] = max(series["11"], series["12"])
    elif family == "supply_chain":
        params = inputs["demand_parameters"]
        if tier == "easy":
            params["profile"] = [params["mean"]] * 12
            for node, stock in inputs["initial_inv"].items():
                inputs["initial_inv"][node] = max(stock, 2 * params["mean"])
        else:
            params["profile"][10], params["profile"][6] = params["profile"][6], 0.0
            params["profile"][11] = params["profile"][10]
            for route in inputs["lead_times"]:
                inputs["lead_times"][route] += 3
            # Seed one upstream buffer to cover the first cluster before a new
            # factory order can cross the full network.
            first_distributor = inputs["num_markets"] + inputs["num_retailers"]
            node = str(first_distributor) if str(first_distributor) in inputs["initial_inv"] else first_distributor
            inputs["initial_inv"][node] = sum(params["profile"])
    elif family == "unit_commitment":
        common, demand = config["common"], config["UC-v0"]["deterministic_demand"]
        if tier == "easy":
            level = 0.65 * common["P_max"][0]
            for row in demand:
                row[0] = level
            common["p0"][0] = common["p0_prev"][0] = level
            common["production_price_profile"] = [1.0] * 12
        else:
            common["RU"] = [0.14 * maximum for maximum in common["P_max"]]
            common["SU"] = common["RU"].copy()
            demand[7][0] = demand[6][0]
            demand[11][0] = demand[10][0]
    return config


def _repeat_series(series, factors):
    return [value * factor for factor in factors for value in series[:12]]


def _repeat_schedule(series, factors, *, start=1):
    values = [series[str(t)] for t in range(start, start + 12)]
    return dict(zip(map(str, range(start, start + 12 * len(factors))), _repeat_series(values, factors)))


def _extend_planning_case(config, family, horizon, *, case):
    """Extend the medium physical scenario with recurring peaks and continuous state."""
    factors = _DEMAND_FACTORS[:horizon // 12]
    if family in {"rtn", "stn"}:
        for field in ("demand", "utility_costs"):
            for name, series in config[field].items():
                config[field][name] = {
                    str(block * 12 + t): series[str(t)] * (factor if field == "demand" else 1.0)
                    for block, factor in enumerate(factors) for t in range(1, 13)
                }
        config["elec_cost"] = {
            str(t + 1): config["elec_cost"][str(t % 12 + 1)] for t in range(horizon)
        }
        # Add another product order at the recurring peak after the first block.
        demand = config["demand"]
        if case != "easy":
            for block in range(1, len(factors)):
                peak = min(range(1, 13), key=lambda t: demand["product_2"][str(block * 12 + t)])
                demand["product_1"][str(block * 12 + peak)] = -3.0 * factors[block]
    elif family == "supply_chain":
        inputs = config["env_init_cfgs"]
        inputs["T"] = horizon
        params = inputs["demand_parameters"]
        profile = [value * factor for factor in factors for value in params["profile"]]
        params["profile"] = profile
        params["mean"] = sum(profile) / horizon
    elif family == "unit_commitment":
        common, inputs = config["common"], config["UC-v0"]
        common["T"] = horizon
        common["production_price_profile"] *= len(factors)
        inputs["deterministic_demand"] = [
            [value * factor for value in row]
            for factor in factors for row in inputs["deterministic_demand"]
        ]
    elif family == "asu":
        benchmark = config["benchmark"]
        benchmark["episode_horizon"] = horizon
        config["total_hours"] = [horizon]
        prices = benchmark["price_profile"][:12] * len(factors) + benchmark["price_profile"][12:]
        benchmark["price_profile"] = prices
        profiles = benchmark["demand_profile"]
        for product, series in profiles.items():
            profiles[product] = _repeat_series(series, factors) + series[12:]
        config["price"] = {str(t + 1): dict.fromkeys(config["price"]["1"], price)
                           for t, price in enumerate(prices)}
        config["demand"] = {str(t + 1): {product: values[t] for product, values in profiles.items()}
                            for t in range(len(prices))}
    elif family == "gasu":
        config["T"] = config["benchmark"]["episode_horizon"] = horizon
        config["demand"] = _repeat_series(config["demand"], factors) + config["demand"][12:]
        prices = config["electricity_prices"]
        config["electricity_prices"] = prices[:12] * len(factors) + prices[12:]
        config["benchmark"]["demand_profile"] = config["demand"]
        config["benchmark"]["price_profile"] = config["electricity_prices"]
    else:
        inputs = config["env_init_cfgs"]
        if family == "blending":
            inputs["T"] = inputs["benchmark"]["episode_horizon"] = horizon
            for field in ("tau0", "delta0"):
                tail = dict.fromkeys(map(str, range(horizon, horizon + inputs["window_len"])), 0.0)
                inputs[field] = {name: _repeat_schedule(series, factors, start=0) | tail
                                 for name, series in inputs[field].items()}
        elif family == "grid_storage":
            inputs["time_periods"] = horizon
            for bus, series in inputs["PowerDemandAtBus"].items():
                if case == "hard":
                    upper = inputs["GeneratorUpperLimit"][bus]
                    inputs["PowerDemandAtBus"][bus] = {
                        str(12 * block + t): (series[str(t)] * factor if series[str(t)] < upper
                                             else upper + min(1.2, (series[str(t)] - upper) * factor))
                        for block, factor in enumerate(factors)
                        for t in range(1, 13)
                    }
                else:
                    inputs["PowerDemandAtBus"][bus] = _repeat_schedule(series, factors)
            inputs["dmax_global"] = 1.5 * max(max(series.values()) for series in inputs["PowerDemandAtBus"].values())
        elif family == "gtep":
            inputs["T"] = horizon
            inputs["demand"] = {name: _repeat_schedule(series, factors) for name, series in inputs["demand"].items()}
    return config
