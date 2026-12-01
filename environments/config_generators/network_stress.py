"""Controlled stress cases for the generated twelve-period RTN/STN networks."""

from copy import deepcopy


STRESS_SCENARIOS = (
    "closed_market",
    "thin_orders",
    "back_to_back",
    "late_surge",
    "price_spike",
    "tight_storage",
    "capped_upstream",
    "cancelled_order",
    "staged_surge",
)


def make_network_stress_config(base: dict, case: str, *, level: int = 1) -> dict:
    """Change demand, inventory, capacity or prices while keeping network topology."""
    if case not in STRESS_SCENARIOS or level not in (1, 2, 3):
        raise ValueError(f"unsupported stress case or level: {case!r}/{level}")
    if base.get("difficulty") != "m" or any(len(series) != 12 for series in base["demand"].values()):
        raise ValueError("stress cases require the generated twelve-period RTN or STN configuration")
    config = deepcopy(base)
    first, second = (config["products"][p] for p in ("product_1", "product_2"))
    prices = config["utility_costs"]["utility_1"]

    if case == "tight_storage":
        cap = (28.0, 24.0, 21.0)[level - 1]
        for bounds in (first, second):
            bounds.update(Xmax=cap, X0=min(bounds["X0"], 8.0))
        for series in config["demand"].values():
            for period in series:
                series[period] *= 0.65
        return config

    for series in config["demand"].values():
        for period in series:
            series[period] = 0.0
    demand_first, demand_second = (config["demand"][p] for p in ("product_1", "product_2"))

    # Config keys are one-based. Native decision times and the replay are zero-based.
    if case == "closed_market":
        for period in prices:
            prices[period] *= 1.0 + 0.5 * (level - 1)
    elif case == "thin_orders":
        first["X0"] = second["X0"] = 2.0
        demand_first.update({"4": -3.0, "9": -float(1 + level)})
        demand_second.update({"6": -float(2 + level), "11": -2.0})
    elif case == "back_to_back":
        second["X0"] = 0.0
        demand_second.update({"3": -1.0, "4": -float(7 + level)})
        # The relaxed planner prefers to move volume to the cheaper adjacent start.
        prices.update({"1": 2.0, "2": 0.35})
    elif case == "late_surge":
        second["X0"] = 0.0
        demand_second[str(5 + level + 1)] = -float(28 + 4 * level)
    elif case in ("capped_upstream", "staged_surge"):
        second["X0"] = 0.0
        config["intermediates"]["intermediate_1"]["X0"] = 0.0
        task = config["tasks"]["task_1"]
        caps = (2.0, 1.6, 1.2) if case == "capped_upstream" else (2.4, 2.2, 2.0)
        cap = caps[level - 1]
        if isinstance(task["Vmax"], dict):
            task["Vmax"]["equipment_1"] = cap
        else:
            task["Vmax"] = cap
        if case == "capped_upstream":
            demand_second["7"] = -10.0
        else:
            demand_second["10"] = -float(26 + 2 * level)
    else:
        # The two worlds are indistinguishable when the only cheap slot is visible.
        # The order enters the four-period window only after that slot has passed.
        first["X0"] = 0.0
        if case == "price_spike":
            demand_first["7"] = -float(6 + 2 * (level - 1))
        for period in prices:
            prices[period] = 0.05 if period == "1" else (12.0, 20.0, 25.0)[level - 1]
    return config
