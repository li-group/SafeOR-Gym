from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from environments.seeded_configs import generate_seeded_config, seed_capabilities


ROOT = Path(__file__).resolve().parents[2]
FAMILIES = (
    "rtn",
    "stn",
    "supply_chain",
    "asu",
    "gasu",
    "blending",
    "gtep",
    "grid_storage",
    "unit_commitment",
)
ROLES = ("initial_state", "demand", "prices", "parameters", "forecast_error")


def _seeds() -> dict:
    return {
        "physical_world": {
            "initial_state": 11,
            "demand": 100,
            "prices": 200,
            "parameters": 0,
        },
        "information": {"forecast_error": 300},
    }


def _replace_seed(seeds: dict, role: str, value: int) -> dict:
    result = copy.deepcopy(seeds)
    if role == "forecast_error":
        result["information"][role] = value
    else:
        result["physical_world"][role] = value
    return result


_EXACT_SHAPE_KEYS = {
    "T",
    "time_periods",
    "episode_horizon",
    "forecast_horizon",
    "lookahead_horizon",
    "window_len",
    "forecast_length",
    "state_horizon",
    "DemandForecastHorizon",
    "num_gen",
    "num_bus",
    "num_line",
    "num_markets",
    "num_retailers",
    "num_distributors",
    "num_producers",
    "num_raw_distributors",
    "n_raw",
    "n_prod",
    "n_int_react",
    "n_int_prod",
    "n_equipment",
    "n_utility",
    "tau",
    "p",
    "raw_dist",
    "prod_dist",
    "int_react_dist",
    "int_prod_dist",
    "sigma",
    "sigma_lb",
    "sigma_ub",
    "Buses",
    "Generators",
    "TransmissionLines",
    "regions",
    "connections",
    "j_in",
    "j_out",
    "gen_bus",
    "bus_gen",
    "line_bus",
    "BusGeneratorLink",
    "raws",
    "prods",
    "int_react",
    "int_prod",
}


def _freeze(value):
    if isinstance(value, dict):
        return tuple(sorted(((key, _freeze(item)) for key, item in value.items()), key=repr))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def _shape(value, key=None):
    if key in _EXACT_SHAPE_KEYS:
        return ("fixed", _freeze(value))
    if isinstance(value, dict):
        return ("dict", tuple((child_key, _shape(item, child_key)) for child_key, item in value.items()))
    if isinstance(value, (list, tuple)):
        return ("list", tuple(_shape(item) for item in value))
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "number"
    return type(value).__name__


def _diff_paths(left, right, path=()):
    if isinstance(left, dict) and isinstance(right, dict):
        if left.keys() != right.keys():
            return {path}
        result = set()
        for key in left:
            result.update(_diff_paths(left[key], right[key], path + (str(key),)))
        return result
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        if len(left) != len(right):
            return {path}
        result = set()
        for index, (left_item, right_item) in enumerate(zip(left, right)):
            result.update(_diff_paths(left_item, right_item, path + (str(index),)))
        return result
    return set() if left == right else {path}


def _path_matches(pattern: str, actual: tuple[str, ...], env_id: str = "UC-v0") -> bool:
    pieces = pattern.replace("{env_id}", env_id).split(".")
    return len(pieces) <= len(actual) and all(
        expected == "*" or expected == observed
        for expected, observed in zip(pieces, actual[: len(pieces)])
    )


def _collect(config, pattern: str, env_id: str = "UC-v0"):
    pieces = pattern.replace("{env_id}", env_id).split(".")
    found = []

    def visit(value, offset, actual):
        if offset == len(pieces):
            found.append((actual, value))
            return
        part = pieces[offset]
        if part == "*":
            if isinstance(value, dict):
                for key, child in value.items():
                    visit(child, offset + 1, actual + (str(key),))
            elif isinstance(value, list):
                for index, child in enumerate(value):
                    visit(child, offset + 1, actual + (str(index),))
            return
        if isinstance(value, dict) and part in value:
            visit(value[part], offset + 1, actual + (part,))

    visit(config, 0, ())
    return found


def _horizon(config, family):
    if family in ("rtn", "stn"):
        return len(next(iter(config["demand"].values())))
    if family == "supply_chain":
        return config["env_init_cfgs"]["T"]
    if family == "asu":
        return config["benchmark"]["episode_horizon"]
    if family == "gasu":
        return config["benchmark"]["episode_horizon"]
    if family == "blending":
        return config["env_init_cfgs"]["T"]
    if family == "gtep":
        return config["env_init_cfgs"]["T"]
    if family == "grid_storage":
        return config["env_init_cfgs"]["time_periods"]
    return config["common"]["T"]


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(("difficulty", "horizon"), (("xxs", 3), ("m", 12)))
def test_small_and_medium_configs_are_json_ready_and_keep_expected_horizon(
    family, difficulty, horizon
):
    config = generate_seeded_config(family, difficulty, seeds=_seeds())
    json.dumps(config)
    assert _horizon(config, family) == horizon


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("role", ROLES)
def test_seed_roles_change_only_their_declared_fields(family, role):
    baseline = generate_seeded_config(family, seeds=_seeds())
    if role == "forecast_error":
        capability = seed_capabilities(family)["information"][role]
    else:
        capability = seed_capabilities(family)["physical_world"][role]
    allowed = capability["paths"] + capability["metadata_paths"]
    all_differences = set()
    expected_to_vary = (
        (role == "forecast_error" and bool(capability["paths"]))
        or (role == "initial_state" and family in {"rtn", "stn", "supply_chain", "asu", "gasu", "grid_storage", "unit_commitment"})
        or (role == "demand")
        or (role == "prices" and family in {"rtn", "stn", "asu", "gasu"})
        or (role == "parameters" and family in {"rtn", "stn", "gtep"})
    )

    # Multiple alternatives avoid treating a coincidentally equal finite draw
    # as evidence that a consumed random stream is degenerate.
    for seed in (918273, 918274, 918275):
        changed = generate_seeded_config(
            family, seeds=_replace_seed(_seeds(), role, seed)
        )
        assert _shape(changed) == _shape(baseline)
        differences = _diff_paths(baseline, changed)
        all_differences.update(differences)
        assert all(
            any(_path_matches(pattern, path) for pattern in allowed)
            for path in differences
        ), (family, role, differences, allowed)

    if capability["status"] == "unsupported":
        assert not all_differences, (family, role, all_differences)
    if capability["status"] == "degenerate" and not capability["metadata_paths"]:
        assert not all_differences, (family, role, all_differences)
    if role == "forecast_error" and not capability["paths"]:
        assert not all_differences, (family, role, all_differences)
        assert "SeededNativeEnv.reset" in capability["note"]
    if expected_to_vary:
        assert all_differences, (family, role, "expected at least one declared field to vary")


@pytest.mark.parametrize("family", FAMILIES)
def test_initial_state_seed_does_not_change_truth_or_forecast_seed(family):
    baseline = generate_seeded_config(family, seeds=_seeds())
    changed = generate_seeded_config(
        family, seeds=_replace_seed(_seeds(), "initial_state", 918273)
    )
    for role in ("demand", "prices"):
        paths = seed_capabilities(family)["physical_world"][role]["paths"]
        assert [
            _collect(baseline, path) for path in paths
        ] == [_collect(changed, path) for path in paths]
    forecast_capability = seed_capabilities(family)["information"]["forecast_error"]
    for forecast_path in forecast_capability["paths"]:
        assert _collect(baseline, forecast_path) == _collect(changed, forecast_path)
    if not forecast_capability["paths"]:
        assert "SeededNativeEnv.reset" in forecast_capability["note"]


@pytest.mark.parametrize("family", ("gtep", "grid_storage", "unit_commitment"))
def test_forecast_error_seed_is_runtime_only_for_energy_configs(family):
    baseline = generate_seeded_config(family, seeds=_seeds())
    changed = generate_seeded_config(
        family, seeds=_replace_seed(_seeds(), "forecast_error", 918273)
    )
    capability = seed_capabilities(family)["information"]["forecast_error"]
    assert capability["status"] == "consumed"
    assert capability["paths"] == ()
    assert "SeededNativeEnv.reset" in capability["note"]
    assert baseline == changed


@pytest.mark.parametrize("family", ("gtep", "grid_storage", "unit_commitment"))
def test_demand_seed_keeps_parameter_and_initial_condition_fields_fixed(family):
    baseline = generate_seeded_config(family, seeds=_seeds())
    changed = generate_seeded_config(
        family, seeds=_replace_seed(_seeds(), "demand", 918273)
    )
    frozen_paths = {
        "gtep": ("env_init_cfgs.maxgen", "env_init_cfgs.tlcap"),
        "grid_storage": ("env_init_cfgs.dmax_global",),
        "unit_commitment": ("common.p0", "common.p0_prev"),
    }[family]
    for path in frozen_paths:
        assert _collect(baseline, path) == _collect(changed, path)


@pytest.mark.parametrize("family", FAMILIES)
def test_unbiased_forecast_configuration_uses_shared_keyword_names(family):
    options = {
        "forecast_mode": "unbiased",
        "forecast_noise_std": 0.25,
        "forecast_bias": 0.03,
    }
    config = generate_seeded_config(family, seeds=_seeds(), **options)
    if family in ("rtn", "stn"):
        forecast = config["forecast"]
    elif family == "supply_chain":
        forecast = config["env_init_cfgs"]["demand_parameters"]
    elif family in ("asu", "gasu"):
        forecast = config["benchmark"]["forecast"]
    elif family == "blending":
        forecast = config["env_init_cfgs"]["benchmark"]["forecast"]
    elif family in ("gtep", "grid_storage"):
        forecast = config["env_init_cfgs"]
    else:
        forecast = config["common"]

    mode_key = "mode" if family in ("rtn", "stn", "asu", "gasu", "blending") else "forecast_mode"
    assert forecast[mode_key] == "unbiased"
    noise_key = "noise_std" if family in ("rtn", "stn", "asu", "gasu", "blending") else "forecast_noise_std"
    bias_key = "bias" if family in ("rtn", "stn", "asu", "gasu", "blending") else "forecast_bias"
    assert forecast[noise_key] == 0.25
    assert forecast[bias_key] == 0.03


@pytest.mark.parametrize("family", FAMILIES)
def test_forecast_mode_does_not_change_stored_physical_series(family):
    deterministic = generate_seeded_config(family, seeds=_seeds())
    unbiased = generate_seeded_config(
        family, seeds=_seeds(), forecast_mode="unbiased"
    )
    for role in ("initial_state", "demand", "prices"):
        paths = seed_capabilities(family)["physical_world"][role]["paths"]
        assert [
            _collect(deterministic, path) for path in paths
        ] == [_collect(unbiased, path) for path in paths]


@pytest.mark.parametrize("family", FAMILIES)
def test_explicit_forecast_options_override_a_base_config(family):
    base = generate_seeded_config(family, seeds=_seeds())
    configured = generate_seeded_config(
        family,
        seeds=_seeds(),
        base_config=base,
        forecast_mode="unbiased",
        forecast_noise_std=0.25,
        forecast_bias=0.03,
    )
    if family in ("rtn", "stn"):
        forecast = configured["forecast"]
        assert forecast["mode"] == "unbiased"
        assert forecast["noise_std"] == 0.25
        assert forecast["bias"] == 0.03
    elif family == "supply_chain":
        forecast = configured["env_init_cfgs"]["demand_parameters"]
        assert forecast["forecast_mode"] == "unbiased"
        assert forecast["forecast_noise_std"] == 0.25
        assert forecast["forecast_bias"] == 0.03
    elif family in ("asu", "gasu"):
        forecast = configured["benchmark"]["forecast"]
        assert forecast["mode"] == "unbiased"
        assert forecast["noise_std"] == 0.25
        assert forecast["bias"] == 0.03
    elif family == "blending":
        forecast = configured["env_init_cfgs"]["benchmark"]["forecast"]
        assert forecast["mode"] == "unbiased"
        assert forecast["noise_std"] == 0.25
        assert forecast["bias"] == 0.03
    elif family in ("gtep", "grid_storage"):
        forecast = configured["env_init_cfgs"]
        assert forecast["forecast_mode"] == "unbiased"
        assert forecast["forecast_noise_std"] == 0.25
        assert forecast["forecast_bias"] == 0.03
    else:
        forecast = configured["common"]
        assert forecast["forecast_mode"] == "unbiased"
        assert forecast["forecast_noise_std"] == 0.25
        assert forecast["forecast_bias"] == 0.03

    for role in ("initial_state", "demand", "prices"):
        paths = seed_capabilities(family)["physical_world"][role]["paths"]
        assert [_collect(base, path) for path in paths] == [
            _collect(configured, path) for path in paths
        ]


@pytest.mark.parametrize("family", FAMILIES)
def test_base_config_preserves_unselected_fields_and_rejects_wrong_structure(family):
    generated = generate_seeded_config(family, seeds=_seeds())
    base = copy.deepcopy(generated)
    if family in ("rtn", "stn"):
        base["penalty_threshold"] = 73.0
        check_path = "penalty_threshold"
    elif family == "supply_chain":
        base["env_init_cfgs"]["penalty_threshold"] = 73.0
        check_path = "env_init_cfgs.penalty_threshold"
    elif family == "asu":
        base["fixed_cost"][0] = 73.0
        check_path = "fixed_cost.*"
    elif family == "gasu":
        base["compressors"][0]["capacity"] = 73.0
        check_path = "compressors.*.capacity"
    elif family == "blending":
        base["env_init_cfgs"]["MAXFLOW"] = 73.0
        check_path = "env_init_cfgs.MAXFLOW"
    elif family == "gtep":
        base["env_init_cfgs"]["gencap"]["i1"] = 73.0
        check_path = "env_init_cfgs.gencap.i1"
    elif family == "grid_storage":
        base["env_init_cfgs"]["GeneratorUpperLimit"]["1"] = 73.0
        check_path = "env_init_cfgs.GeneratorUpperLimit.1"
    else:
        base["common"]["C_LS"] = 73.0
        check_path = "common.C_LS"

    composed = generate_seeded_config(family, seeds=_seeds(), base_config=base)
    assert _collect(composed, check_path)[0][1] == 73.0

    incompatible = copy.deepcopy(generated)
    if family in ("rtn", "stn"):
        incompatible["tasks"].pop(next(iter(incompatible["tasks"])))
    elif family == "supply_chain":
        incompatible["env_init_cfgs"]["j_in"].pop(
            next(iter(incompatible["env_init_cfgs"]["j_in"]))
        )
    else:
        incompatible["unexpected_structural_field"] = []
    with pytest.raises(ValueError, match="base_config is incompatible"):
        generate_seeded_config(family, seeds=_seeds(), base_config=incompatible)


@pytest.mark.parametrize("family", ("rtn", "stn", "gtep"))
def test_parameter_seed_overrides_only_its_declared_fields_on_a_base_config(family):
    baseline = generate_seeded_config(family, seeds=_seeds())
    base = copy.deepcopy(baseline)
    if family in ("rtn", "stn"):
        task = next(iter(base["tasks"].values()))
        if family == "stn" and isinstance(task["Vmax"], dict):
            equipment = next(iter(task["Vmax"]))
            task["Vmax"][equipment] = -999.0
        else:
            task["Vmax"] = -999.0
    elif family == "gtep":
        base["env_init_cfgs"]["maxgen"]["i1"]["r1"] = 999
    composed = generate_seeded_config(family, seeds=_seeds(), base_config=base)
    paths = seed_capabilities(family)["physical_world"]["parameters"]["paths"]
    for path in paths:
        assert _collect(composed, path) == _collect(baseline, path)


def test_unit_commitment_initial_state_seed_owns_initial_dispatch_on_base_config():
    baseline = generate_seeded_config("unit_commitment", seeds=_seeds())
    base = copy.deepcopy(baseline)
    base["common"]["p0"] = [999.0 for _ in base["common"]["p0"]]
    base["common"]["p0_prev"] = [999.0 for _ in base["common"]["p0_prev"]]

    composed = generate_seeded_config(
        "unit_commitment", seeds=_seeds(), base_config=base
    )
    initial_paths = seed_capabilities("unit_commitment")["physical_world"][
        "initial_state"
    ]["paths"]
    for path in initial_paths:
        assert _collect(composed, path) == _collect(baseline, path)


@pytest.mark.parametrize("family", FAMILIES)
def test_capability_metadata_names_every_role_and_status(family):
    capabilities = seed_capabilities(family)
    assert set(capabilities) == {"physical_world", "information"}
    assert set(capabilities["physical_world"]) == {
        "initial_state",
        "demand",
        "prices",
        "parameters",
    }
    assert set(capabilities["information"]) == {"forecast_error"}
    for roles in capabilities.values():
        for capability in roles.values():
            assert capability["status"] in {"consumed", "unsupported", "degenerate"}
            assert "note" in capability


def test_world_manifests_have_versioned_seed_defaults_and_axes():
    for family in FAMILIES:
        path = ROOT / "environments" / "seed_configs" / f"{family}.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["schema_version"] == 1
        assert manifest["family"] == family
        world = manifest["physical_world"]
        assert world["initial_state"] == {
            "seed": 11,
            "vary_by": ["split", "episode"],
        }
        assert world["demand"] == {"seed": 100, "vary_by": ["split", "episode"]}
        assert world["prices"] == {"seed": 200, "vary_by": ["split", "episode"]}
        assert world["parameters"] == {
            "seed": 0,
            "vary_by": [],
        }


@pytest.mark.parametrize("invalid", (True, 1.0, -1, 2**31))
def test_seed_values_must_be_nonnegative_31_bit_integers(invalid):
    seeds = _replace_seed(_seeds(), "demand", invalid)
    with pytest.raises(ValueError, match=r"integer in \[0, 2147483647\]"):
        generate_seeded_config("rtn", seeds=seeds)


def test_missing_seed_role_and_unknown_family_fail_clearly():
    missing = _seeds()
    del missing["information"]["forecast_error"]
    with pytest.raises(ValueError, match="information.forecast_error"):
        generate_seeded_config("rtn", seeds=missing)
    with pytest.raises(ValueError, match="unknown family"):
        generate_seeded_config("not-a-family", seeds=_seeds())


@pytest.mark.parametrize("family", ("rtn", "stn"))
def test_network_seed_composition_keeps_optional_product_disposal_rate(family):
    baseline = generate_seeded_config(family, seeds=_seeds())
    product = next(iter(baseline["products"]))
    baseline["products"][product]["disposal_cost"] = 0.25

    seeded = generate_seeded_config(
        family, seeds=_replace_seed(_seeds(), "demand", 1234), base_config=baseline,
    )

    assert seeded["products"][product]["disposal_cost"] == 0.25
    assert seeded["demand"] != baseline["demand"]
