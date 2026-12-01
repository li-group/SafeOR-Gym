"""Catalog and contract checks for solver-free diagnostic scenarios."""

from __future__ import annotations

import json

import pytest

import diagnostic_scenarios as catalog


def test_catalog_covers_all_nine_families_with_three_cases_each():
    cases = catalog.discover_catalog()
    by_family = {family: [] for family in catalog.FAMILIES}
    for case in cases:
        by_family[case.family].append(case)
    assert set(by_family) == set(catalog.FAMILIES)
    assert all(len(by_family[family]) >= 3 for family in catalog.FAMILIES), {
        family: len(items) for family, items in by_family.items()
    }
    assert len({case.key for case in cases}) == len(cases)
    for case in cases:
        metadata = case.expected_document
        assert case.scenario
        assert not ({"family", "name", "horizon", "actions"} & set(case.scenario))
        assert metadata.get("reset_seed") == case.reset_seed
        assert "seed" not in metadata
        assert "initialstate" not in metadata
        for field in ("initial_state_checks", "initial_attribute_checks"):
            assert field not in metadata or isinstance(metadata[field], list)
        if isinstance(metadata.get("initial_state"), dict):
            assert not ({"state_checks", "attribute_checks"} & set(metadata["initial_state"]))
        for step in case.expected_steps:
            assert "reward" in step and "cost" in step
        if case.counterexample:
            assert len(case.counterexample["actions"]) == catalog.HORIZON
            assert len(case.counterexample["expected_steps"]) == catalog.HORIZON
            assert all(
                "reward" in step and "cost" in step
                for step in case.counterexample["expected_steps"]
            )


def test_family_filter_normalization_accepts_hyphen_and_case():
    assert catalog.normalize_family(" Unit-Commitment ") == "unit_commitment"
    assert catalog.normalize_family("GRID STORAGE") == "grid_storage"
    with pytest.raises(catalog.ScenarioCatalogError, match="unknown family"):
        catalog.normalize_family("not-a-world")


def test_mapping_keys_coerce_but_array_indices_remain_integers():
    assert catalog.resolve_path({1: [2.5]}, ["1", 0]) == 2.5
    assert catalog.resolve_path({"1": [2.5]}, [1, 0]) == 2.5
    with pytest.raises(TypeError, match="must be an integer"):
        catalog.resolve_path([[1]], ["0"])
    assert catalog.resolve_path({("g", "a"): 3}, [["g", "a"]]) == 3
    with pytest.raises(TypeError, match="must be an integer"):
        catalog.resolve_path([[1]], [[0]])


def test_attribute_check_path_starts_at_environment_attribute():
    class ExampleEnvironment:
        inventory = {(1, 0): [4.0]}

    results = catalog._evaluate_checks(
        [{"path": ["inventory", [1, 0], 0], "value": 4}],
        root=None,
        environment=ExampleEnvironment(),
        attribute=True,
    )
    assert results == [
        {
            "path": ["inventory", [1, 0], 0],
            "expected": 4,
            "actual": 4.0,
            "passed": True,
            "attribute": "inventory",
        }
    ]


def test_comparison_is_per_case_and_reports_numeric_differences():
    old = {"cases": [{"family": "asu", "name": "idle", "reward": 0.0}]}
    new = {"cases": [{"family": "asu", "name": "idle", "reward": 2.0e-5}]}
    comparison = catalog.compare_run(new, old)
    assert comparison["fixture_expectations_modified"] is False
    assert comparison["cases"][0]["status"] == "changed"
    assert comparison["cases"][0]["differences"][0]["path"] == "reward"


def test_run_cli_has_explicit_quiet_and_dependency_stub_options():
    args = catalog._build_parser().parse_args(
        ["run", "--quiet", "--test-dependency-stubs"]
    )
    assert args.quiet is True
    assert args.test_dependency_stubs is True


def test_compact_trace_lines_are_jsonl_and_quiet_is_silent(capsys):
    catalog._print_trace_line({"event": "initial_state", "state_index": 0}, quiet=False)
    assert capsys.readouterr().out == '{"event":"initial_state","state_index":0}\n'

    catalog._print_trace_line({"event": "transition"}, quiet=True)
    assert capsys.readouterr().out == ""


def test_counterexample_uses_a_fresh_same_config_instance(monkeypatch):
    case = next(
        case
        for case in catalog.discover_catalog()
        if case.family == "rtn" and case.name == "implicit_reactant_purchase_tau2"
    )
    instances = []
    factory_calls = []
    sequence_calls = []

    class FakeEnvironment:
        def __init__(self):
            self.reset_seeds = []
            self.close_calls = 0

        def reset(self, *, seed):
            self.reset_seeds.append(seed)

        def close(self):
            self.close_calls += 1

    def create_environment(requested_case, config_path):
        assert requested_case is case
        assert config_path == case.source_path
        factory_calls.append((requested_case, config_path))
        if instances:
            assert instances[0].close_calls == 1
        environment = FakeEnvironment()
        instances.append(environment)
        return environment, {"directory": "test", "class_name": "FakeEnvironment"}

    def run_sequence(environment, requested_case, *, label, expected_steps, **kwargs):
        environment.reset(seed=requested_case.reset_seed)
        sequence_calls.append((environment, label))
        return {
            "failures": [],
            "states": [{"state_index": 0}],
            "transitions": [],
            "total_reward": sum(step["reward"] for step in expected_steps),
            "total_raw_cost": sum(step["cost"] for step in expected_steps),
            "total_effective_cost": sum(step["cost"] for step in expected_steps),
        }

    monkeypatch.setattr(catalog, "_create_environment", create_environment)
    monkeypatch.setattr(catalog, "_run_sequence", run_sequence)

    record = catalog.run_case(case, quiet=True)

    assert record["passed"] is True
    assert len(factory_calls) == 2
    assert factory_calls[0] == factory_calls[1]
    assert instances[0] is not instances[1]
    assert [environment for environment, _label in sequence_calls] == instances
    assert [label for _environment, label in sequence_calls] == [
        "reference",
        "counterexample",
    ]
    assert [environment.reset_seeds for environment in instances] == [
        [case.reset_seed],
        [case.reset_seed],
    ]
    assert [environment.close_calls for environment in instances] == [1, 1]


def test_discovery_rejects_unknown_files_and_unpaired_scenarios(tmp_path):
    for family in catalog.FAMILIES:
        (tmp_path / family).mkdir()
    (tmp_path / "unexpected.txt").write_text("not a fixture", encoding="utf-8")
    with pytest.raises(catalog.ScenarioCatalogError, match="unexpected item"):
        catalog.discover_catalog(tmp_path)


def test_discovery_rejects_unpaired_json(tmp_path):
    for family in catalog.FAMILIES:
        (tmp_path / family).mkdir()
    (tmp_path / "asu" / "orphan.json").write_text(
        json.dumps({"env_init_cfgs": {"T": 3}}), encoding="utf-8"
    )
    with pytest.raises(catalog.ScenarioCatalogError, match="missing expected sidecars"):
        catalog.discover_catalog(tmp_path)


def test_optimal_claim_requires_explicit_scope(tmp_path):
    for family in catalog.FAMILIES:
        (tmp_path / family).mkdir()
    native_config = {"env_init_cfgs": {"T": 3}}
    expected = {
        "family": "asu",
        "name": "candidate",
        "horizon": 3,
        "claim": "optimal",
        "rationale": "A test-only rationale.",
        "actions": [[0], [0], [0]],
        "analytical_total_reward": 0,
        "expected": [{"reward": 0, "cost": 0}] * 3,
    }
    (tmp_path / "asu" / "candidate.json").write_text(
        json.dumps(native_config), encoding="utf-8"
    )
    (tmp_path / "asu" / "candidate.expected.json").write_text(
        json.dumps(expected), encoding="utf-8"
    )
    with pytest.raises(catalog.ScenarioValidationError, match="optimality_scope"):
        catalog.discover_catalog(tmp_path)
