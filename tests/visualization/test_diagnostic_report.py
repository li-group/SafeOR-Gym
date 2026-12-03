from __future__ import annotations

import copy

import pytest

from visualization import build_diagnostic_report as report


FAMILY_COUNTS = {
    "asu": 3,
    "gtep": 3,
    "grid_storage": 3,
    "gasu": 3,
    "supply_chain": 3,
    "blending": 3,
    "rtn": 4,
    "stn": 4,
    "unit_commitment": 3,
}


def _sequence() -> dict:
    states = [
        {
            "state_index": index,
            "native_time": {"value": index, "source": "test"},
            "audit_state": {"inventory": [float(index)]},
            "selected_attributes": {},
        }
        for index in range(4)
    ]
    transitions = [
        {
            "decision_index": index,
            "state_index_before": index,
            "state_index_after": index + 1,
            "action": [0.0],
            "reward": 1.0,
            "raw_cost": 0.0,
        }
        for index in range(3)
    ]
    return {
        "passed": True,
        "actions": [[0.0], [0.0], [0.0]],
        "states": states,
        "transitions": transitions,
        "total_reward": 3.0,
        "total_raw_cost": 0.0,
    }


def _expected_steps() -> list[dict]:
    return [{"reward": 1.0, "cost": 0.0} for _ in range(3)]


def _run_document() -> dict:
    cases = []
    for family, count in FAMILY_COUNTS.items():
        for index in range(count):
            cases.append(
                {
                    "family": family,
                    "name": f"case_{index}",
                    "passed": True,
                    "claim": "reference",
                    "optimality_scope": "reference_only",
                    "rationale": "Fixture rationale.",
                    "source_paths": {
                        "native_config": "tests/fixtures/case.json",
                        "expected": "tests/fixtures/case.expected.json",
                    },
                    "native_config_sha256": "a" * 64,
                    "expected_sha256": "b" * 64,
                    "expected_steps": _expected_steps(),
                    "reference": _sequence(),
                    "counterexample": {
                        "rationale": "Perturbation rationale.",
                        "expected_steps": _expected_steps(),
                        "run": _sequence(),
                    },
                }
            )
    return {
        "schema_version": 1,
        "horizon": 3,
        "check_tolerance": 1e-5,
        "cases": cases,
    }


def test_validates_full_catalog_and_nested_counterexample_replays() -> None:
    summary = report._validate_run_document(_run_document())

    assert summary["cases"] == 29
    assert summary["episodes"] == 58
    assert summary["transitions"] == 174
    assert summary["states"] == 232
    assert summary["metric_comparisons"] == 348
    assert summary["max_reward_deviation"] == 0.0
    assert summary["max_cost_deviation"] == 0.0


def test_rejects_a_counterexample_without_its_nested_actual_run() -> None:
    document = _run_document()
    document["cases"][0]["counterexample"].pop("run")

    with pytest.raises(report.DiagnosticReportError, match="lacks nested run"):
        report._validate_run_document(document)


def test_report_accepts_additional_diagnostic_cases_without_losing_baseline_families() -> None:
    document = _run_document()
    extra = copy.deepcopy(document["cases"][0])
    extra["name"] = "additional_purchase_case"
    document["cases"].append(extra)
    assert report._validate_run_document(document)["cases"] == 30


def test_rejects_metric_deviation_outside_the_declared_tolerance() -> None:
    document = _run_document()
    document["cases"][0]["reference"]["transitions"][1]["reward"] = 1.001

    with pytest.raises(report.DiagnosticReportError, match="differs by"):
        report._validate_run_document(document)


def test_latex_escaping_covers_reserved_characters() -> None:
    assert report._tex_escape(r"a_b&50%$#{}~^") == (
        r"a\_b\&50\%\$\#\{\}\textasciitilde{}\textasciicircum{}"
    )


def test_latex_report_uses_compact_metric_table_wrapped_paths_and_portrait_figures() -> None:
    document = _run_document()
    summary = report._validate_run_document(document)
    assets = {
        (case["family"], case["name"]): {
            "sources": {
                "native_config": f"evidence/native_configs/{case['family']}/native_config.json",
                "expected": f"evidence/expected_sidecars/{case['family']}/case.expected.json",
            },
            "figures": {
                "state_actions": "figures/state_actions.png",
                "metrics": "figures/reward_cost.png",
            },
        }
        for case in document["cases"]
    }

    tex = report._report_tex(document, summary, assets, junit_info=None)

    assert r"\documentclass[17pt,a4paper]{extarticle}" in tex
    assert r"\usepackage{url}" in tex
    assert r"\begin{tabularx}{\linewidth}{@{}l X r r@{}}" in tex
    assert r"Sequence & Metric & Expected & Replayed" in tex
    assert r"\path{evidence/native_configs/asu/native_config.json}" in tex
    assert r"\includegraphics[width=\textwidth,height=.74\textheight,keepaspectratio]" in tex
    assert "Case 1: Asu / case 0" in tex
    assert "Case 1: Asu / case_0" not in tex
    assert "Cost-threshold periods" in tex


def test_plot_renderers_use_fixed_width_and_separate_wrapped_legends(tmp_path, monkeypatch) -> None:
    from matplotlib.figure import Figure

    saved = []

    def capture_savefig(figure, _path, *args, **kwargs):
        saved.append((figure, kwargs))

    monkeypatch.setattr(Figure, "savefig", capture_savefig)
    run = _sequence()
    run["states"] = [
        {
            "state_index": index,
            "audit_state": {"soc": [1.0]},
            "selected_attributes": {"E": [4.0]},
        }
        for index in range(4)
    ]
    sequences = [("Ref", _expected_steps(), run), ("Alt", _expected_steps(), run)]

    report._render_state_actions(
        "grid_storage", "case_name", [(tag, run) for tag, _expected, run in sequences],
        {}, tmp_path / "state.png",
    )
    report._render_metrics("grid_storage", "case_name", sequences, tmp_path / "metrics.png")

    assert len(saved) == 2
    for figure, kwargs in saved:
        assert figure._suptitle is None
        assert figure.get_size_inches()[0] == pytest.approx(7.8)
        assert "bbox_inches" not in kwargs
        legend_axes = [axis for axis in figure.axes if not axis.axison]
        assert len(legend_axes) == 2
        for axis in legend_axes:
            legend = axis.get_legend()
            assert legend is not None
            assert legend._ncols <= 2


def test_unit_commitment_uses_outgoing_dispatch_and_incoming_demand() -> None:
    states = [
        {
            "state_index": index,
            "audit_state": {
                "p": [dispatch],
                "D_forecast": [[demand], [99.0]],
            },
        }
        for index, (dispatch, demand) in enumerate(
            ((0.0, 2.0), (2.0, 2.0), (2.0, 0.0), (0.0, 99.0))
        )
    ]
    run = {
        "states": states,
        "transitions": [
            {
                "decision_index": index,
                "state_index_before": index,
                "state_index_after": index + 1,
            }
            for index in range(3)
        ],
    }

    x_values, groups = report._unit_commitment_groups(run)
    series = groups["Dispatch and served demand"]

    assert x_values == [0.0, 1.0, 2.0]
    assert series["p[0]"] == [2.0, 2.0, 0.0]
    assert series["demand from incoming D_forecast[0]"] == [2.0, 2.0, 0.0]


def test_grid_energy_and_soc_keep_distinct_units_and_terminal_state_index() -> None:
    states = [
        {
            "state_index": index,
            "native_time": {"value": min(index + 1, 3)},
            "audit_state": {"soc": {"1": 1.0}},
            "selected_attributes": {"E": [4.0]},
        }
        for index in range(4)
    ]

    x_values, groups, x_label = report._family_groups(
        "grid_storage", {"states": states}, {}
    )

    assert x_values == [0.0, 1.0, 2.0, 3.0]
    assert x_label == "Recorded state index"
    assert groups["Energy E (native units)"]["E[0]"] == [4.0] * 4
    assert groups["SOC (fraction)"]["SOC[1]"] == [1.0] * 4


def test_rtn_inventory_labels_follow_the_expected_sidecar_resource_order() -> None:
    states = [
        {
            "state_index": index,
            "selected_attributes": {"inventory": values},
        }
        for index, values in enumerate(
            ([1.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0])
        )
    ]

    _x_values, groups, _x_label = report._family_groups(
        "rtn",
        {"states": states},
        {"initial_state": {"resource_order": ["feedstock", "product", "equipment"]}},
    )
    inventory = groups["Native inventory by resource"]

    assert inventory["I:feedstock"] == [1.0, 0.0, 0.0, 0.0]
    assert inventory["I:product"] == [0.0, 0.0, 1.0, 0.0]
    assert inventory["I:equipment"] == [1.0, 0.0, 1.0, 1.0]


def test_rejects_nonempty_report_directory_without_changing_existing_file(tmp_path) -> None:
    output = tmp_path / "report"
    output.mkdir()
    sentinel = output / "report.tex"
    sentinel.write_text("keep this evidence", encoding="utf-8")

    with pytest.raises(report.DiagnosticReportError, match="not empty"):
        report._check_output_targets(output, tmp_path / "run.json", create_zip=False)

    assert sentinel.read_text(encoding="utf-8") == "keep this evidence"


def test_rejects_preexisting_zip_without_changing_it(tmp_path) -> None:
    output = tmp_path / "report"
    existing_zip = tmp_path / "report.zip"
    existing_zip.write_bytes(b"prior archive")

    with pytest.raises(report.DiagnosticReportError, match="ZIP already exists"):
        report._check_output_targets(output, tmp_path / "run.json", create_zip=True)

    assert existing_zip.read_bytes() == b"prior archive"
