#!/usr/bin/env python
"""Build a portable LaTeX report from a complete diagnostic-scenario run."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "output/diagnostic_scenario_runs/report_run_2026-10-07.json"
DEFAULT_OUTPUT = ROOT / "output/latex/diagnostic_scenarios_report_2026-10-07"
DATE = "2026-10-07"
HORIZON = 3
COST_THRESHOLD = 1e-5
FAMILY_COUNTS = {
    "asu": 3, "gtep": 3, "grid_storage": 3, "gasu": 3, "supply_chain": 3,
    "blending": 3, "rtn": 4, "stn": 4, "unit_commitment": 3,
}
_ESCAPES = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
    "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
    "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    "×": r"\(\times\)", "²": r"\textsuperscript{2}", "–": "--", "—": "---",
}
_SCOPE = {
    "unconstrained_reward": "unconstrained reward for the stated instance",
    "zero_safety_cost": "schedules with zero safety cost",
    "reference_only": "reference trajectory only; no optimality claim",
}


class DiagnosticReportError(ValueError):
    """Evidence is incomplete, inconsistent, or outside the report contract."""


def _tex_escape(value: Any) -> str:
    return "".join(_ESCAPES.get(ch, ch) for ch in str(value))


def _tex_code(value: Any) -> str:
    return rf"\texttt{{{_tex_escape(value)}}}"


def _tex_path(value: Any) -> str:
    """Typeset a bundled, repository-derived path with URL line breaking."""
    return rf"\path{{{value}}}"


def _number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DiagnosticReportError(f"{where} must be a finite number")
    value = float(value)
    if not math.isfinite(value):
        raise DiagnosticReportError(f"{where} must be a finite number")
    return value


def _fmt(value: Any) -> str:
    value = float(value)
    return "0" if value == 0 else f"{value:.9g}"


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DiagnosticReportError(f"Cannot read {label} {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise DiagnosticReportError(f"{label} must be a JSON object")
    return value


def _sequences(case: Mapping[str, Any]) -> list[tuple[str, list[Any], Mapping[str, Any]]]:
    ref = case.get("reference")
    counter = case.get("counterexample")
    if not isinstance(ref, Mapping) or not isinstance(counter, Mapping):
        raise DiagnosticReportError(f"{case.get('family')}/{case.get('name')} lacks a sequence")
    alt = counter.get("run")
    if not isinstance(alt, Mapping):
        raise DiagnosticReportError(
            f"{case.get('family')}/{case.get('name')} counterexample lacks nested run"
        )
    for label, item in (("reference", case), ("counterexample", counter)):
        if not isinstance(item.get("expected_steps"), list):
            raise DiagnosticReportError(f"{case.get('family')}/{case.get('name')} lacks {label} expectations")
    return [
        ("Ref", case["expected_steps"], ref),
        ("Alt", counter["expected_steps"], alt),
    ]


def _validate_run_document(doc: Mapping[str, Any]) -> dict[str, Any]:
    if doc.get("schema_version") != 1 or doc.get("horizon") != HORIZON:
        raise DiagnosticReportError("Expected diagnostic run schema 1 with horizon 3")
    cases = doc.get("cases")
    expected_count = sum(FAMILY_COUNTS.values())
    if not isinstance(cases, list) or len(cases) < expected_count:
        raise DiagnosticReportError(f"Expected at least {expected_count} baseline cases")
    tol = _number(doc.get("check_tolerance"), "check_tolerance")
    if tol <= 0:
        raise DiagnosticReportError("check_tolerance must be positive")

    counts: Counter[str] = Counter()
    keys: set[tuple[str, str]] = set()
    max_reward = max_cost = 0.0
    sequences = transitions = states = comparisons = 0
    for case in cases:
        if not isinstance(case, Mapping):
            raise DiagnosticReportError("Case records must be objects")
        family, name = case.get("family"), case.get("name")
        if not isinstance(family, str) or family not in FAMILY_COUNTS or not isinstance(name, str):
            raise DiagnosticReportError(f"Invalid case identity {family!r}/{name!r}")
        key = (family, name)
        if key in keys:
            raise DiagnosticReportError(f"Duplicate case {family}/{name}")
        keys.add(key)
        counts[family] += 1
        if case.get("passed") is not True or not str(case.get("rationale", "")).strip():
            raise DiagnosticReportError(f"{family}/{name} reference record did not pass")
        counter = case.get("counterexample")
        if not isinstance(counter, Mapping) or not str(counter.get("rationale", "")).strip():
            raise DiagnosticReportError(f"{family}/{name} lacks counterexample rationale")
        if case.get("optimality_scope") not in _SCOPE:
            raise DiagnosticReportError(f"{family}/{name} has unknown optimality scope")
        paths = case.get("source_paths")
        if not isinstance(paths, Mapping) or not all(paths.get(k) for k in ("native_config", "expected")):
            raise DiagnosticReportError(f"{family}/{name} lacks config and sidecar paths")
        for field in ("native_config_sha256", "expected_sha256"):
            if not isinstance(case.get(field), str) or not re.fullmatch(r"[a-fA-F0-9]{64}", case[field]):
                raise DiagnosticReportError(f"{family}/{name} has invalid {field}")

        for label, expected, run in _sequences(case):
            if run.get("passed") is not True:
                raise DiagnosticReportError(f"{family}/{name} {label} replay did not pass")
            ss, ts, actions = run.get("states"), run.get("transitions"), run.get("actions")
            if not isinstance(ss, list) or len(ss) != HORIZON + 1:
                raise DiagnosticReportError(f"{family}/{name} {label} needs four states")
            if not isinstance(ts, list) or len(ts) != HORIZON or len(expected) != HORIZON:
                raise DiagnosticReportError(f"{family}/{name} {label} needs three checked transitions")
            if not isinstance(actions, list) or len(actions) != HORIZON:
                raise DiagnosticReportError(f"{family}/{name} {label} needs three actions")
            if any(not isinstance(s, Mapping) or s.get("state_index") != i for i, s in enumerate(ss)):
                raise DiagnosticReportError(f"{family}/{name} {label} state indices must be 0..3")
            for i, (want, got) in enumerate(zip(expected, ts)):
                if not isinstance(want, Mapping) or not isinstance(got, Mapping):
                    raise DiagnosticReportError(f"{family}/{name} {label} step {i} is malformed")
                if (got.get("decision_index"), got.get("state_index_before"), got.get("state_index_after")) != (i, i, i + 1):
                    raise DiagnosticReportError(f"{family}/{name} {label} step {i} timing is inconsistent")
                action, declared = got.get("action"), actions[i]
                if not isinstance(action, list) or not action or not isinstance(declared, list) or len(action) != len(declared):
                    raise DiagnosticReportError(f"{family}/{name} {label} action {i} is malformed")
                for a, b in zip(action, declared):
                    if abs(_number(a, "replay action") - _number(b, "recorded action")) > tol:
                        raise DiagnosticReportError(f"{family}/{name} {label} action vectors disagree")
                for metric, actual_key in (("reward", "reward"), ("cost", "raw_cost")):
                    delta = abs(
                        _number(got.get(actual_key), f"{family}/{name} actual {actual_key}")
                        - _number(want.get(metric), f"{family}/{name} expected {metric}")
                    )
                    if delta > tol:
                        raise DiagnosticReportError(
                            f"{family}/{name} {label} {metric} differs by {delta:g} (tolerance {tol:g})"
                        )
                    if metric == "reward":
                        max_reward = max(max_reward, delta)
                    else:
                        max_cost = max(max_cost, delta)
                    comparisons += 1
            sequences += 1
            transitions += len(ts)
            states += len(ss)
    if any(counts[family] < minimum for family, minimum in FAMILY_COUNTS.items()):
        raise DiagnosticReportError(f"Expected baseline family counts >= {FAMILY_COUNTS}; found {dict(counts)}")
    return {
        "cases": len(cases), "episodes": sequences, "transitions": transitions,
        "states": states, "metric_comparisons": comparisons,
        "max_reward_deviation": max_reward, "max_cost_deviation": max_cost,
        "tolerance": tol,
    }


def _leaves(value: Any, path: str = "") -> list[tuple[str, float]]:
    if isinstance(value, Mapping):
        return [
            leaf
            for key in sorted(value, key=str)
            for leaf in _leaves(value[key], f"{path}[{key}]")
        ]
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [leaf for i, item in enumerate(value) for leaf in _leaves(item, f"{path}[{i}]")]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return []
    return [(path or "value", float(value))]


def _add(groups: dict[str, dict[str, list[float]]], group: str, label: str, value: Any, i: int, n: int) -> None:
    for suffix, number in _leaves(value):
        name = label if suffix == "value" else label + suffix
        groups.setdefault(group, {}).setdefault(name, [math.nan] * n)[i] = number


def _unit_commitment_groups(run: Mapping[str, Any]) -> tuple[list[float], dict[str, dict[str, list[float]]]]:
    states, transitions = run["states"], run["transitions"]
    series: dict[str, list[float]] = {}
    x = []
    for tr in transitions:
        t = int(tr["decision_index"])
        before, after = states[int(tr["state_index_before"])], states[int(tr["state_index_after"])]
        a0, a1 = before.get("audit_state"), after.get("audit_state")
        if not isinstance(a0, Mapping) or not isinstance(a1, Mapping):
            raise DiagnosticReportError("Unit Commitment requires named audit_state fields")
        forecast = a0.get("D_forecast")
        if not isinstance(forecast, list) or not forecast or not _leaves(forecast[0]):
            raise DiagnosticReportError("Unit Commitment incoming state lacks D_forecast[0]")
        dispatch = a1.get("p")
        if dispatch is None:
            attrs = after.get("selected_attributes")
            dispatch = attrs.get("p") if isinstance(attrs, Mapping) else None
        p_values = _leaves(dispatch)
        if not p_values:
            raise DiagnosticReportError("Unit Commitment outgoing state lacks dispatch p")
        x.append(float(t))
        for label, value in p_values:
            series.setdefault(f"p{label}", [math.nan] * len(transitions))[t] = value
        series.setdefault("demand from incoming D_forecast[0]", [math.nan] * len(transitions))[t] = sum(
            value for _label, value in _leaves(forecast[0])
        )
    return x, {"Dispatch and served demand": series}


def _family_groups(
    family: str, run: Mapping[str, Any], sidecar: Mapping[str, Any]
) -> tuple[list[float], dict[str, dict[str, list[float]]], str]:
    if family == "unit_commitment":
        x, groups = _unit_commitment_groups(run)
        return x, groups, "Served period t"
    states = run["states"]
    x = [float(s["state_index"]) for s in states]
    groups: dict[str, dict[str, list[float]]] = {}
    n = len(states)
    fields = {
        "asu": (("IV", "IV"),),
        "gtep": (("N_g", "num_gen"), ("N_line", "num_tl")),
        "gasu": (("TLCM", "TLCM"), ("TSLM", "TSLM"), ("CDM", "CDM")),
        "supply_chain": (
            ("on_hand", "on_hand_inventory"), ("pipeline", "pipeline_inventory"),
            ("backlog", "backlog"), ("sales", "sales"),
        ),
        "blending": (
            ("source", "sources"), ("blender", "blenders"),
            ("demand", "demands"), ("quality", "properties"),
        ),
    }
    if family in {"rtn", "stn"}:
        initial = sidecar.get("initial_state")
        order = initial.get("resource_order") if isinstance(initial, Mapping) else None
        if not isinstance(order, list) or not order:
            raise DiagnosticReportError(f"{family.upper()} sidecar lacks resource_order")
        group = "Native inventory by resource"
        for i, state in enumerate(states):
            attrs = state.get("selected_attributes")
            inventory = attrs.get("inventory") if isinstance(attrs, Mapping) else None
            if isinstance(inventory, Mapping):
                for resource in order:
                    if resource not in inventory:
                        raise DiagnosticReportError(
                            f"{family.upper()} inventory lacks resource {resource!r}"
                        )
                    _add(groups, group, f"I:{resource}", inventory[resource], i, n)
            elif isinstance(inventory, Sequence) and not isinstance(inventory, (str, bytes)):
                if len(inventory) != len(order):
                    raise DiagnosticReportError(f"{family.upper()} inventory/order length mismatch")
                for j, resource in enumerate(order):
                    _add(groups, group, f"I:{resource}", inventory[j], i, n)
            else:
                raise DiagnosticReportError(f"{family.upper()} selected inventory is missing")
        return x, groups, "Recorded state index"
    if family == "grid_storage":
        for i, state in enumerate(states):
            audit, attrs = state.get("audit_state"), state.get("selected_attributes")
            if isinstance(audit, Mapping):
                _add(groups, "SOC (fraction)", "SOC", audit.get("soc"), i, n)
            if isinstance(attrs, Mapping):
                _add(groups, "Energy E (native units)", "E", attrs.get("E"), i, n)
        return x, groups, "Recorded state index"
    if family not in fields:
        raise DiagnosticReportError(f"No physical-state selector for {family}")
    for i, state in enumerate(states):
        audit = state.get("audit_state")
        if not isinstance(audit, Mapping):
            raise DiagnosticReportError(f"{family} state {i} lacks named audit_state")
        for label, field in fields[family]:
            _add(groups, "Selected physical state", label, audit.get(field), i, n)
    xlabel = "State index (after-arrivals boundary)" if family == "supply_chain" else "Recorded state index"
    return x, groups, xlabel


_FONT = {
    "font.size": 17, "axes.labelsize": 17, "axes.titlesize": 18,
    "xtick.labelsize": 17, "ytick.labelsize": 17, "legend.fontsize": 17,
    "figure.titlesize": 20,
}


def _render_state_actions(
    family: str, name: str, runs: list[tuple[str, Mapping[str, Any]]],
    sidecar: Mapping[str, Any], path: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import numpy as np

    data = [(tag, run, *_family_groups(family, run, sidecar)) for tag, run in runs]
    group_names = list(dict.fromkeys(k for _, _, _, groups, _ in data for k in groups))
    if not group_names:
        raise DiagnosticReportError(f"{family}/{name} has no selected state trajectories")
    if len(group_names) > 2:
        raise DiagnosticReportError(
            f"{family}/{name} has {len(group_names)} state groups; portrait layout supports at most two"
        )
    actions = [
        np.asarray([[ _number(v, "action coordinate") for v in t["action"]]
                    for t in run["transitions"]], dtype=float)
        for _, run in runs
    ]
    if any(a.ndim != 2 or a.shape[0] != HORIZON for a in actions):
        raise DiagnosticReportError(f"{family}/{name} actions must be rectangular")
    color_limit = max(1.0, *(float(np.max(np.abs(a))) for a in actions))
    markers = ("o", "s", "^", "D", "v", "P", "X", "<", ">", "*", "h", "+", "x", "1", "2", "3", "4")
    short_labels = {
        "on_hand_inventory": "stock", "pipeline_inventory": "pipe",
        "on_hand": "stock", "pipeline": "pipe", "sources": "source",
        "blenders": "blend", "demands": "demand", "properties": "quality",
        "num_gen": "gen", "num_tl": "line",
        "demand from incoming D_forecast[0]": "demand",
    }
    legend_specs = {}
    height_ratios = []
    for group in group_names:
        labels = sorted({
            label for _tag, _run, _x, groups, _xlabel in data
            for label in groups.get(group, {})
        })
        if len(labels) > len(markers):
            raise DiagnosticReportError(
                f"{family}/{name} state group {group!r} has too many series for distinct markers"
            )
        marker_by_label = {label: markers[i] for i, label in enumerate(labels)}
        handles = [
            Line2D([], [], color="#2166ac", linestyle="-", label="Ref"),
            Line2D([], [], color="#b2182b", linestyle="--", label="Alt"),
        ]
        for label in labels:
            short = label
            for long, replacement in short_labels.items():
                short = short.replace(long, replacement)
            handles.append(Line2D(
                [], [], color="#444444", linestyle="None",
                marker=marker_by_label[label], label=short,
            ))
        legend_specs[group] = (marker_by_label, handles)
        height_ratios.extend((1.65, 0.30 * math.ceil(len(handles) / 2)))
    height_ratios.extend((1.5, 1.5))
    with plt.rc_context(_FONT):
        fig = plt.figure(figsize=(7.8, sum(height_ratios) + 2.2), constrained_layout=True)
        grid = fig.add_gridspec(
            len(height_ratios), 1, height_ratios=height_ratios,
        )
        for i, group in enumerate(group_names):
            axis = fig.add_subplot(grid[2 * i])
            legend_axis = fig.add_subplot(grid[2 * i + 1])
            legend_axis.set_axis_off()
            marker_by_label, handles = legend_specs[group]
            for tag, _run, x, groups, xlabel in data:
                color = "#2166ac" if tag == "Ref" else "#b2182b"
                style = "-" if tag == "Ref" else "--"
                for label, values in sorted(groups.get(group, {}).items()):
                    axis.plot(x, values, color=color, linestyle=style,
                              marker=marker_by_label[label], linewidth=2, label="_nolegend_")
                axis.set_xlabel(xlabel)
            axis.set_title(group)
            axis.set_ylabel("Value")
            axis.set_xticks(data[0][2])
            axis.grid(True, alpha=.25)
            legend_axis.legend(
                handles=handles, loc="center", ncol=min(2, len(handles)),
                fontsize=15, frameon=False, labelspacing=.25,
                columnspacing=1.0, handletextpad=.5,
            )
        for j, ((tag, _run), matrix) in enumerate(zip(runs, actions)):
            axis = fig.add_subplot(grid[2 * len(group_names) + j])
            axis.imshow(matrix, aspect="auto", cmap="coolwarm", vmin=-color_limit, vmax=color_limit)
            axis.set_title(f"{tag} supplied actions")
            axis.set_xlabel("Action coordinate")
            axis.set_ylabel("Decision period t")
            axis.set_xticks(range(matrix.shape[1]))
            axis.set_xticklabels([f"a[{i}]" for i in range(matrix.shape[1])])
            axis.set_yticks(range(HORIZON), [f"t={i}" for i in range(HORIZON)])
            for row in range(matrix.shape[0]):
                for col in range(matrix.shape[1]):
                    axis.text(col, row, f"{matrix[row, col]:.3g}",
                              ha="center", va="center", fontsize=17, color="black")
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=180)
        plt.close(fig)


def _render_metrics(
    family: str, name: str,
    sequences: list[tuple[str, list[Any], Mapping[str, Any]]], path: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    with plt.rc_context(_FONT):
        fig = plt.figure(figsize=(7.8, 8.5), constrained_layout=True)
        grid = fig.add_gridspec(4, 1, height_ratios=(2.4, .65, 2.4, .65))
        axes = (fig.add_subplot(grid[0]), fig.add_subplot(grid[2]))
        legend_axes = (fig.add_subplot(grid[1]), fig.add_subplot(grid[3]))
        for legend_axis in legend_axes:
            legend_axis.set_axis_off()
        for tag, expected, run in sequences:
            x = [int(t["decision_index"]) for t in run["transitions"]]
            color = "#2166ac" if tag == "Ref" else "#b2182b"
            for axis, key, actual_key, title, ylabel in (
                (axes[0], "reward", "reward", "Economic reward", "Reward"),
                (axes[1], "cost", "raw_cost", "Safety cost", "Raw native cost"),
            ):
                axis.plot(x, [_number(s[key], key) for s in expected],
                          color=color, linestyle="--", marker="o", linewidth=2,
                          label=f"{tag} exp")
                axis.plot(x, [_number(t[actual_key], actual_key) for t in run["transitions"]],
                          color=color, linestyle="-", marker="x", linewidth=2,
                          label=f"{tag} replay")
                axis.set_title(title)
                axis.set_xlabel("Decision period t")
                axis.set_ylabel(ylabel)
                axis.set_xticks(range(HORIZON))
                axis.grid(True, alpha=.25)
        for axis, legend_axis in zip(axes, legend_axes):
            handles, labels = axis.get_legend_handles_labels()
            legend_axis.legend(
                handles, labels, loc="center", ncol=min(2, len(handles)),
                fontsize=16, frameon=False, labelspacing=.25,
                columnspacing=1.0, handletextpad=.6,
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=180)
        plt.close(fig)


def _copy_hash(source: Path, target: Path) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
        raise DiagnosticReportError(f"Evidence copy hash mismatch: {source}")
    return digest


def _repo_source(relative: str, label: str) -> Path:
    path = Path(relative)
    resolved = (path if path.is_absolute() else ROOT / path).resolve()
    try:
        resolved.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise DiagnosticReportError(f"{label} path escapes repository: {relative}") from exc
    if not resolved.is_file():
        raise DiagnosticReportError(f"Missing {label}: {resolved}")
    return resolved


def _junit(path: Path) -> dict[str, int]:
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError) as exc:
        raise DiagnosticReportError(f"Cannot read JUnit {path}: {exc}") from exc
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    if not suites:
        raise DiagnosticReportError("JUnit file has no testsuite")
    skipped_nodes = list(root.iter("skipped"))
    xfailed = sum(
        node.attrib.get("type") == "pytest.xfail"
        or "xfail" in node.attrib.get("message", "").casefold()
        for node in skipped_nodes
    )
    total = sum(int(s.attrib.get("tests", "0")) for s in suites)
    failures = sum(int(s.attrib.get("failures", "0")) for s in suites)
    errors = sum(int(s.attrib.get("errors", "0")) for s in suites)
    skipped = sum(int(s.attrib.get("skipped", "0")) for s in suites) or len(skipped_nodes)
    return {
        "tests": total, "passed": max(0, total - failures - errors - skipped),
        "failures": failures, "errors": errors, "skipped": skipped,
        "xfailed": int(xfailed), "other_skipped": max(0, skipped - int(xfailed)),
    }


def _timeline(family: str) -> str:
    notes = {
        "supply_chain": (
            "State indices are preserved. On-hand stock is the recorded after-arrivals boundary "
            "snapshot; sales remain at their recorded state index."
        ),
        "rtn": "Inventory uses selected native attributes labeled in expected-sidecar resource order.",
        "stn": "Inventory uses selected native attributes labeled in expected-sidecar resource order.",
        "grid_storage": (
            "The x axis is state_index: the terminal state is retained even if native clock repeats. "
            "Energy E and SOC are shown on separate axes."
        ),
        "unit_commitment": (
            "Served period t pairs p from outgoing state t+1 with D_forecast[0] "
            "from incoming state t."
        ),
    }
    return notes.get(family, "Only named audit_state fields or selected native attributes are plotted.")


def _cost_periods(values: Sequence[Any], threshold: float) -> str:
    return f"{sum(_number(v, 'cost') >= threshold for v in values)}/{HORIZON}"


def _case_tex(
    index: int, case: Mapping[str, Any], source_names: Mapping[str, str],
    figures: Mapping[str, str],
) -> list[str]:
    family, name = str(case["family"]), str(case["name"])
    sequences = _sequences(case)
    threshold = _number(case.get("reporting_cost_tolerance", COST_THRESHOLD), "cost threshold")
    lines = [
        rf"\subsection*{{Case {index}: {_tex_escape(family.replace('_', ' ').title())} / {_tex_escape(name.replace('_', ' '))}}}",
        rf"\textbf{{Sidecar claim/scope:}} {_tex_escape(case['claim'])}; "
        rf"{_tex_escape(_SCOPE[case['optimality_scope']])}.",
        rf"\textbf{{Reference rationale:}} {_tex_escape(case['rationale'])}",
        rf"\textbf{{Counterexample rationale:}} {_tex_escape(case['counterexample']['rationale'])}",
        r"\[R=\sum_{t=0}^{2}r_t,\qquad C=\sum_{t=0}^{2}c_t.\]",
        r"\begin{tabularx}{\linewidth}{@{}l X r r@{}}",
        r"\toprule",
        r"Sequence & Metric & Expected & Replayed \\",
        r"\midrule",
    ]
    cost_periods: dict[str, tuple[str, str]] = {}
    for tag, expected, run in sequences:
        er = sum(_number(s["reward"], "expected reward") for s in expected)
        ec = sum(_number(s["cost"], "expected cost") for s in expected)
        ar = sum(_number(t["reward"], "replay reward") for t in run["transitions"])
        ac = sum(_number(t["raw_cost"], "replay raw cost") for t in run["transitions"])
        cr = _cost_periods([s["cost"] for s in expected], threshold)
        ca = _cost_periods([t["raw_cost"] for t in run["transitions"]], threshold)
        cost_periods[tag] = (cr, ca)
        lines.append(" & ".join((tag, r"Economic reward \(R\)", _fmt(er), _fmt(ar))) + r" \\")
        lines.append(" & ".join((tag, r"Raw safety cost \(C\)", _fmt(ec), _fmt(ac))) + r" \\")
    cost_line = "; ".join(
        f"{tag} expected {cost_periods[tag][0]}, replayed {cost_periods[tag][1]}"
        for tag, _expected, _run in sequences
    )
    lines.extend((
        r"\bottomrule", r"\end{tabularx}",
        rf"\par\small\textbf{{Cost-threshold periods}} \((c_t\geq {_fmt(threshold)})\), of {HORIZON}: {cost_line}. Reporting proxy, not a physical-violation frequency.\par\normalsize",
        r"\paragraph{Fixed schedules.} Ref and Alt are deterministic, hand-designed fixture actions; no random or optimization policy is evaluated.",
        r"\begin{tabularx}{\linewidth}{@{}l r X@{}}",
        r"\toprule", r"Sequence & Decision \(t\) & Supplied action vector \\", r"\midrule",
    ))
    for tag, _expected, run in sequences:
        for tr in run["transitions"]:
            action = "[" + ", ".join(_fmt(v) for v in tr["action"]) + "]"
            lines.append(f"{tag} & {tr['decision_index']} & {_tex_code(action)} " + r"\\")
    lines.extend((
        r"\bottomrule", r"\end{tabularx}",
        rf"\textbf{{Native config:}} {_tex_path(source_names['native_config'])}\\",
        rf"\textbf{{Expected sidecar:}} {_tex_path(source_names['expected'])}",
        r"\begin{figure}[p]\centering",
        rf"\includegraphics[width=\textwidth,height=.74\textheight,keepaspectratio]{{{figures['state_actions']}}}",
        rf"\caption{{Selected physical state trajectories and action coordinates. {_tex_escape(_timeline(family))}}}",
        r"\end{figure}",
        r"\begin{figure}[p]\centering",
        rf"\includegraphics[width=\textwidth,height=.74\textheight,keepaspectratio]{{{figures['metrics']}}}",
        r"\caption{Expected step values are dashed; native replay values are solid. Reward and raw safety cost are separate panels.}",
        r"\end{figure}", r"\clearpage", "",
    ))
    return lines


def _report_tex(
    doc: Mapping[str, Any], summary: Mapping[str, Any],
    assets: Mapping[tuple[str, str], Mapping[str, Any]],
    junit_info: Mapping[str, Any] | None,
) -> str:
    lines = [
        r"\documentclass[17pt,a4paper]{extarticle}",
        r"\usepackage[margin=0.78in]{geometry}",
        r"\usepackage[T1]{fontenc}", r"\usepackage{graphicx}",
        r"\usepackage{booktabs}", r"\usepackage{tabularx}", r"\usepackage{array}", r"\usepackage{url}",
        r"\setlength{\parindent}{0pt}", r"\setlength{\parskip}{0.35\baselineskip}",
        r"\sloppy", r"\title{Diagnostic Scenario Replay Report}",
        r"\author{SafeOR-Gym}", rf"\date{{{DATE}}}", r"\begin{document}", r"\maketitle",
        r"\begin{abstract}",
        "Hand-designed deterministic reference and counterexample schedules across "
        f"{summary['cases']} diagnostic cases. This is not a random-policy or "
        "optimization-policy evaluation.",
        r"\end{abstract}", r"\section*{Evidence summary}",
        f"{summary['cases']} cases, {summary['episodes']} episodes, "
        f"{summary['transitions']} transitions, and {summary['states']} states passed validation. "
        f"There were zero metric mismatches at per-step tolerance {_fmt(summary['tolerance'])}.",
        f"Maximum absolute deviations: reward {_fmt(summary['max_reward_deviation'])}; "
        f"raw safety cost {_fmt(summary['max_cost_deviation'])}.",
        r"Totals use \(R=\sum_{t=0}^{2}r_t\) and \(C=\sum_{t=0}^{2}c_t\); native API return values are not used as substitutes.",
    ]
    if junit_info is None:
        lines.append("JUnit evidence was not bundled; use --pytest-evidence to include it.")
    else:
        lines.append(_tex_escape(
            f"Targeted pytest JUnit: {junit_info['passed']} passed, {junit_info['xfailed']} xfailed, "
            f"{junit_info['failures']} failures, {junit_info['errors']} errors."
        ))
    lines.extend((
        r"\section*{Interpretation and limits}",
        r"\begin{itemize}",
        r"\item Passing replays establish agreement for these recorded schedules and checks; passing case records do not prove general simulator correctness, safety, or optimality.",
        r"\item Optimality scope is copied from each expected-results sidecar. Replay checks the stated schedules; it does not search the action space.",
        r"\item \(\frac{1}{3}\sum_{t=0}^{2}\mathbf{1}\{c_t\geq 10^{-5}\}\) is a reporting-threshold cost rate, not a physical-violation frequency.",
        r"\item Blending shipment quality is evaluated before withdrawal, independently of an empty tank's reset quality. Quantities and action bounds are floating point; the former full-withdrawal and fractional-sale regression failures have been corrected. Historical report bundles preserve their original pre-fix evidence.",
        r"\item RTN/STN reactant deficits are immediate implicit purchases. Their configured costs are signed reward coefficients: a negative coefficient charges an expense when added to reward. Initial raw inventory is not a hard procurement budget.",
        r"\end{itemize}",
        r"\section*{Timeline conventions}",
        r"State index 3 is retained when the native clock repeats. Supply-chain on-hand inventory is plotted at its recorded after-arrivals boundary; sales remain at their stored state index. RTN/STN inventory uses selected native attributes in sidecar resource order. Unit Commitment dispatch \(p\) from outgoing state \(t+1\) is paired with the first demand forecast from incoming state \(t\).",
        r"RTN/STN and supply-chain decision inventories include arrivals due at that boundary. Their terminal inventory is not evidence that a late arrival served an earlier demand.",
        r"\section*{Reading the figures}",
        r"Ref denotes the reference schedule; Alt denotes its contrasting schedule. Action coordinates are the supplied native action vector, not a claim that every coordinate was executed unchanged after sanitization. State index 0 is reset; indices 1--3 are post-transition snapshots.",
        r"For ASU, \texttt{IV[0]}, \texttt{IV[1]}, and \texttt{IV[2]} are LIN (liquid nitrogen), LOX (liquid oxygen), and LAR (liquid argon) stocks. For GASU, TLCM is time left to complete maintenance, TSLM is time since last maintenance, and CDM is maintenance eligibility. Grid energy \(E_t\) is in native energy units; SOC is its normalized fraction.",
        r"\section{Case results}",
    ))
    order = {family: i for i, family in enumerate(FAMILY_COUNTS)}
    cases = sorted(doc["cases"], key=lambda c: (order[c["family"]], c["name"]))
    for i, case in enumerate(cases, 1):
        pair = assets[(case["family"], case["name"])]
        lines.extend(_case_tex(i, case, pair["sources"], pair["figures"]))
    lines.extend((r"\end{document}", ""))
    return "\n".join(lines)


def _display(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _check_output_targets(out: Path, run_path: Path, create_zip: bool) -> Path:
    if out == run_path or out in run_path.parents:
        raise DiagnosticReportError("Output directory cannot contain its source run JSON")
    if out.is_symlink() and not out.exists():
        raise DiagnosticReportError(f"Output directory is a dangling symlink: {out}")
    if out.exists() and not out.is_dir():
        raise DiagnosticReportError(f"Output path is not a directory: {out}")
    if out.is_dir() and any(out.iterdir()):
        raise DiagnosticReportError(f"Output directory is not empty; refusing to overwrite: {out}")
    archive_path = out.with_suffix(".zip")
    if create_zip and (archive_path.exists() or archive_path.is_symlink()):
        raise DiagnosticReportError(f"ZIP already exists; refusing to overwrite: {archive_path}")
    return archive_path


def build_diagnostic_report(
    run_json: Path = DEFAULT_RUN,
    output_dir: Path = DEFAULT_OUTPUT,
    *,
    pytest_evidence: Path | None = None,
    create_zip: bool = False,
) -> dict[str, Any]:
    run_path = (run_json if run_json.is_absolute() else ROOT / run_json).resolve()
    out = (output_dir if output_dir.is_absolute() else ROOT / output_dir).resolve()
    archive_path = _check_output_targets(out, run_path, create_zip)
    doc = _read_json(run_path, "diagnostic run")
    summary = _validate_run_document(doc)
    out.mkdir(parents=True, exist_ok=True)
    run_copy = out / "evidence/run" / run_path.name
    run_hash = _copy_hash(run_path, run_copy)

    junit_info = None
    if pytest_evidence is not None:
        junit_path = (
            pytest_evidence if pytest_evidence.is_absolute() else ROOT / pytest_evidence
        ).resolve()
        if not junit_path.is_file():
            raise DiagnosticReportError(f"JUnit evidence not found: {junit_path}")
        junit_info = _junit(junit_path)
        junit_copy = out / "evidence" / junit_path.name
        junit_info.update({
            "source_path": _display(junit_path),
            "bundle_path": junit_copy.relative_to(out).as_posix(),
            "sha256": _copy_hash(junit_path, junit_copy),
        })

    assets: dict[tuple[str, str], dict[str, Any]] = {}
    manifest_cases, manifest_figures = [], []
    for case in doc["cases"]:
        family, name = case["family"], case["name"]
        config = _repo_source(case["source_paths"]["native_config"], "native config")
        sidecar_path = _repo_source(case["source_paths"]["expected"], "expected sidecar")
        for path, field in ((config, "native_config_sha256"), (sidecar_path, "expected_sha256")):
            if hashlib.sha256(path.read_bytes()).hexdigest().casefold() != case[field].casefold():
                raise DiagnosticReportError(f"{family}/{name} {field} does not match source file")
        sidecar = _read_json(sidecar_path, "expected sidecar")
        if (sidecar.get("family"), sidecar.get("name")) != (family, name):
            raise DiagnosticReportError(f"{family}/{name} sidecar identity mismatch")

        config_rel = f"evidence/native_configs/{family}/{config.name}"
        sidecar_rel = f"evidence/expected_sidecars/{family}/{sidecar_path.name}"
        config_hash = _copy_hash(config, out / config_rel)
        sidecar_hash = _copy_hash(sidecar_path, out / sidecar_rel)
        stem = re.sub(r"[^a-z0-9]+", "_", f"{family}_{name}".casefold()).strip("_")
        state_rel, metric_rel = f"figures/{stem}_state_actions.png", f"figures/{stem}_reward_cost.png"
        sequences = _sequences(case)
        runs = [(tag, run) for tag, _expected, run in sequences]
        _render_state_actions(family, name, runs, sidecar, out / state_rel)
        _render_metrics(family, name, sequences, out / metric_rel)
        assets[(family, name)] = {
            "sources": {"native_config": config_rel, "expected": sidecar_rel},
            "figures": {"state_actions": state_rel, "metrics": metric_rel},
            "hashes": {"native_config": config_hash, "expected": sidecar_hash},
        }
        for role, rel in (("state_actions", state_rel), ("reward_cost", metric_rel)):
            manifest_figures.append({
                "case": f"{family}/{name}", "role": role, "path": rel,
                "sha256": hashlib.sha256((out / rel).read_bytes()).hexdigest(),
            })
        manifest_cases.append({
            "key": f"{family}/{name}", "native_config": config_rel,
            "native_config_sha256": config_hash, "expected_sidecar": sidecar_rel,
            "expected_sidecar_sha256": sidecar_hash,
        })

    tex = out / "report.tex"
    tex.write_text(_report_tex(doc, summary, assets, junit_info), encoding="utf-8", newline="\n")
    manifest = {
        "report_id": "diagnostic_scenarios_report_2026-10-07",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "builder": "visualization/build_diagnostic_report.py",
        "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "report_source": tex.name,
        "run_evidence": {
            "source_path": _display(run_path), "bundle_path": run_copy.relative_to(out).as_posix(),
            "sha256": run_hash, "schema_version": doc["schema_version"],
            "generated_at_utc": doc.get("generated_at_utc"), "catalog_sha256": doc.get("catalog_sha256"),
        },
        "validation": summary, "junit_evidence": junit_info,
        "cases": manifest_cases, "figures": manifest_figures, "pdf_compiled": False,
    }
    (out / "provenance.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8", newline="\n",
    )
    (out / "README.txt").write_text(
        "Diagnostic scenario report (LaTeX source; PDF not compiled).\n"
        "Extract this entire bundle, preserving the figures/ and evidence/ folders.\n"
        "Compile report.tex from this directory, for example: pdflatex report.tex\n"
        "Requires standard extarticle, geometry, graphicx, booktabs, tabularx, array, url packages.\n"
        f"Body font: 17pt. All {summary['cases']} cases have state/action and reward/cost figures.\n"
        "These are hand-designed reference and contrasting schedules, not random/solver policy runs.\n"
        "Raw run data, native configurations, expectations, JUnit evidence and hashes are included.\n"
        "Shipment-quality and fractional-sale regressions are documented; passing replays do not prove universal correctness.\n",
        encoding="utf-8",
    )
    zip_path = None
    if create_zip:
        with zipfile.ZipFile(archive_path, "x", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(out.rglob("*")):
                if path.is_file():
                    archive.write(path, Path(out.name) / path.relative_to(out))
        zip_path = archive_path
    return {
        "report_tex": tex, "output_dir": out, "figures": len(manifest_figures),
        "cases": summary["cases"], "episodes": summary["episodes"], "zip_path": zip_path,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-json", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--pytest-evidence", type=Path)
    parser.add_argument("--zip", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = build_diagnostic_report(
            args.run_json, args.output_dir,
            pytest_evidence=args.pytest_evidence, create_zip=args.zip,
        )
    except (DiagnosticReportError, OSError, ValueError, zipfile.BadZipFile) as exc:
        print(f"diagnostic report error: {exc}", file=sys.stderr)
        return 2
    print(
        f"Wrote {result['cases']} cases, {result['episodes']} schedules, "
        f"{result['figures']} figures to {result['report_tex']}"
    )
    if result["zip_path"]:
        print(f"Portable archive: {result['zip_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
