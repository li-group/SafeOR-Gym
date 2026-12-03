#!/usr/bin/env python
"""Build a portable LaTeX report from validated historical rollout evidence.

The exporter writes a .tex source, figures, copied raw traces/configurations,
and source provenance. It intentionally does not compile a PDF or rerun agents.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import build_easiest_report as validated


HISTORICAL_REPORT_ID = "easiest_agent_report_2026-10-05_v5"
HISTORICAL_EVIDENCE_DATE = "2026-10-05"
REPORT_GENERATION_DATE = "2026-10-07"
REPORTING_COST_TOLERANCE = 1e-5
EXPECTED_UC_STATE_INDICES = (0, 1, 2, 3)
EXPECTED_UC_TRANSITIONS = 3

_LATEX_ESCAPES = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}

_FAMILY_EQUATIONS: dict[str, tuple[str, str]] = {
    "asu": (
        r"\begin{aligned}"
        r"I_{p,t+1}&=\max\!\left\{0,\,I_{p,t}+q_{p,t}-s_{p,t}\right\},\\"
        r"r_t^{\mathrm{op}}&=-\pi_t\!\left(F_{\mathrm{act}}y_t"
        r"+c_{\mathrm{dyn}}\sum_p q_{p,t}\right)"
        r"\end{aligned}",
        "LIN, LOX, and LAR denote liquid nitrogen, liquid oxygen, and liquid argon, respectively.",
    ),
    "gtep": (
        r"\begin{aligned}"
        r"N_{g,t+1}&=N_{g,t}+a_{g,t}^{\mathrm{exec}},\\"
        r"K_t&=\sum_g \bar K_g N_{g,t}"
        r"\end{aligned}",
        "Generator additions are installed immediately in the historical easiest instance; the capacity expression is used to read the recorded state sequence.",
    ),
    "gridstorage": (
        r"E_{t+1}=\rho E_t+\eta q_t^{\mathrm{ch}}"
        r"-\frac{q_t^{\mathrm{dis}}}{\eta}",
        "The equation is the recorded storage energy balance. The 2026-10-05 trace predates the separately implemented SOC-bound checker update; no post-fix numerical rerun is included.",
    ),
    "gasu": (
        r"r_t^{\mathrm{op}}=-C_t^{\mathrm{electricity}}"
        r"-C_t^{\mathrm{external\ purchase}}",
        "Maintenance and demand-related safety costs are recorded separately from operating expense in these traces.",
    ),
    "supplychain": (
        r"\begin{aligned}"
        r"I_{i,t+1}^{\mathrm{dec}}&=I_{i,t}^{\mathrm{dec}}"
        r"+A_{i,t+1}^{\mathrm{due}}-S_{i,t},\quad i\in\mathcal{R},\\"
        r"B_{i,t+1}&=\max\!\left\{0,\,B_{i,t}+D_{i,t}-S_{i,t}\right\},"
        r"\quad i\in\mathcal{R}"
        r"\end{aligned}",
        "The inventory balance is restricted to retailers because sales are retailer outflows. Decision inventory includes arrivals due at that decision; sales and backlog are recorded in the same operating period.",
    ),
    "blending": (
        r"\begin{aligned}"
        r"I_{j,t+1}&=I_{j,t}+\sum_i f_{ij,t}-\sum_k f_{jk,t},\\"
        r"r_t^{\mathrm{op}}&=R_t^{\mathrm{sales}}"
        r"-C_t^{\mathrm{purchases}}-C_t^{\mathrm{arcs}}"
        r"\end{aligned}",
        "The recorded action uses source-to-blender and blender-to-demand flows; the report retains each policy coordinate in the action table.",
    ),
    "rtn": (
        r"I_{r,t+1}=I_{r,t}+D_{r,t}^{\mathrm{signed}}"
        r"-\sum_i \alpha_{ri}x_{i,t}"
        r"+\sum_i \beta_{ri}x_{i,t+1-\tau_i}",
        "The signed exogenous flow is positive for supply and negative for withdrawal. This balance covers material resources only; equipment availability and pending-task queues are separate state components.",
    ),
    "stn": (
        r"I_{r,t+1}=I_{r,t}+D_{r,t}^{\mathrm{signed}}"
        r"-\sum_{i,e}\alpha_{ri}x_{i,e,t}"
        r"+\sum_{i,e}\beta_{ri}x_{i,e,t+1-\tau_{ri}}",
        "The signed exogenous flow is positive for supply and negative for withdrawal. This material balance excludes equipment; task-by-equipment availability and pending-task queues are tracked separately, with resource-specific output delays.",
    ),
    "unitcommitment": (
        r"\begin{aligned}"
        r"u_{g,t}&\in\{0,1\}\quad\text{(standard binary commitment)},\\"
        r"\ell_t&=\max\!\left\{0,\,D_t-\sum_g p_{g,t}\right\},\\"
        r"u_{1,t}^{\mathrm{v5}}&\in[0,1]"
        r"\quad\text{(historical captured action domain)}"
        r"\end{aligned}",
        "The historic random trace contains fractional commitment values. The standard thermal unit-commitment model uses binary on/off decisions; the binary-enforcement update is implemented separately, but no post-fix numerical rerun is included in this report.",
    ),
}

_FAMILY_CITATIONS = {
    "asu": r"\cite{kender2022}",
    "unitcommitment": r"\cite{carrion2006}",
}

_EXTERNAL_REFERENCES = (
    (
        "kender2022",
        "Kender et al., “Improving the load flexibility of industrial air separation units using a pressure-driven digital twin,” AIChE Journal, vol. 68, no. 7, article e17692, 2022.",
        "https://doi.org/10.1002/aic.17692",
    ),
    (
        "carrion2006",
        "M. Carrion and J. M. Arroyo, “A computationally efficient mixed-integer linear formulation for the thermal unit commitment problem,” IEEE Transactions on Power Systems, vol. 21, no. 3, pp. 1371–1378, 2006.",
        "https://doi.org/10.1109/TPWRS.2006.876672",
    ),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")
    if not slug:
        raise validated.ReportInputError(f"Cannot make a portable filename from {value!r}.")
    return slug


def _tex_escape(value: Any) -> str:
    return "".join(_LATEX_ESCAPES.get(character, character) for character in str(value))


def _tex_code(value: Any) -> str:
    escaped = _tex_escape(value).replace(r"\_", r"\_\allowbreak{}")
    return rf"\texttt{{{escaped}}}"


def _latex_prose(value: Any) -> str:
    """Escape prose while promoting indexed variables and numeric equalities to math."""
    text = str(value)
    math_parts: list[str] = []
    placeholder_prefix = "LATEXMATHPLACEHOLDER"
    while placeholder_prefix in text:
        placeholder_prefix += "X"

    def hold_math(math_text: str) -> str:
        marker = f"{placeholder_prefix}{len(math_parts)}END"
        math_parts.append(math_text)
        return marker

    text = re.sub(
        re.escape("t=0,1,2"),
        lambda _match: hold_math(r"\(t\in\{0,1,2\}\)"),
        text,
    )

    indexed = re.compile(r"(?<![A-Za-z0-9])([A-Za-z][A-Za-z_]*)\[([tT](?:[+-]\d+)?|\d+)\]")

    def replace_index(match: re.Match[str]) -> str:
        variable, subscript = match.groups()
        variable_tex = (
            rf"\mathit{{{variable}}}"
            if len(variable) == 1 and variable.isalpha()
            else rf"\mathrm{{{_tex_escape(variable)}}}"
        )
        return hold_math(rf"\({variable_tex}_{{{subscript}}}\)")

    text = indexed.sub(replace_index, text)

    def replace_parenthesized_equality(match: re.Match[str]) -> str:
        lhs, inner, rhs = match.groups()
        inner = re.sub(r"\s*\*\s*", lambda _match: r" \times ", inner)
        inner = re.sub(r"\s*([+-])\s*", lambda operator: f" {operator.group(1)} ", inner)
        return hold_math(rf"\({lhs} \times ({inner}) = {rhs}\)")

    numeric_term = r"-?\d+(?:\.\d+)?"
    numeric_inner = rf"{numeric_term}(?:\s*(?:\*|/|\+|-|\^)\s*{numeric_term})*"
    text = re.sub(
        rf"({numeric_term})\s*\*\s*\(({numeric_inner})\)\s*=\s*({numeric_term})",
        replace_parenthesized_equality,
        text,
    )

    numeric_expression = r"-?\d+(?:\.\d+)?(?:\s*(?:\*|/|\+|-|\^)\s*-?\d+(?:\.\d+)?)+"

    def replace_numeric_equality(match: re.Match[str]) -> str:
        lhs, rhs = match.groups()
        lhs = re.sub(r"\s*\*\s*", lambda _match: r" \times ", lhs)
        lhs = re.sub(r"\s*/\s*", r" / ", lhs)
        lhs = re.sub(r"\s*([+\-^])\s*", lambda operator: f" {operator.group(1)} ", lhs)
        return hold_math(rf"\({lhs} = {rhs}\)")

    text = re.sub(
        rf"({numeric_expression})\s*=\s*(-?\d+(?:\.\d+)?)",
        replace_numeric_equality,
        text,
    )

    text = re.sub(
        r"(?<![A-Za-z0-9])t\s*=\s*(\d+)",
        lambda match: hold_math(rf"\(t={match.group(1)}\)"),
        text,
    )

    escaped = _tex_escape(text)
    for index, math_text in enumerate(math_parts):
        escaped = escaped.replace(f"{placeholder_prefix}{index}END", math_text)
    return escaped


def _effective_cost(raw_cost: float) -> float:
    return 0.0 if abs(raw_cost) < REPORTING_COST_TOLERANCE else raw_cost


def _format_number(value: float) -> str:
    return f"{float(value):.10f}"


def _format_effective_cost(raw_cost: float) -> str:
    effective_cost = _effective_cost(raw_cost)
    if effective_cost == 0.0:
        return "0"
    return _format_number(effective_cost)


def _copy_verified(source: Path, destination: Path) -> str:
    source_hash = _sha256(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    if _sha256(destination) != source_hash:
        raise validated.ReportInputError(f"Copied evidence hash mismatch: {source} -> {destination}")
    return source_hash


def _load_uc_projection_states(run: Any) -> list[dict[str, Any]]:
    trace_states = run.trace.get("states") if isinstance(run.trace, Mapping) else None
    if not isinstance(trace_states, list) or len(trace_states) != len(EXPECTED_UC_STATE_INDICES):
        raise validated.ReportInputError(
            f"{run.family_label}/{run.agent}: UC realignment requires four recorded trace states."
        )
    transitions = run.trace.get("transitions") if isinstance(run.trace, Mapping) else None
    if not isinstance(transitions, list) or len(transitions) != EXPECTED_UC_TRANSITIONS:
        raise validated.ReportInputError(
            f"{run.family_label}/{run.agent}: UC realignment requires three recorded transitions."
        )
    if len(run.steps) != EXPECTED_UC_TRANSITIONS:
        raise validated.ReportInputError(
            f"{run.family_label}/{run.agent}: validated UC metrics must contain three decision transitions."
        )
    projections: list[dict[str, Any]] = []
    for expected_index, state in zip(EXPECTED_UC_STATE_INDICES, trace_states):
        if not isinstance(state, Mapping) or state.get("step_index") != expected_index:
            raise validated.ReportInputError(
                f"{run.family_label}/{run.agent}: expected explicit UC state step_index {expected_index}."
            )
        projection = state.get("renderer_projection")
        if not isinstance(projection, Mapping):
            raise validated.ReportInputError(
                f"{run.family_label}/{run.agent}: state {expected_index} lacks renderer_projection."
            )
        forecast = projection.get("D_forecast")
        if not isinstance(forecast, list) or not forecast:
            raise validated.ReportInputError(
                f"{run.family_label}/{run.agent}: renderer_projection state {expected_index} lacks D_forecast[0]."
            )
        if "p" not in projection or "u_seq" not in projection:
            raise validated.ReportInputError(
                f"{run.family_label}/{run.agent}: renderer_projection state {expected_index} lacks UC dispatch/commitment."
            )

        # Keep only per-state renderer fields and the current row of the
        # policy-visible forecast. No environment, audit_only data, or future
        # forecast rows are passed to the plotter.
        snapshot = {
            "step_index": expected_index,
            "t": expected_index,
            "time": expected_index,
            "D_forecast": [forecast[0]],
            "p": projection["p"],
            "u_seq": projection["u_seq"],
        }
        projections.append(snapshot)
    return projections


def _render_uc_figure(
    run: Any,
    projections: list[dict[str, Any]],
    figure_role: str,
    time_label: str | None,
    destination: Path,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
        from .energy import plot_unit_commitment
    except Exception as exc:  # pragma: no cover - import diagnostics vary by platform
        raise validated.ReportInputError(f"Cannot load the Unit Commitment plotter: {exc}") from exc

    if figure_role == "summary":
        selected = projections
        marker = "full historical episode"
    else:
        try:
            state_index = int(str(time_label))
        except (TypeError, ValueError) as exc:
            raise validated.ReportInputError(
                f"UC snapshot has no numeric state index: {time_label!r}."
            ) from exc
        if state_index not in EXPECTED_UC_STATE_INDICES:
            raise validated.ReportInputError(f"Unexpected UC state snapshot index {state_index}.")
        if state_index == 0:
            selected = [projections[0]]
            marker = "initial snapshot at state index 0"
        else:
            selected = projections[state_index - 1 : state_index + 1]
            marker = f"state index {state_index}; served period t={state_index - 1}"

    explicit_times = [int(item["step_index"]) for item in selected]
    plot_data = {
        "states": selected,
        "actions": [],
        "times": explicit_times,
    }
    title = (
        f"Unit Commitment / {run.agent} — realigned historical trace (no rerun)"
        f" — {marker}"
    )
    figure = None
    try:
        figure, _axis = plot_unit_commitment(
            plot_data,
            env=None,
            timing="served_period",
            title=title,
        )
        if figure_role == "step":
            # A snapshot contains one served transition; a plain line has no
            # visible stroke at a single x-value, so mark its recorded point.
            for plot_axis in figure.axes:
                for line in plot_axis.lines:
                    if len(line.get_xdata()) == 1:
                        line.set_marker("o")
                        line.set_markersize(5)
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination, dpi=160, bbox_inches="tight")
    except Exception as exc:
        raise validated.ReportInputError(
            f"Could not regenerate {run.family_label}/{run.agent} UC {figure_role} plot: {exc}"
        ) from exc
    finally:
        if figure is not None:
            plt.close(figure)
    if not destination.is_file() or destination.stat().st_size == 0:
        raise validated.ReportInputError(f"UC renderer produced no image at {destination}.")


def _bundle_figure_assets(
    runs: list[Any], stage_dir: Path
) -> tuple[dict[int, str], dict[int, str]]:
    asset_paths: dict[int, str] = {}
    figure_notes: dict[int, str] = {}
    copied_old_count = 0
    realigned_uc_count = 0
    seen_slugs: set[str] = set()

    for run in runs:
        run_slug = f"{_safe_slug(run.family_label)}_{_safe_slug(run.agent)}"
        if run_slug in seen_slugs:
            raise validated.ReportInputError(f"Evidence run names collide in portable bundle: {run_slug}.")
        seen_slugs.add(run_slug)
        is_uc = validated._key(run.family_label) == "unitcommitment"
        projections = _load_uc_projection_states(run) if is_uc else []

        for figure in [run.summary, *run.snapshots]:
            relative = f"figures/figure_{figure.number:03d}.png"
            target = stage_dir / relative
            if is_uc:
                _render_uc_figure(
                    run,
                    projections,
                    figure.role,
                    figure.time_label,
                    target,
                )
                figure_notes[figure.number] = "realigned historical trace (no rerun)"
                realigned_uc_count += 1
            else:
                _copy_verified(figure.path, target)
                figure_notes[figure.number] = "historical v5 figure, copied unchanged"
                copied_old_count += 1
            asset_paths[figure.number] = relative

    if len(asset_paths) != validated.EXPECTED_FIGURES:
        raise validated.ReportInputError(
            f"Portable bundle contains {len(asset_paths)} figures; expected {validated.EXPECTED_FIGURES}."
        )
    if copied_old_count != 80 or realigned_uc_count != 10:
        raise validated.ReportInputError(
            f"Expected 80 unchanged figures and 10 realigned UC figures; got {copied_old_count} and {realigned_uc_count}."
        )
    return asset_paths, figure_notes


def _corrected_methodology(review: Mapping[str, Any]) -> list[str]:
    corrected: list[str] = []
    for item in review["methodology"]:
        text = str(item)
        if "State curves include the initial state" in text and "dispatch p[t+1]" in text:
            corrected.append(
                "In Unit Commitment, dispatch produced after a decision is stored in the outgoing "
                "state and serves that decision period. This state-recording convention is not an "
                "actual dispatch lag. The regenerated plots pair consecutive recorded states; "
                "the numerical tables remain indexed by decision transition."
            )
        else:
            corrected.append(text)
    return corrected


def _corrected_family_description(family_key: str, description: Any) -> str:
    text = str(description)
    if family_key == "gridstorage":
        historical_equation = (
            "The physical energy equation is E[t+1] = carryover*E[t] + "
            "efficiency*charge[t] - discharge[t]/efficiency."
        )
        text = text.replace(
            historical_equation,
            "The physical energy balance is summarized in the displayed audit equation.",
        )
    return text


def _review_citation_block(review: Mapping[str, Any]) -> str:
    lines = [r"\begin{thebibliography}{99}"]
    citation_names = ("reviewrefone", "reviewreftwo")
    for index, reference in enumerate(review["references"]):
        key = citation_names[index] if index < len(citation_names) else f"reviewref{index + 1}"
        citation = _latex_prose(reference["citation"])
        url = _tex_escape(reference["url"])
        lines.append(rf"\bibitem{{{key}}} {citation} \url{{{url}}}")
    for key, citation, url in _EXTERNAL_REFERENCES:
        lines.append(rf"\bibitem{{{key}}} {_latex_prose(citation)} \url{{{_tex_escape(url)}}}")
    lines.append(r"\end{thebibliography}")
    return "\n".join(lines)


def _run_assets(
    run: Any,
    stage_dir: Path,
) -> tuple[str, str, str, str, str]:
    slug = f"{_safe_slug(run.family_label)}_{_safe_slug(run.agent)}"
    trace_relative = f"traces/{slug}.json"
    config_relative = f"configs/{slug}.json"
    trace_hash = _copy_verified(run.trace_path, stage_dir / trace_relative)
    config_hash = _copy_verified(run.config_path, stage_dir / config_relative)
    config_value = validated._load_json(run.config_path, f"{run.family_label}/{run.agent} source config")
    canonical_config = json.dumps(
        config_value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    canonical_config_hash = hashlib.sha256(canonical_config).hexdigest()
    declared_config_hash = validated._lookup(run.source, ("config_sha256",))
    if declared_config_hash and str(declared_config_hash).casefold() != canonical_config_hash:
        raise validated.ReportInputError(
            f"{run.family_label}/{run.agent}: config_sha256 in manifest does not match canonical source config."
        )
    return trace_relative, trace_hash, config_relative, config_hash, canonical_config_hash


def _figure_caption(run: Any, figure: Any, figure_note: str) -> str:
    if validated._key(run.family_label) == "unitcommitment":
        if figure.role == "summary":
            return (
                f"{run.family_label} / {run.agent}: full episode; {figure_note}. "
                "Dispatch stored at outgoing state index t+1 is aligned with the demand it served."
            )
        state_index = int(str(figure.time_label))
        if state_index == 0:
            detail = "initial state index 0; no operating transition is assigned"
        else:
            detail = f"outgoing state index {state_index}, serving period t={state_index - 1}"
        return f"{run.family_label} / {run.agent}: {detail}; {figure_note}."
    if figure.role == "summary":
        description = f"{run.family_label} / {run.agent}: full-episode summary"
    else:
        description = f"{run.family_label} / {run.agent}: state snapshot at index {figure.time_label}"
    return f"{description}; {figure_note}."


def _render_numerical_table(run: Any) -> str:
    rows = [
        r"\begin{tabularx}{\linewidth}{@{}r*{4}{>{\centering\arraybackslash}X}@{}}",
        r"\toprule",
        r"\textbf{Decision time} & \textbf{Raw operating reward} & \textbf{Raw cost} & \textbf{Effective cost} & \textbf{Native returned reward} \\",
        r"\midrule",
    ]
    for step in run.steps:
        rows.append(
            " & ".join(
                (
                    _latex_prose(step.label),
                    _format_number(step.raw_operating_reward),
                    _format_number(step.safety_cost),
                    _format_effective_cost(step.safety_cost),
                    _format_number(step.native_returned_reward),
                )
            )
            + r" \\"
        )
    rows.extend((r"\bottomrule", r"\end{tabularx}"))
    return "\n".join(rows)


def _render_action_table(run: Any) -> str:
    rows = [
        r"\begin{longtable}{@{}r p{0.54\linewidth} r@{}}",
        rf"\caption{{{_latex_prose(run.family_label)} / {_latex_prose(run.agent)} policy action coordinates, one coordinate per row.}}\\",
        r"\toprule",
        r"\textbf{Decision time} & \textbf{Action coordinate} & \textbf{Value} \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        r"\textbf{Decision time} & \textbf{Action coordinate} & \textbf{Value} \\",
        r"\midrule",
        r"\endhead",
    ]
    for step in run.steps:
        for coordinate, value in step.action:
            rows.append(
                f"{_latex_prose(step.label)} & {_tex_code(coordinate)} & {_format_number(value)} "
                + r"\\"
            )
    rows.extend((r"\bottomrule", r"\end{longtable}"))
    return "\n".join(rows)


def _render_figure_block(
    run: Any,
    asset_paths: Mapping[int, str],
    figure_notes: Mapping[int, str],
) -> str:
    figure_list = [run.summary, *run.snapshots]
    blocks = [r"\clearpage", r"\subsection*{Figures}"]
    for figure in figure_list:
        blocks.extend(
            (
                r"\begin{center}",
                rf"\includegraphics[width=\linewidth,height=.78\textheight,keepaspectratio]{{{Path(asset_paths[figure.number]).name}}}",
                rf"\captionof{{figure}}{{{_latex_prose(_figure_caption(run, figure, figure_notes[figure.number]))}}}",
                r"\end{center}",
                r"\clearpage",
            )
        )
    return "\n".join(blocks)


def _render_latex(
    review: Mapping[str, Any],
    runs: list[Any],
    asset_paths: Mapping[int, str],
    figure_notes: Mapping[int, str],
    run_asset_info: Mapping[int, tuple[str, str, str, str, str]],
    manifest_hash: str,
    review_hash: str,
) -> str:
    grouped: dict[str, list[Any]] = defaultdict(list)
    for run in runs:
        grouped[run.family_key].append(run)

    lines = [
        r"\documentclass[14pt,a4paper]{extarticle}",
        r"\usepackage[margin=0.78in,headheight=16pt]{geometry}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{microtype}",
        r"\usepackage{amsmath,amssymb,mathtools}",
        r"\usepackage{graphicx}",
        r"\graphicspath{{figures/}}",
        r"\usepackage[table]{xcolor}",
        r"\usepackage{booktabs,longtable,tabularx,array}",
        r"\usepackage{caption}",
        r"\usepackage{enumitem}",
        r"\usepackage{hyperref}",
        r"\hypersetup{colorlinks=true,linkcolor=blue,urlcolor=blue,citecolor=blue}",
        r"\setlength{\parskip}{0.42em}",
        r"\setlength{\parindent}{0pt}",
        r"\setlength{\tabcolsep}{3pt}",
        r"\renewcommand{\arraystretch}{1.2}",
        r"\setlength{\emergencystretch}{2em}",
        r"\captionsetup{font=normalsize,labelfont=bf,labelsep=period}",
        r"\setlist[itemize]{leftmargin=1.4em,itemsep=0.18em,topsep=0.2em}",
        r"\title{SafeOR-Gym: Consolidated Easiest-Instance Rollout Audit}",
        r"\author{}",
        rf"\date{{Historical evidence: {HISTORICAL_EVIDENCE_DATE} \quad Report source generated: {REPORT_GENERATION_DATE}}}",
        r"\begin{document}",
        r"\maketitle",
        r"\thispagestyle{empty}",
        r"\vspace{-1.1em}",
        r"\textbf{Evidence vintage.} This report uses the final v5 data and review from 2026-10-05. It is a report-rendering artifact generated on 2026-10-07; no agents were rerun to produce it.",
        r"\medskip",
        r"\textbf{Implementation status.} The Grid Storage SOC-checker and binary Unit Commitment updates are implemented separately. They are not evaluated by these runs, and no post-fix numerical rerun is included. Every numerical table and reported objective/cost remains historical pre-fix evidence from 2026-10-05; this report makes no post-change performance claim.",
        r"\medskip",
        r"\textbf{Portable source package.} Compile \texttt{report.tex} from this directory. The source links to local \texttt{figures/}, \texttt{traces/}, \texttt{configs/}, and \texttt{source/} files. This exporter produces no PDF.",
        rf"Source manifest SHA-256: {_tex_code(manifest_hash)}; copied review SHA-256: {_tex_code(review_hash)}.",
        r"\href{source/manifest.json}{Historical manifest} \quad \href{source/review.json}{Historical review}",
        r"\tableofcontents",
        r"\clearpage",
        r"\section{Scope and notation}",
        r"The evidence covers nine environment families, eighteen completed runs, three operating transitions per run, and ninety figures. The report retains the source traces and configurations with SHA-256 digests. Family equations below are compact readings of the historical implementation and trace; they do not establish a general model guarantee.",
        r"At decision time \(t\in\{0,1,2\}\), the policy receives \(o_t\), applies \(a_t\), and the recorded transition produces \(o_{t+1}\), operating reward \(r_t^{\mathrm{op}}\), raw safety cost \(c_t^{\mathrm{raw}}\), and native returned reward \(r_t^{\mathrm{native}}\).",
        r"\begin{equation*}",
        r"G^{\mathrm{op}}=\sum_{t=0}^{T-1}r_t^{\mathrm{op}},\qquad C^{\mathrm{raw}}=\sum_{t=0}^{T-1}c_t^{\mathrm{raw}},\qquad G^{\mathrm{native}}=\sum_{t=0}^{T-1}r_t^{\mathrm{native}}.",
        r"\end{equation*}",
        r"\textbf{Cost display rule only.} Each effective-cost cell is displayed as zero when the absolute raw value in that cell is strictly below \(10^{-5}\); otherwise it is displayed unchanged:",
        r"\begin{equation*}",
        r"c_t^{\mathrm{eff}}=\begin{cases}0,&|c_t^{\mathrm{raw}}|<10^{-5},\\c_t^{\mathrm{raw}},&|c_t^{\mathrm{raw}}|\ge 10^{-5}.\end{cases}",
        r"\end{equation*}",
        r"The raw-cost column and linked JSON trace preserve the recorded values. This reporting tolerance is independent of the environment's \texttt{penalty\_threshold}; its default remains \(0\). Native returned reward is copied from the trace and is not recomputed using the effective cost; a native reward of zero remains the zero actually recorded by \texttt{step}. No simulation penalty or recorded reward is altered mathematically by this display rule.",
        r"\section{Historical overview}",
        r"\begin{longtable}{@{}p{.14\linewidth}p{.15\linewidth}rrr@{}}",
        r"\toprule",
        r"\textbf{Family} & \textbf{Agent} & \shortstack{Raw operating\\reward} & \shortstack{Raw\\cost} & \shortstack{Effective\\cost} \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        r"\textbf{Family} & \textbf{Agent} & \shortstack{Raw operating\\reward} & \shortstack{Raw\\cost} & \shortstack{Effective\\cost} \\",
        r"\midrule",
        r"\endhead",
    ]
    for run in runs:
        lines.append(
            " & ".join(
                (
                    _latex_prose(run.family_label),
                    _latex_prose(run.agent),
                    _format_number(run.totals["raw_operating_reward"]),
                    _format_number(run.totals["safety_cost"]),
                    _format_effective_cost(run.totals["safety_cost"]),
                )
            )
            + r" \\"
        )
    lines.extend((r"\bottomrule", r"\end{longtable}"))
    lines.extend(
        (
            r"\paragraph{Native returned reward (separate table).} This recorded aggregate is shown separately from operating reward and costs.",
            r"\begin{longtable}{@{}p{.25\linewidth}p{.25\linewidth}r@{}}",
            r"\toprule",
            r"\textbf{Family} & \textbf{Agent} & \textbf{Native returned reward} \\",
            r"\midrule",
            r"\endfirsthead",
            r"\toprule",
            r"\textbf{Family} & \textbf{Agent} & \textbf{Native returned reward} \\",
            r"\midrule",
            r"\endhead",
        )
    )
    for run in runs:
        lines.append(
            " & ".join(
                (
                    _latex_prose(run.family_label),
                    _latex_prose(run.agent),
                    _format_number(run.totals["native_returned_reward"]),
                )
            )
            + r" \\"
        )
    lines.extend((r"\bottomrule", r"\end{longtable}"))

    lines.append(r"\section{Review summary}")
    for item in review["introduction"]:
        lines.append(rf"\paragraph{{}} {_latex_prose(item)}")
    lines.append(r"\subsection*{Methodology}")
    lines.append(r"\begin{itemize}")
    for item in _corrected_methodology(review):
        lines.append(rf"\item {_latex_prose(item)}")
    lines.extend((r"\end{itemize}", r"\subsection*{Limitations}", r"\begin{itemize}"))
    for item in review["limitations"]:
        lines.append(rf"\item {_latex_prose(item)}")
    lines.extend(
        (
            r"\end{itemize}",
            r"\paragraph{UC plot timing.} For a decision at time \(t\), dispatch is stored in outgoing state index \(t+1\) and serves demand \(D_t\); this is a state-recording convention, not a dispatch lag. The aligned historical plots use \(D^{\mathrm{forecast}}_{t,0}\), the first forecast row \texttt{D\_forecast[0]} from each state's JSON \texttt{renderer\_projection}. They pass no environment, audit-only realized series, or later forecast rows to the renderer; \texttt{timing=served\_period} aligns consecutive states. These are realigned historical traces, not reruns.",
        )
    )

    for family_key, content in review["families"].items():
        normalized_family = validated._key(family_key)
        family_runs = grouped.get(normalized_family, [])
        if not family_runs:
            raise validated.ReportInputError(f"No validated runs for reviewed family {family_key!r}.")
        equation, equation_note = _FAMILY_EQUATIONS[normalized_family]
        family_label = family_runs[0].family_label
        lines.extend((r"\clearpage", rf"\section{{{_latex_prose(family_label)}}}"))
        description = _corrected_family_description(normalized_family, content["description"])
        lines.append(rf"\textbf{{Observed setup.}} {_latex_prose(description)}")
        lines.append(r"\subsection*{Audit equation excerpt}")
        lines.append(r"\begin{equation*}")
        lines.append(equation)
        lines.append(r"\end{equation*}")
        trusted_citation = _FAMILY_CITATIONS.get(normalized_family, "")
        lines.append(rf"\textit{{{_latex_prose(equation_note)}}} {trusted_citation}")
        if normalized_family == "gridstorage":
            lines.append(
                r"\textbf{Pre-fix evidence note (2026-10-05).} The historical trace includes negative state of charge with zero reported bound cost under the checker defect described in the review. The checker update is implemented separately; no post-fix numerical rerun is included here."
            )
        if normalized_family == "unitcommitment":
            lines.append(
                r"\textbf{Pre-fix evidence note (2026-10-05).} The historical random policy contains fractional commitment values. The binary-commitment update is implemented separately; these numbers do not represent a post-fix rerun."
            )
        lines.append(r"\subsection*{Hand checks}")
        lines.append(r"\begin{itemize}")
        for item in content["checks"]:
            lines.append(rf"\item {_latex_prose(item)}")
        lines.append(r"\end{itemize}")
        lines.append(r"\subsection*{Findings}")
        lines.append(r"\begin{itemize}")
        for item in content["findings"]:
            lines.append(rf"\item {_latex_prose(item)}")
        lines.append(r"\end{itemize}")
        lines.append(rf"\textbf{{Historical verdict.}} {_latex_prose(content['verdict'])}")

        lines.append(r"\subsection*{Run-by-run records}")
        for run in family_runs:
            trace_relative, trace_hash, config_relative, config_file_hash, canonical_config_hash = run_asset_info[id(run)]
            lines.append(rf"\subsubsection*{{{_latex_prose(run.agent)}}}")
            lines.append(
                rf"\href{{{trace_relative}}}{{Raw numerical trace}} (SHA-256 {_tex_code(trace_hash)}); "
                rf"\href{{{config_relative}}}{{source configuration}} "
                rf"(file SHA-256 {_tex_code(config_file_hash)}; canonical JSON SHA-256 {_tex_code(canonical_config_hash)})."
            )
            if validated._uses_forecasts(run.trace) is None:
                forecast_status = "not recorded"
            else:
                forecast_status = str(validated._uses_forecasts(run.trace)).lower()
            lines.append(rf"Forecast metadata: \texttt{{uses\_forecasts={forecast_status}}}.")
            lines.append(r"\paragraph{Transition metrics}")
            lines.append(_render_numerical_table(run))
            lines.append(r"\paragraph{Policy action coordinates}")
            lines.append(r"Each coordinate is a separate row so high-dimensional actions remain readable.")
            lines.append(_render_action_table(run))
            lines.append(_render_figure_block(run, asset_paths, figure_notes))

    lines.extend((r"\clearpage", r"\section{References}", _review_citation_block(review), r"\end{document}"))
    return "\n".join(lines) + "\n"


def build_latex_report(
    *,
    root: Path,
    data_dir: Path,
    review_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    root = root.resolve()
    data_dir = data_dir.resolve()
    review_path = review_path.resolve()
    output_dir = output_dir.resolve()
    manifest_path = data_dir / "manifest.json"
    if output_dir.exists():
        raise validated.ReportInputError(
            f"Refusing to overwrite existing output directory: {output_dir}"
        )
    if not manifest_path.is_file():
        raise validated.ReportInputError(f"Historical v5 manifest is missing: {manifest_path}")
    if not review_path.is_file():
        raise validated.ReportInputError(f"Historical review is missing: {review_path}")

    manifest = validated._load_json(manifest_path, "historical v5 runner manifest")
    if not isinstance(manifest, Mapping):
        raise validated.ReportInputError("Historical manifest root must be an object.")
    report_id = validated._lookup(manifest, ("report_id",))
    if report_id != HISTORICAL_REPORT_ID:
        raise validated.ReportInputError(
            f"Expected final historical dataset {HISTORICAL_REPORT_ID!r}; found {report_id!r}."
        )
    runs = validated._normalize_runs(manifest, root, data_dir)
    review = validated._read_review(review_path)
    if str(review["date"]) != HISTORICAL_EVIDENCE_DATE:
        raise validated.ReportInputError(
            f"Expected the 2026-10-05 historical review; found {review['date']!r}."
        )
    validated._validate_review_coverage(review, runs)
    missing_equations = {
        run.family_key for run in runs if run.family_key not in _FAMILY_EQUATIONS
    }
    if missing_equations:
        raise validated.ReportInputError(
            f"No mathematical audit equation is defined for: {sorted(missing_equations)}."
        )

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".latex-report-", dir=output_dir.parent) as temp_root:
        stage_dir = Path(temp_root) / output_dir.name
        stage_dir.mkdir()
        manifest_hash = _copy_verified(manifest_path, stage_dir / "source" / "manifest.json")
        review_hash = _copy_verified(review_path, stage_dir / "source" / "review.json")
        run_asset_info = {id(run): _run_assets(run, stage_dir) for run in runs}
        asset_paths, figure_notes = _bundle_figure_assets(runs, stage_dir)
        tex = _render_latex(
            review,
            runs,
            asset_paths,
            figure_notes,
            run_asset_info,
            manifest_hash,
            review_hash,
        )
        tex_path = stage_dir / "report.tex"
        tex_path.write_text(tex, encoding="utf-8", newline="\n")
        if len(re.findall(r"\\includegraphics\[", tex)) != validated.EXPECTED_FIGURES:
            raise validated.ReportInputError("LaTeX source does not include all 90 figure assets exactly once.")
        if len(list((stage_dir / "figures").glob("*.png"))) != validated.EXPECTED_FIGURES:
            raise validated.ReportInputError("Portable figure directory does not contain exactly 90 PNGs.")
        if list(stage_dir.glob("*.pdf")):
            raise validated.ReportInputError("PDF output is not part of this exporter.")
        os.replace(stage_dir, output_dir)

    return {
        "report_tex": output_dir / "report.tex",
        "figures": validated.EXPECTED_FIGURES,
        "traces": len(runs),
        "configs": len(runs),
        "realigned_uc_figures": 10,
        "unchanged_historical_figures": 80,
        "pdf_created": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root (default: inferred from this file).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("output") / HISTORICAL_REPORT_ID / "data",
        help="Historical v5 data directory containing manifest.json.",
    )
    parser.add_argument(
        "--review",
        type=Path,
        default=Path("output") / "easiest_agent_report_2026-10-05" / "review.json",
        help="Unmodified 2026-10-05 historical review JSON.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output") / "latex" / "easiest_agent_report_2026-10-07",
        help="New portable report directory; existing directories are never overwritten.",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()

    def from_root(path: Path) -> Path:
        return path.resolve() if path.is_absolute() else (root / path).resolve()

    try:
        result = build_latex_report(
            root=root,
            data_dir=from_root(args.data_dir),
            review_path=from_root(args.review),
            output_dir=from_root(args.output_dir),
        )
    except validated.ReportInputError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"LaTeX source: {result['report_tex']}")
    print(
        f"Figures: {result['figures']} ({result['unchanged_historical_figures']} copied unchanged, "
        f"{result['realigned_uc_figures']} UC plots realigned from historical traces)"
    )
    print(f"Raw traces linked: {result['traces']} | PDFs created: no")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
