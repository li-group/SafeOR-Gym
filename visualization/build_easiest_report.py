#!/usr/bin/env python
"""Build the easiest-agent evidence report from runner-produced JSON and PNGs.

This module deliberately imports no SafeOR-Gym code. It treats the manifest,
review, traces, and figures as evidence and refuses to fill missing values.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import re
import sys
import unicodedata
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import quote

from PIL import Image as PILImage


REPORT_ID = "easiest_agent_report_2026-10-05"
EXPECTED_FAMILIES = 9
EXPECTED_RUNS = 18
EXPECTED_TRANSITIONS_PER_RUN = 3
EXPECTED_STEPS_PER_RUN_FIGURES = 4
EXPECTED_FIGURES = EXPECTED_RUNS * (1 + EXPECTED_STEPS_PER_RUN_FIGURES)

FAMILY_FIELDS = ("family", "family_id", "environment_family", "domain", "environment")
AGENT_FIELDS = ("agent", "agent_id", "agent_name", "policy", "method", "controller", "variant")
CONFIG_FIELDS = ("source_config_path", "config_path", "config_file", "source_config", "config")
TRACE_FIELDS = (
    "numerical_trace_path",
    "numerical_trace_file",
    "trace_path",
    "trace_file",
    "numerical_trace",
    "trace",
)


class ReportInputError(RuntimeError):
    """An input is absent, ambiguous, or not sufficient to build the report."""


@dataclass
class StepFact:
    label: str
    raw_operating_reward: float
    safety_cost: float
    native_returned_reward: float
    action: list[tuple[str, float]]
    raw: Mapping[str, Any]


@dataclass
class FigureRef:
    path: Path
    role: str
    time_label: str | None = None
    source_label: str | None = None
    number: int = 0


@dataclass
class RunRecord:
    family_key: str
    family_label: str
    agent: str
    agent_kind: str
    config_path: Path
    trace_path: Path
    trace: Any
    steps: list[StepFact]
    summary: FigureRef
    snapshots: list[FigureRef]
    source: Mapping[str, Any]

    @property
    def totals(self) -> dict[str, float]:
        return {
            "raw_operating_reward": math.fsum(s.raw_operating_reward for s in self.steps),
            "safety_cost": math.fsum(s.safety_cost for s in self.steps),
            "native_returned_reward": math.fsum(s.native_returned_reward for s in self.steps),
        }


def _key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).casefold())


def _lookup(mapping: Any, names: Iterable[str], default: Any = None) -> Any:
    if not isinstance(mapping, Mapping):
        return default
    direct = {_key(k): v for k, v in mapping.items()}
    for name in names:
        wanted = _key(name)
        if wanted in direct:
            return direct[wanted]
    return default


def _as_name(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, Mapping):
        for field in ("display_name", "name", "label", "id", "key", "type"):
            candidate = _lookup(value, (field,))
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip()
    return None


def _iter_items(value: Any) -> list[tuple[str | None, Any]]:
    if isinstance(value, Mapping):
        return [(str(k), v) for k, v in value.items()]
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [(None, v) for v in value]
    return []


def _walk_mappings(value: Any, prefix: tuple[str, ...] = ()) -> Iterable[tuple[tuple[str, ...], Any]]:
    if isinstance(value, Mapping):
        yield prefix, value
        for key, child in value.items():
            yield from _walk_mappings(child, prefix + (str(key),))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for index, child in enumerate(value):
            yield from _walk_mappings(child, prefix + (str(index),))


def _walk_values(value: Any, prefix: tuple[str, ...] = ()) -> Iterable[tuple[tuple[str, ...], Any]]:
    """Walk containers and scalar leaves so direct string-valued figure paths are visible."""
    yield prefix, value
    if isinstance(value, Mapping):
        for key, child in value.items():
            yield from _walk_values(child, prefix + (str(key),))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for index, child in enumerate(value):
            yield from _walk_values(child, prefix + (str(index),))


def _path_value(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, Mapping):
        candidate = _lookup(value, ("path", "relative_path", "file", "filename", "source"))
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return None


def _find_path_ref(run: Mapping[str, Any], aliases: Sequence[str], hint: str) -> str | None:
    value = _lookup(run, aliases)
    direct = _path_value(value)
    if direct:
        return direct
    artifacts = _lookup(run, ("artifacts",))
    if isinstance(artifacts, Mapping):
        direct = _path_value(_lookup(artifacts, aliases))
        if direct:
            return direct
        for artifact_key, artifact_value in artifacts.items():
            if hint in _key(artifact_key):
                direct = _path_value(artifact_value)
                if direct:
                    return direct
    for path, mapping in _walk_mappings(run):
        if not path:
            continue
        joined = " ".join(path).casefold()
        if hint not in joined:
            continue
        candidate = _path_value(mapping)
        if candidate:
            return candidate
        for k, v in mapping.items():
            if hint in str(k).casefold():
                candidate = _path_value(v)
                if candidate:
                    return candidate
    return None


def _resolve_path(raw: str, root: Path, data_dir: Path, *, description: str) -> Path:
    candidate = Path(raw).expanduser()
    if candidate.is_absolute():
        possibilities = [candidate]
    else:
        possibilities = []
        if candidate.parts and candidate.parts[0].casefold() in {"data", "figures"}:
            possibilities.append(data_dir / Path(*candidate.parts[1:]))
        possibilities.extend((data_dir / candidate, root / candidate))
    outside_files: list[Path] = []
    for path in possibilities:
        resolved = path.resolve()
        if resolved.is_file():
            try:
                resolved.relative_to(data_dir.resolve())
            except ValueError:
                outside_files.append(resolved)
                continue
            return resolved
    if outside_files:
        raise ReportInputError(
            f"{description} resolves outside the selected data directory {data_dir}; "
            f"refusing to mix runner versions: {outside_files}"
        )
    raise ReportInputError(f"{description} file does not exist: {raw!r}; tried {possibilities}")


def _family_runs(manifest: Mapping[str, Any]) -> list[tuple[str | None, str | None, Any]]:
    """Accept either an explicit runs list or family -> agent/run mappings."""
    for run_key in ("runs", "episodes", "agent_runs", "results"):
        value = _lookup(manifest, (run_key,))
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            return [(None, None, item) for item in value]

    family_section = _lookup(manifest, ("families", "environments", "domains"))
    if isinstance(family_section, Mapping):
        collected: list[tuple[str | None, str | None, Any]] = []
        for family_key, family_value in family_section.items():
            if not isinstance(family_value, Mapping):
                continue
            entries = _lookup(family_value, ("runs", "episodes", "agent_runs"))
            if entries is not None:
                collected.extend((str(family_key), None, run) for _, run in _iter_items(entries))
                continue
            agents = _lookup(family_value, ("agents", "policies", "methods"))
            if agents is not None:
                for agent_key, agent_value in _iter_items(agents):
                    nested = _lookup(agent_value, ("runs", "episodes"))
                    if nested is not None:
                        collected.extend((str(family_key), agent_key, run) for _, run in _iter_items(nested))
                    elif isinstance(agent_value, Mapping):
                        collected.append((str(family_key), agent_key, agent_value))
        if collected:
            return collected
    raise ReportInputError("Manifest must contain a runs array or a families mapping with runs/agents.")


def _uses_forecasts(trace: Any) -> bool | None:
    metadata = _lookup(trace, ("metadata",), {})
    agent_metadata = _lookup(trace, ("agent",), {})
    for owner in (trace, metadata, agent_metadata):
        value = _lookup(owner, ("uses_forecasts",))
        if isinstance(value, bool):
            return value
    return None


def _agent_kind(label: str, trace: Any) -> str:
    value = _key(label)
    if "random" in value:
        return "random"
    if "optimization" in value or value == "opt":
        return "forecastopt" if _uses_forecasts(trace) is True else "optimization"
    if "forecast" in value and ("opt" in value or "linear" in value):
        return "forecastopt"
    if value in {"forecastopt", "forecastoptimization", "linearforecastoptimizationagent"}:
        return "forecastopt"
    raise ReportInputError(
        f"Cannot classify agent {label!r}; expected a random or optimization run."
    )


def _number(value: Any, *, field: str, step_label: str) -> float:
    if isinstance(value, bool):
        raise ReportInputError(f"{field} for {step_label} is boolean, not numeric.")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ReportInputError(f"{field} for {step_label} is not numeric: {value!r}") from exc
    if not math.isfinite(number):
        raise ReportInputError(f"{field} for {step_label} is not finite: {value!r}")
    return number


def _find_in_record(record: Mapping[str, Any], names: Sequence[str]) -> tuple[Any, str | None]:
    containers = (record, _lookup(record, ("metrics",), {}), _lookup(record, ("info",), {}))
    for name in names:
        for container in containers:
            value = _lookup(container, (name,), default=None)
            if value is not None:
                if isinstance(container, Mapping):
                    for key in container:
                        if _key(key) == _key(name):
                            return value, str(key)
                return value, name
    return None, None


def _action_coordinates(value: Any, label: str) -> list[tuple[str, float]]:
    if isinstance(value, Mapping):
        coordinates = []
        for key, item in value.items():
            if isinstance(item, (Mapping, list, tuple)):
                raise ReportInputError(f"Nested policy action for {label}; expected a flat vector.")
            coordinates.append((str(key), _number(item, field="policy action coordinate", step_label=label)))
        if not coordinates:
            raise ReportInputError(f"Policy action is empty for {label}.")
        return coordinates
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        if not value:
            raise ReportInputError(f"Policy action is empty for {label}.")
        return [
            (f"a[{index}]", _number(item, field="policy action coordinate", step_label=label))
            for index, item in enumerate(value)
        ]
    return [("a[0]", _number(value, field="policy action coordinate", step_label=label))]


def _trace_step_records(trace: Any) -> list[Any]:
    if isinstance(trace, Sequence) and not isinstance(trace, (str, bytes, bytearray)):
        return list(trace)
    if isinstance(trace, Mapping):
        for name in ("steps", "transitions", "records", "step_metrics", "numerical_steps"):
            records = _lookup(trace, (name,))
            if isinstance(records, Sequence) and not isinstance(records, (str, bytes, bytearray)):
                return list(records)
    raise ReportInputError("Numerical trace must contain a steps/transitions/records array.")


def _validate_completed_trace(source: Mapping[str, Any], trace: Any, steps: list[StepFact], family: str, agent: str) -> None:
    if len(steps) != EXPECTED_TRANSITIONS_PER_RUN:
        raise ReportInputError(
            f"{family}/{agent}: expected exactly {EXPECTED_TRANSITIONS_PER_RUN} completed transition records; found {len(steps)}."
        )
    trace_metadata = _lookup(trace, ("metadata",), {})
    for owner in (source, trace, trace_metadata):
        completed = _lookup(owner, ("completed", "complete", "run_completed"))
        if completed is False:
            raise ReportInputError(f"{family}/{agent}: runner marks this trace incomplete.")
        status = _lookup(owner, ("completion_status", "run_status", "status"))
        if isinstance(status, str):
            normalized = _key(status)
            if normalized in {"running", "incomplete", "failed", "error", "aborted"}:
                raise ReportInputError(f"{family}/{agent}: runner status is {status!r}, not completed.")
            if normalized and normalized not in {"completed", "complete", "success", "succeeded", "finished", "done", "ok"}:
                raise ReportInputError(f"{family}/{agent}: unrecognized completion status {status!r}.")
    final = steps[-1].raw
    terminal_values = [
        _lookup(final, (name,))
        for name in ("done", "terminated", "truncated")
    ]
    known_terminal_values = [value for value in terminal_values if isinstance(value, bool)]
    if known_terminal_values and not any(known_terminal_values):
        raise ReportInputError(f"{family}/{agent}: final transition is explicitly nonterminal.")


def _extract_steps(trace: Any) -> list[StepFact]:
    records = _trace_step_records(trace)
    facts: list[StepFact] = []
    for ordinal, item in enumerate(records):
        if not isinstance(item, Mapping):
            raise ReportInputError(f"Trace step {ordinal} must be an object.")
        explicit_time = _lookup(item, ("time_label", "time", "t", "step", "step_index", "index"))
        label = f"t={explicit_time}" if explicit_time is not None else f"step {ordinal}"

        raw_value, _ = _find_in_record(
            item,
            ("raw_operating_reward", "operating_reward", "operating_reward_raw", "raw_reward"),
        )
        cost_value, _ = _find_in_record(item, ("safety_cost", "constraint_cost", "cost"))
        native_value, _ = _find_in_record(
            item,
            ("raw_api_return", "native_returned_reward", "returned_reward", "environment_returned_reward"),
        )
        action_value, action_source = _find_in_record(
            item,
            ("declared_action", "policy_action", "action", "raw_action", "normalized_action", "normalised_action", "agent_action"),
        )
        if raw_value is None or cost_value is None or native_value is None or action_value is None:
            missing = [
                name
                for name, value in (
                    ("raw operating reward", raw_value),
                    ("safety cost", cost_value),
                    ("native returned reward", native_value),
                    ("policy action coordinates", action_value),
                )
                if value is None
            ]
            raise ReportInputError(f"Trace {label} is missing required fields: {', '.join(missing)}.")
        facts.append(
            StepFact(
                label=label,
                raw_operating_reward=_number(raw_value, field="raw operating reward", step_label=label),
                safety_cost=_number(cost_value, field="safety cost", step_label=label),
                native_returned_reward=_number(native_value, field="native returned reward", step_label=label),
                action=_action_coordinates(action_value, label),
                raw=item,
            )
        )
    if not facts:
        raise ReportInputError("Numerical trace has no step rows.")
    return facts


def _classify_figure(path: tuple[str, ...], raw_path: str, value: Any) -> tuple[str | None, str | None]:
    context = " ".join(path).casefold()
    filename = Path(raw_path).stem.casefold()
    role_hint = " ".join(
        str(_lookup(value, ("role", "kind", "type", "label", "name"), ""))
        for _ in (0,)
    ).casefold()
    hint = f"{context} {filename} {role_hint}"
    if "summary" in hint or "overview" in hint:
        return "summary", None
    match = re.search(r"(?:step|snapshot|frame|state)[_-]?(\d+)", hint)
    if any(part in hint for part in ("step", "snapshot", "frame", "state")):
        index = match.group(1) if match else None
        time_value = _lookup(value, ("time_label", "time", "t", "step", "step_index", "index"))
        if time_value is not None:
            return "step", str(time_value)
        return "step", index
    return None, None


def _dedupe_figures(items: list[tuple[str, str, str | None, str | None]]) -> list[tuple[str, str, str | None, str | None]]:
    result: list[tuple[str, str, str | None, str | None]] = []
    seen: set[str] = set()
    for item in items:
        if item[0] not in seen:
            seen.add(item[0])
            result.append(item)
    return result


def _time_sort(value: str | None) -> tuple[int, float | str]:
    if value is None:
        return (1, "")
    try:
        return (0, float(value))
    except ValueError:
        return (1, value)


def _collect_figures(run: Mapping[str, Any]) -> tuple[list[tuple[str, str, str | None, str | None]], list[tuple[str, str, str | None, str | None]]]:
    summaries: list[tuple[str, str, str | None, str | None]] = []
    steps: list[tuple[str, str, str | None, str | None]] = []
    found: set[str] = set()
    for path, node in _walk_values(run):
        if isinstance(node, Mapping):
            raw = _path_value(node)
            if raw and Path(raw).suffix.casefold() in {".png", ".jpg", ".jpeg", ".webp"}:
                role, time_label = _classify_figure(path, raw, node)
                if role:
                    found.add(raw)
                    (summaries if role == "summary" else steps).append((raw, role, time_label, ".".join(path)))
        elif isinstance(node, str) and Path(node).suffix.casefold() in {".png", ".jpg", ".jpeg", ".webp"}:
            role, time_label = _classify_figure(path, node, None)
            if role and node not in found:
                found.add(node)
                (summaries if role == "summary" else steps).append((node, role, time_label, ".".join(path)))
    summaries = _dedupe_figures(summaries)
    steps = _dedupe_figures(steps)
    if len(summaries) != 1 or len(steps) != EXPECTED_STEPS_PER_RUN_FIGURES:
        raise ReportInputError(
            "Each run must identify exactly one summary figure and four step/snapshot figures; "
            f"found {len(summaries)} summary and {len(steps)} step images."
        )
    steps.sort(key=lambda entry: (_time_sort(entry[2]), entry[0]))
    return summaries, steps


def _load_json(path: Path, label: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReportInputError(f"Cannot read {label} JSON at {path}: {exc}") from exc


def _read_review(path: Path) -> Mapping[str, Any]:
    review = _load_json(path, "review")
    if not isinstance(review, Mapping):
        raise ReportInputError("review.json root must be an object.")
    required = ("title", "date", "introduction", "methodology", "limitations", "references", "families")
    missing = [key for key in required if _lookup(review, (key,)) is None]
    if missing:
        raise ReportInputError(f"review.json is missing required keys: {', '.join(missing)}")
    if not isinstance(review["families"], Mapping):
        raise ReportInputError("review.json families must be an object keyed by manifest family ID.")
    for key in ("introduction", "methodology", "limitations", "references"):
        if not isinstance(review[key], list):
            raise ReportInputError(f"review.json {key} must be an array.")
    for family, content in review["families"].items():
        if not isinstance(content, Mapping):
            raise ReportInputError(f"review.json family {family!r} must be an object.")
        for key in ("description", "checks", "findings", "verdict"):
            if key not in content:
                raise ReportInputError(f"review.json family {family!r} is missing {key!r}.")
        if not all(isinstance(content[key], list) for key in ("checks", "findings")):
            raise ReportInputError(f"review.json family {family!r} checks/findings must be arrays.")
        if not content["checks"]:
            raise ReportInputError(f"review.json family {family!r} has no completed checks yet.")
        if not content["findings"]:
            raise ReportInputError(f"review.json family {family!r} has no completed findings yet.")
        verdict = str(content["verdict"]).strip().casefold()
        if (
            verdict in {"audit in progress", "in progress", "pending", "tbd"}
            or verdict.startswith(("awaiting ", "pending ", "in progress"))
        ):
            raise ReportInputError(f"review.json family {family!r} is still marked in progress.")
    for index, reference in enumerate(review["references"]):
        if not isinstance(reference, Mapping) or not all(k in reference for k in ("label", "citation", "url")):
            raise ReportInputError(f"review.json reference {index} must have label, citation, and url.")
    return review


def _normalize_runs(manifest: Mapping[str, Any], root: Path, data_dir: Path) -> list[RunRecord]:
    raw_runs = _family_runs(manifest)
    records: list[RunRecord] = []
    for family_hint, agent_hint, raw in raw_runs:
        if not isinstance(raw, Mapping):
            raise ReportInputError("Each manifest run must be an object.")
        family_value = _lookup(raw, FAMILY_FIELDS)
        family_label = _as_name(family_value) or family_hint
        agent_value = _lookup(raw, AGENT_FIELDS)
        agent = _as_name(agent_value) or agent_hint
        if not family_label or not agent:
            raise ReportInputError(f"Run must identify family and agent; found family={family_label!r}, agent={agent!r}.")
        family_key = _key(family_label)

        config_ref = _find_path_ref(raw, CONFIG_FIELDS, "config")
        trace_ref = _find_path_ref(raw, TRACE_FIELDS, "trace")
        if not config_ref:
            raise ReportInputError(f"{family_label}/{agent}: source config path is missing.")
        if not trace_ref:
            raise ReportInputError(f"{family_label}/{agent}: numerical trace path is missing.")
        config_path = _resolve_path(config_ref, root, data_dir, description=f"{family_label}/{agent} source config")
        trace_path = _resolve_path(trace_ref, root, data_dir, description=f"{family_label}/{agent} numerical trace")
        trace = _load_json(trace_path, f"{family_label}/{agent} numerical trace")
        agent_kind = _agent_kind(agent, trace)
        steps = _extract_steps(trace)
        _validate_completed_trace(raw, trace, steps, family_label, agent)
        summaries, snapshots = _collect_figures(raw)
        summary_path = _resolve_path(summaries[0][0], root, data_dir, description=f"{family_label}/{agent} summary figure")
        summary = FigureRef(summary_path, "summary", source_label=summaries[0][3])
        snapshot_refs: list[FigureRef] = []
        for image_raw, _, image_time, image_source in snapshots:
            image_path = _resolve_path(image_raw, root, data_dir, description=f"{family_label}/{agent} step figure")
            label = image_time
            if label is None:
                match = re.search(r"(?:step|snapshot|frame|state)[_-]?(\d+)", Path(image_raw).stem.casefold())
                label = match.group(1) if match else None
            if label is None:
                raise ReportInputError(
                    f"Step figure {image_raw!r} has no explicit time/step label in the manifest or filename."
                )
            snapshot_refs.append(FigureRef(image_path, "step", time_label=label, source_label=image_source))
        snapshot_times = [figure.time_label for figure in snapshot_refs]
        if len(set(snapshot_times)) != EXPECTED_STEPS_PER_RUN_FIGURES:
            raise ReportInputError(f"{family_label}/{agent}: snapshot captions do not identify four distinct times: {snapshot_times}.")
        records.append(
            RunRecord(
                family_key=family_key,
                family_label=family_label,
                agent=agent,
                agent_kind=agent_kind,
                config_path=config_path,
                trace_path=trace_path,
                trace=trace,
                steps=steps,
                summary=summary,
                snapshots=snapshot_refs,
                source=raw,
            )
        )

    if len(records) != EXPECTED_RUNS:
        raise ReportInputError(f"Expected {EXPECTED_RUNS} runs, found {len(records)}.")
    families: dict[str, list[RunRecord]] = {}
    for run in records:
        families.setdefault(run.family_key, []).append(run)
    if len(families) != EXPECTED_FAMILIES:
        raise ReportInputError(f"Expected {EXPECTED_FAMILIES} families, found {len(families)}: {sorted(families)}")
    for family, family_records in families.items():
        kinds = [run.agent_kind for run in family_records]
        if (
            len(family_records) != 2
            or kinds.count("random") != 1
            or sum(kind in {"forecastopt", "optimization"} for kind in kinds) != 1
        ):
            raise ReportInputError(
                f"Family {family!r} must have exactly one random and one optimization run; found {kinds}."
            )
    records.sort(key=lambda run: (run.family_label.casefold(), 0 if run.agent_kind == "random" else 1))
    figure_number = 0
    for run in records:
        for figure in [run.summary, *run.snapshots]:
            figure_number += 1
            figure.number = figure_number
            _validate_image(figure.path)
    if figure_number != EXPECTED_FIGURES:
        raise ReportInputError(f"Expected {EXPECTED_FIGURES} report figures, found {figure_number}.")
    unique_figure_paths = {
        figure.path
        for run in records
        for figure in [run.summary, *run.snapshots]
    }
    if len(unique_figure_paths) != EXPECTED_FIGURES:
        raise ReportInputError(
            f"Expected {EXPECTED_FIGURES} distinct runner figure files, found {len(unique_figure_paths)}."
        )
    return records


def _validate_image(path: Path) -> tuple[int, int]:
    try:
        with PILImage.open(path) as im:
            im.verify()
        with PILImage.open(path) as im:
            return im.size
    except Exception as exc:
        raise ReportInputError(f"Figure is not a readable raster image: {path}: {exc}") from exc


def _family_content(review: Mapping[str, Any], family_key: str) -> Mapping[str, Any]:
    for key, value in review["families"].items():
        if _key(key) == family_key:
            return value
    raise ReportInputError(
        f"review.json has no family entry matching {family_key!r}; family keys must match manifest IDs."
    )


def _material_bug_findings(family_key: str, content: Mapping[str, Any]) -> list[str]:
    """Surface reviewer-identified Grid Storage SOC accounting defects prominently."""
    if _key(family_key) != "gridstorage":
        return []
    findings = content.get("findings", [])
    if not isinstance(findings, list):
        return []
    material: list[str] = []
    for finding in findings:
        text = str(finding)
        normalized = _key(text)
        names_soc = "soc" in normalized or "stateofcharge" in normalized
        identifies_zero_cost_bug = any(
            token in normalized
            for token in ("safetyaccountingdefect", "skipssocboundchecks", "reportedcost0")
        )
        if names_soc and identifies_zero_cost_bug:
            material.append(text)
    return material


def _validate_review_coverage(review: Mapping[str, Any], runs: list[RunRecord]) -> None:
    run_keys = {r.family_key for r in runs}
    review_keys = {_key(k) for k in review["families"]}
    if run_keys != review_keys:
        raise ReportInputError(
            f"review.json family coverage differs from manifest. Missing={sorted(run_keys-review_keys)}, "
            f"extra={sorted(review_keys-run_keys)}"
        )


def _format_number(value: float) -> str:
    return repr(float(value))


def _format_pdf_number(value: float) -> str:
    """Compact PDF typography; source JSON and HTML retain full float precision."""
    return format(float(value), ".8g")


def _ascii_pdf(text: Any) -> str:
    source = str(text)
    replacements = {
        "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2212": "-",
        "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2026": "...",
        "\u2192": "->", "\u2264": "<=", "\u2265": ">=", "\u00d7": "x",
    }
    for old, new in replacements.items():
        source = source.replace(old, new)
    return unicodedata.normalize("NFKD", source).encode("cp1252", "replace").decode("cp1252")


def _p(text: Any, style: ParagraphStyle) -> Paragraph:
    return Paragraph(html.escape(_ascii_pdf(text)).replace("\n", "<br/>"), style)


def _review_lines(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    return [str(value)] if value not in (None, "") else []


def _display_path(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _source_paths_paragraph(run: RunRecord, root: Path, style: ParagraphStyle) -> Paragraph:
    config = html.escape(_ascii_pdf(f"Source config: {_display_path(run.config_path, root)}"))
    trace = html.escape(_ascii_pdf(f"Numerical trace: {_display_path(run.trace_path, root)}"))
    return Paragraph(f"{config}<br/>{trace}", style)


def _forecast_metadata_label(run: RunRecord) -> str:
    value = _uses_forecasts(run.trace)
    return "true" if value is True else "false" if value is False else "not declared"


def _html_relative(path: Path, html_dir: Path) -> str:
    import os
    relative = Path(os.path.relpath(path, html_dir)).as_posix()
    return quote(relative, safe="/._-()")


def _action_text(action: list[tuple[str, float]], *, compact: bool = False) -> str:
    format_value = _format_pdf_number if compact else _format_number
    return "  ".join(f"{name}={format_value(value)}" for name, value in action)


def _trace_access(trace: Any) -> tuple[list[str], list[str]]:
    if not isinstance(trace, Mapping):
        return [], []
    agent: set[str] = set()
    privileged: set[str] = set()
    privileged_tokens = ("privileged", "auditor", "groundtruth", "oracle", "futuretruth")
    agent_tokens = ("observation", "agentinput", "visibleinput")
    for path, node in _walk_mappings(trace):
        if not isinstance(node, Mapping):
            continue
        for key in node:
            field = str(key)
            segments = (*path, field)
            flagged = next(
                (index for index, part in enumerate(segments) if any(token in _key(part) for token in privileged_tokens)),
                None,
            )
            if flagged is not None:
                selected = segments[: flagged + 1]
                normalized = tuple("*" if part.isdigit() else part for part in selected)
                privileged.add(".".join(normalized))
            elif any(token in _key(field) for token in agent_tokens):
                normalized = tuple("*" if part.isdigit() else part for part in segments)
                agent.add(".".join(normalized))
    explicit_agent = _lookup(trace, ("agent_visible_fields", "agent_visible_inputs", "policy_inputs"))
    explicit_privileged = _lookup(trace, ("privileged_fields", "auditor_only_fields", "auditor_data"))
    if isinstance(explicit_agent, list):
        agent = {str(v) for v in explicit_agent}
    if isinstance(explicit_privileged, list):
        privileged = {str(v) for v in explicit_privileged}
    return sorted(agent), sorted(privileged)


def _summary_for_html(run: RunRecord) -> str:
    totals = run.totals
    return (
        f"Steps: {len(run.steps)}; summed raw operating reward: {_format_number(totals['raw_operating_reward'])}; "
        f"summed safety cost: {_format_number(totals['safety_cost'])}; "
        f"summed native returned reward: {_format_number(totals['native_returned_reward'])}."
    )


def build_html(review: Mapping[str, Any], runs: list[RunRecord], root: Path, output_dir: Path) -> str:
    """Return accessible HTML with every figure linked at its original resolution."""
    families: dict[str, list[RunRecord]] = {}
    for run in runs:
        families.setdefault(run.family_key, []).append(run)
    page_title = str(review["title"])
    date_text = str(review["date"])
    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        f"<title>{html.escape(page_title)}</title>",
        "<style>"
        ":root{color-scheme:light;--ink:#183047;--blue:#246b8e;--pale:#eaf2f6;--line:#d4dee5}"
        "*{box-sizing:border-box}body{margin:0;background:#f5f8fa;color:var(--ink);font:16px/1.5 system-ui,Segoe UI,Arial,sans-serif}"
        "header{background:var(--ink);color:white;padding:2rem max(4vw,1rem)}header h1{margin:.15rem 0;font-size:2rem}"
        "main{max-width:1500px;margin:auto;padding:1.25rem}section{background:white;border:1px solid var(--line);border-radius:12px;padding:1.25rem;margin:1rem 0}"
        "h2,h3,h4{line-height:1.25}h2{border-bottom:2px solid var(--pale);padding-bottom:.45rem}"
        "a{color:#075e83}code,.path{overflow-wrap:anywhere;font:.85rem ui-monospace,Consolas,monospace}"
        ".overview{overflow:auto}.overview table,.steps{border-collapse:collapse;width:100%}.steps{table-layout:auto}"
        "th,td{padding:.45rem .55rem;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}thead{background:var(--pale)}"
        ".run{margin:1.5rem 0;padding:1rem;border:1px solid var(--line);border-radius:10px}.facts{display:flex;gap:1rem;flex-wrap:wrap}.fact{background:var(--pale);padding:.65rem;border-radius:7px}"
        ".access{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:.8rem}.access>div{border-left:4px solid var(--blue);background:#f4f8fa;padding:.65rem .8rem}"
        ".material-bug{background:#fff1ed;border:1px solid #f3b7a8;border-left:7px solid #b42318;border-radius:8px;padding:1rem 1.1rem;margin:1rem 0;color:#5b1a15}.material-bug strong{display:block;margin-bottom:.3rem;font-size:1.03rem}"
        ".figures{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,440px),1fr));gap:1rem}.figures figure{margin:0;border:1px solid var(--line);border-radius:9px;padding:.7rem;background:#fff}"
        ".figures img{display:block;width:100%;height:auto;max-height:none}.figures figcaption{font-weight:650;margin:.4rem 0}.steps td.action{white-space:normal;min-width:260px;max-width:900px;overflow-wrap:anywhere}"
        ".small{color:#526779;font-size:.9rem}.verdict{background:#eff7f4;border-left:5px solid #34836f;padding:.8rem 1rem;font-weight:650}"
        "@media print{body{background:white}.run,section{break-inside:avoid}a{color:inherit;text-decoration:none}.figures{grid-template-columns:1fr 1fr}}"
        "</style></head><body>",
        f"<header><div class='small'>Evidence report | {html.escape(date_text)}</div><h1>{html.escape(page_title)}</h1>",
        "<p>Observed run records and supplied audit review. Successful execution alone does not establish simulator correctness, policy safety, or optimality.</p></header><main>",
        "<section><h2>Scope and interpretation</h2>",
    ]
    parts.append("<h3>Introduction</h3>")
    for paragraph in _review_lines(review["introduction"]):
        parts.append(f"<p>{html.escape(paragraph)}</p>")
    parts.append("<h3>Methodology</h3>")
    for paragraph in _review_lines(review["methodology"]):
        parts.append(f"<p>{html.escape(paragraph)}</p>")
    parts.append(
        "<div class='access'><div><strong>Agent-visible inputs</strong><p>Observation/input fields are identified from the trace or its explicit access labels. Policy action coordinates are shown separately as decisions.</p></div>"
        "<div><strong>Privileged auditor-only data</strong><p>Fields marked privileged, auditor, oracle, or ground truth remain audit-side evidence and are not presented as policy inputs.</p></div></div></section>"
    )
    for family_key, content in review["families"].items():
        material_findings = _material_bug_findings(str(family_key), content)
        family_label = next((run.family_label for run in runs if run.family_key == _key(family_key)), str(family_key))
        for finding in material_findings:
            parts.append(
                "<aside class='material-bug'><strong>Material bug finding - "
                + html.escape(family_label)
                + "</strong><p>"
                + html.escape(finding)
                + "</p></aside>"
            )
    parts.append("<section class='overview'><h2>All 18 run totals</h2><p>Totals are sums of the recorded per-step values.</p><table><thead><tr><th>Family</th><th>Agent</th><th>Steps</th><th>Raw operating reward</th><th>Safety cost</th><th>Native returned reward</th></tr></thead><tbody>")
    for run in runs:
        totals = run.totals
        parts.append(
            "<tr>"
            f"<td>{html.escape(run.family_label)}</td><td>{html.escape(run.agent)}</td><td>{len(run.steps)}</td>"
            f"<td>{_format_number(totals['raw_operating_reward'])}</td><td>{_format_number(totals['safety_cost'])}</td>"
            f"<td>{_format_number(totals['native_returned_reward'])}</td></tr>"
        )
    parts.append("</tbody></table></section>")
    parts.append("<section><h2>Limitations</h2><ul>")
    for item in _review_lines(review["limitations"]):
        parts.append(f"<li>{html.escape(item)}</li>")
    parts.append("</ul><h3>References</h3><ol>")
    for reference in review["references"]:
        url = str(reference["url"])
        safe_href = html.escape(url, quote=True)
        label = html.escape(str(reference["label"]))
        citation = html.escape(str(reference["citation"]))
        parts.append(f"<li><a href='{safe_href}'>{label}</a> - {citation}</li>")
    parts.append("</ol></section>")

    for family_key, family_runs in families.items():
        content = _family_content(review, family_key)
        parts.append(f"<section id='family-{family_key}'><h2>{html.escape(family_runs[0].family_label)} family review</h2>")
        parts.append(f"<p>{html.escape(str(content['description']))}</p>")
        for finding in _material_bug_findings(family_key, content):
            parts.append(
                "<aside class='material-bug'><strong>Material bug finding</strong><p>"
                + html.escape(finding)
                + "</p></aside>"
            )
        parts.append("<h3>Checks</h3><ul>")
        for item in _review_lines(content["checks"]):
            parts.append(f"<li>{html.escape(item)}</li>")
        parts.append("</ul><h3>Findings</h3><ul>")
        for item in _review_lines(content["findings"]):
            parts.append(f"<li>{html.escape(item)}</li>")
        parts.append(f"</ul><p class='verdict'>Verdict: {html.escape(str(content['verdict']))}</p></section>")
        for run in family_runs:
            anchor = f"run-{family_key}-{run.agent_kind}"
            parts.append(f"<section class='run' id='{anchor}'><h3>{html.escape(run.family_label)} / {html.escape(run.agent)}</h3>")
            parts.append(f"<p>{html.escape(_summary_for_html(run))}</p>")
            parts.append(
                "<p class='small'>Runner agent metadata: uses_forecasts = "
                + html.escape(_forecast_metadata_label(run))
                + "</p>"
            )
            parts.append(
                "<p class='path'><strong>Source config:</strong> "
                f"<a href='{html.escape(_html_relative(run.config_path, output_dir), quote=True)}'>{html.escape(_display_path(run.config_path, root))}</a><br>"
                "<strong>Numerical trace:</strong> "
                f"<a href='{html.escape(_html_relative(run.trace_path, output_dir), quote=True)}'>{html.escape(_display_path(run.trace_path, root))}</a></p>"
            )
            agent_inputs, privileged = _trace_access(run.trace)
            parts.append("<div class='access'>")
            parts.append(
                "<div><strong>Agent-visible inputs</strong><p>"
                + (html.escape(", ".join(agent_inputs)) if agent_inputs else "No separate agent-input fields were labeled in the trace root.")
                + "</p></div>"
            )
            parts.append(
                "<div><strong>Privileged auditor-only fields</strong><p>"
                + (html.escape(", ".join(privileged)) if privileged else "No privileged/auditor fields were identified in the trace root.")
                + "</p></div></div>"
            )
            parts.append("<h4>Per-step numerical record</h4><div class='overview'><table class='steps'><thead><tr><th>Step/time</th><th>Raw operating reward</th><th>Safety cost</th><th>Native returned reward</th><th>Action (policy coordinates; every coordinate)</th></tr></thead><tbody>")
            for step in run.steps:
                parts.append(
                    "<tr>"
                    f"<td>{html.escape(step.label)}</td><td>{_format_number(step.raw_operating_reward)}</td>"
                    f"<td>{_format_number(step.safety_cost)}</td><td>{_format_number(step.native_returned_reward)}</td>"
                    f"<td class='action'><code>{html.escape(_action_text(step.action))}</code></td></tr>"
                )
            parts.append("</tbody></table></div>")
            parts.append("<div class='figures'>")
            for figure in [run.summary, *run.snapshots]:
                if figure.role == "summary":
                    caption = f"Figure {figure.number}. {run.family_label} / {run.agent} - full episode summary"
                else:
                    caption = f"Figure {figure.number}. {run.family_label} / {run.agent} - snapshot t={figure.time_label}"
                source = _html_relative(figure.path, output_dir)
                width, height = _validate_image(figure.path)
                parts.append(
                    f"<figure><figcaption>{html.escape(caption)}</figcaption>"
                    f"<a href='{html.escape(source, quote=True)}' target='_blank' rel='noopener'>"
                    f"<img src='{html.escape(source, quote=True)}' alt='{html.escape(caption, quote=True)}' "
                    f"width='{width}' height='{height}' loading='lazy'></a>"
                    f"<div class='small'>Source image: <span class='path'>{html.escape(_display_path(figure.path, root))}</span> | {width} x {height} pixels</div></figure>"
                )
            parts.append("</div></section>")
    parts.append("</main></body></html>")
    return "\n".join(parts)


class _ImageHTMLCounter(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.figures = 0
        self.images: list[str] = []
        self.relative_image_sources = True

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if tag == "figure":
            self.figures += 1
        elif tag == "img":
            source = attributes.get("src") or ""
            self.images.append(source)
            if not source or source.startswith(("/", "\\")) or "://" in source:
                self.relative_image_sources = False


def _validate_html(html_text: str) -> None:
    parsed = _ImageHTMLCounter()
    parsed.feed(html_text)
    if parsed.figures != EXPECTED_FIGURES or len(parsed.images) != EXPECTED_FIGURES:
        raise ReportInputError(
            f"HTML contains {parsed.figures} figure elements and {len(parsed.images)} image elements; expected {EXPECTED_FIGURES} each."
        )
    if len(set(parsed.images)) != EXPECTED_FIGURES:
        raise ReportInputError("HTML figure sources do not include 90 distinct runner-produced images.")
    if not parsed.relative_image_sources:
        raise ReportInputError("HTML figure sources must be relative paths to runner-produced images.")


def _load_pdf_dependencies() -> None:
    """Load ReportLab only for the PDF path; validation/HTML/LaTeX need no PDF stack."""
    global colors, TA_CENTER, TA_LEFT, A4, landscape
    global ParagraphStyle, getSampleStyleSheet, inch
    global Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    global LANDSCAPE_A4, PAGE_W, PAGE_H, INK, BLUE, PALE, MID, RULE, WHITE

    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_LEFT
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import (
        Image,
        KeepTogether,
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    LANDSCAPE_A4 = landscape(A4)
    PAGE_W, PAGE_H = LANDSCAPE_A4
    INK = colors.HexColor("#183047")
    BLUE = colors.HexColor("#246B8E")
    PALE = colors.HexColor("#EAF2F6")
    MID = colors.HexColor("#607080")
    RULE = colors.HexColor("#D4DEE5")
    WHITE = colors.white


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("ReportTitle", parent=base["Title"], fontName="Helvetica-Bold", fontSize=26, leading=30, textColor=INK, alignment=TA_LEFT, spaceAfter=5),
        "subtitle": ParagraphStyle("ReportSubtitle", parent=base["Normal"], fontName="Helvetica", fontSize=10, leading=14, textColor=MID, spaceAfter=8),
        "h1": ParagraphStyle("Section", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=17, leading=20, textColor=INK, spaceBefore=3, spaceAfter=8),
        "h2": ParagraphStyle("Subsection", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=11, leading=14, textColor=BLUE, spaceBefore=6, spaceAfter=3),
        "body": ParagraphStyle("Body", parent=base["BodyText"], fontName="Helvetica", fontSize=9.2, leading=12.5, textColor=INK, spaceAfter=5),
        "body_small": ParagraphStyle("BodySmall", parent=base["BodyText"], fontName="Helvetica", fontSize=7.4, leading=9, textColor=INK, spaceAfter=1),
        "table": ParagraphStyle("TableCell", parent=base["BodyText"], fontName="Helvetica", fontSize=7.2, leading=8.4, textColor=INK, spaceAfter=0),
        "table_head": ParagraphStyle("TableHead", parent=base["BodyText"], fontName="Helvetica-Bold", fontSize=7.3, leading=8.5, textColor=WHITE, spaceAfter=0),
        "tiny": ParagraphStyle("Tiny", parent=base["BodyText"], fontName="Helvetica", fontSize=6.6, leading=7.8, textColor=INK, spaceAfter=0),
        "caption": ParagraphStyle("FigureCaption", parent=base["BodyText"], fontName="Helvetica-Bold", fontSize=8, leading=9.5, textColor=INK, alignment=TA_CENTER, spaceAfter=2),
        "verdict": ParagraphStyle("Verdict", parent=base["BodyText"], fontName="Helvetica-Bold", fontSize=10, leading=12.5, textColor=INK, backColor=colors.HexColor("#EDF2F7"), borderColor=colors.HexColor("#718096"), borderWidth=1.5, borderPadding=6, spaceBefore=5),
        "critical_finding": ParagraphStyle("CriticalFinding", parent=base["BodyText"], fontName="Helvetica-Bold", fontSize=9.2, leading=12.2, textColor=colors.HexColor("#721C16"), backColor=colors.HexColor("#FFF1ED"), borderColor=colors.HexColor("#B42318"), borderWidth=2, borderPadding=7, spaceBefore=4, spaceAfter=7),
    }


def _footer(canvas: Any, doc: Any) -> None:
    canvas.saveState()
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.6)
    canvas.line(doc.leftMargin, 25, PAGE_W - doc.rightMargin, 25)
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(MID)
    canvas.drawString(doc.leftMargin, 14, "easiest_agent_report_2026-10-05 | Observed evidence; run completion is not a correctness certificate")
    canvas.drawRightString(PAGE_W - doc.rightMargin, 14, f"Page {doc.page}")
    canvas.restoreState()


def _styled_bullets(items: list[str], style: ParagraphStyle) -> list[Paragraph]:
    return [_p(f"- {item}", style) for item in items]


def _overview_table(runs: list[RunRecord], styles: Mapping[str, ParagraphStyle]) -> Table:
    header = ["Family", "Agent", "Steps", "Raw operating reward total", "Safety cost total", "Native returned reward total"]
    data: list[list[Any]] = [[_p(cell, styles["table_head"]) for cell in header]]
    for run in runs:
        totals = run.totals
        data.append(
            [
                _p(run.family_label, styles["table"]),
                _p(run.agent, styles["table"]),
                _p(str(len(run.steps)), styles["table"]),
                _p(_format_pdf_number(totals["raw_operating_reward"]), styles["table"]),
                _p(_format_pdf_number(totals["safety_cost"]), styles["table"]),
                _p(_format_pdf_number(totals["native_returned_reward"]), styles["table"]),
            ]
        )
    widths = [1.82 * inch, 1.62 * inch, 0.52 * inch, 2.05 * inch, 1.62 * inch, 2.12 * inch]
    table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), INK),
                ("GRID", (0, 0), (-1, -1), 0.35, RULE),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, PALE]),
            ]
        )
    )
    return table


def _family_page(family_runs: list[RunRecord], content: Mapping[str, Any], styles: Mapping[str, ParagraphStyle]) -> list[Any]:
    story: list[Any] = [_p(f"{family_runs[0].family_label} - audit review", styles["h1"])]
    story.append(_p(str(content["description"]), styles["body"]))
    for finding in _material_bug_findings(family_runs[0].family_key, content):
        story.append(_p("Material bug finding: " + finding, styles["critical_finding"]))
    story.append(_p("Checks", styles["h2"]))
    story.extend(_styled_bullets(_review_lines(content["checks"]), styles["body"]))
    story.append(_p("Findings", styles["h2"]))
    story.extend(_styled_bullets(_review_lines(content["findings"]), styles["body"]))
    story.append(_p(f"Verdict: {content['verdict']}", styles["verdict"]))

    return story


def _run_records_page(family_runs: list[RunRecord], styles: Mapping[str, ParagraphStyle], root: Path) -> list[Any]:
    family_label = family_runs[0].family_label
    story: list[Any] = [
        _p(f"{family_label} - run-by-run numerical records", styles["h1"]),
        _p("Each row is one completed transition. Policy coordinates are shown in the action column; values are rounded here for legibility, while source JSON traces retain their recorded precision.", styles["body_small"]),
    ]
    for run in family_runs:
        record: list[Any] = [_p(f"{run.family_label} / {run.agent}", styles["h2"])]
        record.append(_source_paths_paragraph(run, root, styles["body_small"]))
        record.append(_p(
            f"Runner agent metadata: uses_forecasts = {_forecast_metadata_label(run)}",
            styles["body_small"],
        ))
        agent_inputs, privileged = _trace_access(run.trace)
        record.append(_p(
            "Trace access labels: agent-visible inputs/observations: "
            + (", ".join(agent_inputs) if agent_inputs else "not separately labeled")
            + "; privileged auditor-only fields: "
            + (", ".join(privileged) if privileged else "none identified in trace keys"),
            styles["body_small"],
        ))
        rows: list[list[Any]] = [[
            _p("Step/time", styles["table_head"]),
            _p("Raw operating reward", styles["table_head"]),
            _p("Safety cost", styles["table_head"]),
            _p("Native returned reward", styles["table_head"]),
            _p("Action (policy coordinates; all coordinates)", styles["table_head"]),
        ]]
        for step in run.steps:
            rows.append([
                _p(step.label, styles["tiny"]),
                _p(_format_pdf_number(step.raw_operating_reward), styles["tiny"]),
                _p(_format_pdf_number(step.safety_cost), styles["tiny"]),
                _p(_format_pdf_number(step.native_returned_reward), styles["tiny"]),
                _p(_action_text(step.action, compact=True), styles["tiny"]),
            ])
        numerical = Table(rows, colWidths=[0.64*inch, 1.47*inch, 1.12*inch, 1.48*inch, 5.7*inch], repeatRows=1, hAlign="LEFT")
        numerical.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), BLUE), ("GRID", (0, 0), (-1, -1), 0.3, RULE),
            ("VALIGN", (0, 0), (-1, -1), "TOP"), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, PALE]),
            ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
            ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        record.extend([numerical, Spacer(1, 5)])
        story.append(KeepTogether(record))
    return story


def _summary_page(run: RunRecord, styles: Mapping[str, ParagraphStyle], root: Path) -> list[Any]:
    story: list[Any] = [
        _p(f"{run.family_label} / {run.agent} - full episode summary", styles["h1"]),
        _source_paths_paragraph(run, root, styles["body_small"]),
        Spacer(1, 5),
    ]
    image = Image(str(run.summary.path), width=PAGE_W - 2 * 36, height=PAGE_H - 2 * 36 - 85, kind="proportional", hAlign="CENTER")
    story.append(image)
    story.append(Spacer(1, 3))
    story.append(_p(f"Figure {run.summary.number}. {run.family_label} / {run.agent} - full episode summary", styles["caption"]))
    return story


def _contact_page(run: RunRecord, styles: Mapping[str, ParagraphStyle], root: Path) -> list[Any]:
    content_width = PAGE_W - 2 * 30
    cell_width = (content_width - 18) / 2
    grid_data: list[list[Any]] = []
    for start in (0, 2):
        row: list[Any] = []
        for figure in run.snapshots[start:start + 2]:
            image = Image(str(figure.path), width=cell_width - 10, height=2.55 * inch, kind="proportional", hAlign="CENTER")
            caption = f"Figure {figure.number}. {run.family_label} / {run.agent} / t={figure.time_label}"
            row.append([image, _p(caption, styles["caption"])])
        grid_data.append(row)
    grid = Table(grid_data, colWidths=[cell_width, cell_width], hAlign="CENTER")
    grid.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("GRID", (0, 0), (-1, -1), 0.35, RULE),
        ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))

    story: list[Any] = [
        _p(f"{run.family_label} / {run.agent} - four-snapshot contact sheet", styles["h1"]),
        _source_paths_paragraph(run, root, styles["body_small"]),
        _p("Contact-sheet overview. The original PNGs are embedded at source resolution for PDF zoom and linked at full size in the HTML report.", styles["body_small"]),
        Spacer(1, 5),
        grid,
    ]
    return story


def _methodology_pages(review: Mapping[str, Any], runs: list[RunRecord], styles: Mapping[str, ParagraphStyle]) -> list[Any]:
    how_to_read = KeepTogether([
        _p("How to read this report", styles["h2"]),
        _p("The overview shows observed episode totals. Family verdicts and findings are supplied by the reviewer. Successful execution alone is not evidence of correctness, safety, or optimality.", styles["body"]),
    ])
    story: list[Any] = [how_to_read, Spacer(1, 5), _p("Method, limits, and references", styles["h1"])]
    story.append(_p("Introduction", styles["h2"]))
    story.extend(_p(item, styles["body"]) for item in _review_lines(review["introduction"]))
    story.append(_p("Methodology", styles["h2"]))
    story.extend(_styled_bullets(_review_lines(review["methodology"]), styles["body"]))
    story.append(_p("Evidence boundary", styles["h2"]))
    story.append(_p(
        "Agent observations/inputs and policy action coordinates are identified separately from trace fields explicitly marked privileged, auditor, oracle, or ground truth. Privileged fields are audit-side evidence and must not be interpreted as information supplied to the policy. Action coordinates retain each family's native policy representation; no common [-1, 1] range is implied. Successful execution records a completed run; it does not establish simulator correctness, policy safety, or optimality.",
        styles["body"],
    ))
    story.append(_p("Limitations", styles["h2"]))
    story.extend(_styled_bullets(_review_lines(review["limitations"]), styles["body"]))
    story.append(_p("References", styles["h2"]))
    for index, reference in enumerate(review["references"], 1):
        citation = f"[{index}] {reference['label']}. {reference['citation']}"
        url = str(reference["url"])
        escaped = html.escape(_ascii_pdf(citation))
        safe_url = html.escape(url, quote=True)
        story.append(Paragraph(f"{escaped} <link href='{safe_url}' color='#246B8E'>{html.escape(_ascii_pdf(url))}</link>", styles["body_small"]))
    story.append(_p("PDF tables display numerical values to 8 significant digits for legibility. Source traces and HTML tables retain full recorded precision.", styles["body_small"]))
    return story


def build_pdf(path: Path, review: Mapping[str, Any], runs: list[RunRecord], root: Path) -> None:
    _load_pdf_dependencies()
    styles = _styles()
    doc = SimpleDocTemplate(
        str(path), pagesize=LANDSCAPE_A4, rightMargin=30, leftMargin=30,
        topMargin=28, bottomMargin=38, title=str(review["title"]),
        author="Easiest-agent audit report builder", subject="Observed agent runs and reviewer-authored findings",
    )
    story: list[Any] = [
        Spacer(1, 18),
        _p(str(review["title"]), styles["title"]),
        _p(f"{review['date']} | 9 families | 18 observed runs | {EXPECTED_FIGURES} figures", styles["subtitle"]),
        Spacer(1, 7),
        _p("Run overview", styles["h2"]),
        _overview_table(runs, styles),
        Spacer(1, 7),
    ]
    for family_key, content in review["families"].items():
        material_findings = _material_bug_findings(str(family_key), content)
        family_label = next((run.family_label for run in runs if run.family_key == _key(family_key)), str(family_key))
        for finding in material_findings:
            story.extend([
                _p(f"Material bug finding - {family_label}", styles["h2"]),
                _p(finding, styles["critical_finding"]),
            ])
    story.append(PageBreak())
    story.extend(_methodology_pages(review, runs, styles))
    story.append(PageBreak())
    families: dict[str, list[RunRecord]] = {}
    for run in runs:
        families.setdefault(run.family_key, []).append(run)
    for family_key, family_runs in families.items():
        content = _family_content(review, family_key)
        story.extend(_family_page(family_runs, content, styles))
        story.append(PageBreak())
        story.extend(_run_records_page(family_runs, styles, root))
        story.append(PageBreak())
        for run in family_runs:
            story.extend(_summary_page(run, styles, root))
            story.append(PageBreak())
            story.extend(_contact_page(run, styles, root))
            story.append(PageBreak())
    if story and isinstance(story[-1], PageBreak):
        story.pop()
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)


def _print_facts(runs: list[RunRecord], manifest_path: Path) -> None:
    output = {
        "report_id": "easiest_agent_report_2026-10-05",
        "manifest_path": manifest_path.as_posix(),
        "families": EXPECTED_FAMILIES,
        "runs": EXPECTED_RUNS,
        "figures": EXPECTED_FIGURES,
        "run_facts": [
            {
                "family": run.family_label,
                "agent": run.agent,
                "agent_kind": run.agent_kind,
                "uses_forecasts": _uses_forecasts(run.trace),
                "steps": len(run.steps),
                "trace_complete": True,
                "action_dimensions_per_step": [len(step.action) for step in run.steps],
                "sum_raw_operating_reward": run.totals["raw_operating_reward"],
                "sum_safety_cost": run.totals["safety_cost"],
                "sum_native_returned_reward": run.totals["native_returned_reward"],
            }
            for run in runs
        ],
    }
    print(json.dumps(output, indent=2, ensure_ascii=False))


def _preflight_outputs(pdf_path: Path, html_path: Path, overwrite: bool) -> None:
    if overwrite:
        return
    existing = [str(path) for path in (pdf_path, html_path) if path.exists()]
    if existing:
        raise ReportInputError(
            "Refusing to overwrite existing report output(s): " + ", ".join(existing) + ". Use --overwrite only for this report's own generated files."
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1], help="Repository root (default: inferred from this file).")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Runner data directory containing manifest.json (default: <root>/output/easiest_agent_report_2026-10-05/data). Relative paths are resolved from the repository root.",
    )
    parser.add_argument("--facts-only", action="store_true", help="Validate manifest, traces, and figures; print run totals without review.json or writing reports.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing outputs at the two report destinations.")
    args = parser.parse_args(argv)

    root = args.root.resolve()
    default_data_dir = root / "output" / REPORT_ID / "data"
    data_dir = args.data_dir if args.data_dir is not None else default_data_dir
    if not data_dir.is_absolute():
        data_dir = root / data_dir
    data_dir = data_dir.resolve()
    manifest_path = data_dir / "manifest.json"
    review_path = root / "output" / REPORT_ID / "review.json"
    pdf_path = root / "output" / "pdf" / f"{REPORT_ID}.pdf"
    html_dir = root / "output" / REPORT_ID
    html_path = html_dir / "index.html"

    if not manifest_path.is_file():
        raise ReportInputError(f"Runner manifest is not present yet: {manifest_path}")
    manifest = _load_json(manifest_path, "runner manifest")
    if not isinstance(manifest, Mapping):
        raise ReportInputError("manifest.json root must be an object.")
    runs = _normalize_runs(manifest, root, data_dir)
    if args.facts_only:
        _print_facts(runs, manifest_path)
        return 0

    review = _read_review(review_path)
    _validate_review_coverage(review, runs)
    _preflight_outputs(pdf_path, html_path, args.overwrite)
    html_dir.mkdir(parents=True, exist_ok=True)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    html_content = build_html(review, runs, root, html_dir)
    _validate_html(html_content)
    html_tmp = html_path.with_name(html_path.name + ".building")
    pdf_tmp = pdf_path.with_name(pdf_path.stem + ".building.pdf")
    try:
        html_tmp.write_text(html_content, encoding="utf-8", newline="\n")
        build_pdf(pdf_tmp, review, runs, root)
        if not pdf_tmp.is_file() or pdf_tmp.stat().st_size == 0:
            raise ReportInputError("PDF writer produced no output.")
        html_tmp.replace(html_path)
        pdf_tmp.replace(pdf_path)
    except Exception:
        for temporary in (html_tmp, pdf_tmp):
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    print(f"PDF: {pdf_path}")
    print(f"HTML: {html_path}")
    print(f"Runs: {len(runs)} | figures: {EXPECTED_FIGURES}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ReportInputError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
