from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from PIL import Image

from visualization import build_latex_report as latex_report
from visualization import energy


FAMILIES = (
    "ASU",
    "Blending",
    "GASU",
    "GTEP",
    "Grid Storage",
    "RTN",
    "STN",
    "Supply Chain",
    "Unit Commitment",
)
REPORT_ID = "easiest_agent_report_2026-10-05_v5"


def test_latex_import_does_not_load_reportlab() -> None:
    script = "\n".join(
        (
            "import builtins, sys",
            "original_import = builtins.__import__",
            "def reject_reportlab(name, *args, **kwargs):",
            "    if name == 'reportlab' or name.startswith('reportlab.'):",
            "        raise AssertionError('LaTeX import attempted to load ReportLab')",
            "    return original_import(name, *args, **kwargs)",
            "builtins.__import__ = reject_reportlab",
            "from visualization import build_latex_report",
            "assert not any(name == 'reportlab' or name.startswith('reportlab.') for name in sys.modules)",
        )
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def _write_json(path: Path, value: Any) -> bytes:
    payload = json.dumps(value, indent=2, sort_keys=True).encode("utf-8")
    path.write_bytes(payload)
    return payload


def _make_historical_fixture(tmp_path: Path) -> tuple[Path, Path, dict[str, bytes], bytes]:
    data_dir = tmp_path / "historical_v5" / "data"
    data_dir.mkdir(parents=True)
    image_path = tmp_path / "placeholder.png"
    Image.new("RGB", (3, 2), color=(30, 90, 130)).save(image_path, format="PNG")
    image_bytes = image_path.read_bytes()
    runs: list[dict[str, Any]] = []
    source_traces: dict[str, bytes] = {}

    for family in FAMILIES:
        family_slug = re.sub(r"[^a-z0-9]+", "_", family.casefold()).strip("_")
        for agent in ("Random", "Optimization"):
            agent_slug = agent.casefold()
            run_slug = f"{family_slug}_{agent_slug}"
            run_dir = data_dir / run_slug
            run_dir.mkdir()
            config_path = run_dir / "config.json"
            config = {"seed": 17, "family": family}
            config_bytes = _write_json(config_path, config)

            transitions = [
                {
                    "step_index": time,
                    "raw_operating_reward": 0.0 if time == 0 else -float(time),
                    "safety_cost": [1.4901161e-7, 1.0e-5, 0.0][time],
                    "native_returned_reward": 0.0 if time == 0 else -float(time),
                    "action": {"coordinate_1%&": 0.25 + time},
                    "done": time == 2,
                }
                for time in range(3)
            ]
            trace: dict[str, Any] = {
                "completed": True,
                "metadata": {"uses_forecasts": agent == "Optimization"},
                "transitions": transitions,
            }
            if family == "Unit Commitment":
                trace["states"] = [
                    {
                        "step_index": time,
                        "audit_only": {"realized_future_demand": [9000 + time]},
                        "renderer_projection": {
                            "t": time,
                            "time": time,
                            "p": [float(time + 1)],
                            "u_seq": {"0": [1.0, 0.0]},
                            "D_forecast": [
                                [10.0 + time, 20.0 + time],
                                [900.0 + time, 1900.0 + time],
                            ],
                        },
                    }
                    for time in range(4)
                ]
            trace_path = run_dir / "trace.json"
            trace_bytes = _write_json(trace_path, trace)
            source_traces[run_slug] = trace_bytes

            figure_dir = run_dir / "figures"
            figure_dir.mkdir()
            summary_path = figure_dir / "summary.png"
            summary_path.write_bytes(image_bytes)
            snapshots = []
            for time in range(4):
                snapshot_path = figure_dir / f"state_{time}.png"
                snapshot_path.write_bytes(image_bytes)
                snapshots.append(
                    {
                        "path": snapshot_path.relative_to(data_dir).as_posix(),
                        "step_index": time,
                    }
                )
            runs.append(
                {
                    "family": family,
                    "agent": agent,
                    "config_path": config_path.relative_to(data_dir).as_posix(),
                    "config_sha256": hashlib.sha256(
                        json.dumps(
                            config,
                            sort_keys=True,
                            separators=(",", ":"),
                            ensure_ascii=False,
                            allow_nan=False,
                        ).encode("utf-8")
                    ).hexdigest(),
                    "trace_path": trace_path.relative_to(data_dir).as_posix(),
                    "figures": {
                        "summary": summary_path.relative_to(data_dir).as_posix(),
                        "snapshots": snapshots,
                    },
                }
            )

    manifest_path = data_dir / "manifest.json"
    manifest_bytes = _write_json(
        manifest_path,
        {"report_id": REPORT_ID, "runs": runs},
    )
    review = {
        "title": "Historical fixture",
        "date": "2026-10-05",
        "introduction": ["Historical evidence only."],
        "methodology": [
            "State curves include the initial state and the state after each action. "
            "In UC, dispatch p[t+1] resulting from a[t] serves D[t]."
        ],
        "limitations": ["One short trace per policy."],
        "references": [
            {"label": "1", "citation": "Review reference one.", "url": "https://example.org/one"},
            {"label": "2", "citation": "Review reference two.", "url": "https://example.org/two"},
        ],
        "families": {
            family: {
                "description": f"{family} setup includes 100% accounting.",
                "checks": ["Recorded transition arithmetic."],
                "findings": ["Historical evidence only."],
                "verdict": "Consistent on this fixture.",
            }
            for family in FAMILIES
        },
    }
    review_path = tmp_path / "review.json"
    _write_json(review_path, review)
    source_traces["manifest"] = manifest_bytes
    return data_dir, review_path, source_traces, image_bytes


def test_latex_prose_escapes_untrusted_text_and_emits_valid_math():
    source = (
        "At t=0,1,2, dispatch p[t+1] serves D[t]. "
        "The hand calculation -0.99634276*(0.2+0.8*0.08812638) = -0.26951182 "
        "and 0.45 + 1.31663537 - 2.57579374 = -0.80915833; "
        "100% & 50% [1] \\cite{attacker}."
    )

    rendered = latex_report._latex_prose(source)

    assert r"\(t\in\{0,1,2\}\)" in rendered
    assert r"\(\mathit{p}_{t+1}\)" in rendered
    assert r"\(\mathit{D}_{t}\)" in rendered
    assert r"\times" in rendered
    assert r"\1" not in rendered
    assert r"\textbackslash{}cite" in rendered
    assert "[1]" in rendered
    assert r"\%" in rendered and r"\&" in rendered


def test_family_equations_cover_all_nine_models_with_required_balance_terms():
    assert len(latex_report._FAMILY_EQUATIONS) == 9
    equations = {key: pair[0] for key, pair in latex_report._FAMILY_EQUATIONS.items()}

    assert r"I_{p,t+1}" in equations["asu"]
    assert r"N_{g,t+1}" in equations["gtep"]
    assert r"E_{t+1}" in equations["gridstorage"]
    assert r"r_t^{\mathrm{op}}" in equations["gasu"]
    assert r"i\in\mathcal{R}" in equations["supplychain"]
    assert r"I_{j,t+1}" in equations["blending"]
    for family in ("rtn", "stn"):
        assert r"D_{r,t}^{\mathrm{signed}}" in equations[family]
        assert r"I_{r,t+1}" in equations[family]
    assert r"u_{g,t}&\in\{0,1\}" in equations["unitcommitment"]


def test_grid_description_does_not_repeat_legacy_plaintext_equation():
    source = (
        "The physical energy equation is E[t+1] = carryover*E[t] + "
        "efficiency*charge[t] - discharge[t]/efficiency. Demand is served."
    )

    corrected = latex_report._corrected_family_description("gridstorage", source)

    assert "E[t+1]" not in corrected
    assert "physical energy balance is summarized in the displayed audit equation" in corrected


def test_effective_cost_is_display_only_and_uses_strict_tolerance():
    assert latex_report._format_effective_cost(1.4901161e-7) == "0"
    assert latex_report._format_number(1.4901161e-7) == "0.0000001490"
    assert latex_report._format_effective_cost(0.0) == "0"
    assert latex_report._format_effective_cost(1.0e-5) == "0.0000100000"
    assert latex_report._format_effective_cost(-1.0e-5) == "-0.0000100000"


def test_builds_portable_historical_report_and_realigns_only_uc_figures(
    tmp_path: Path,
    monkeypatch,
):
    data_dir, review_path, source_traces, old_image_bytes = _make_historical_fixture(tmp_path)
    output_dir = tmp_path / "latex" / "easiest_agent_report_2026-10-07"
    source_images = {
        path: path.read_bytes()
        for path in data_dir.glob("**/*.png")
    }
    uc_calls: list[dict[str, Any]] = []
    real_plotter = energy.plot_unit_commitment

    def recording_plotter(data, *, env=None, timing=None, title=None):
        uc_calls.append(
            {
                "data": json.loads(json.dumps(data)),
                "env": env,
                "timing": timing,
                "title": title,
            }
        )
        figure, axes = real_plotter(data, env=env, timing=timing, title=title)
        uc_calls[-1]["figure"] = figure
        return figure, axes

    monkeypatch.setattr(energy, "plot_unit_commitment", recording_plotter)
    result = latex_report.build_latex_report(
        root=tmp_path,
        data_dir=data_dir,
        review_path=review_path,
        output_dir=output_dir,
    )

    report_tex = result["report_tex"].read_text(encoding="utf-8")
    figures = sorted((output_dir / "figures").glob("*.png"))
    assert result["figures"] == 90
    assert result["traces"] == result["configs"] == 18
    assert result["unchanged_historical_figures"] == 80
    assert result["realigned_uc_figures"] == 10
    assert result["pdf_created"] is False
    assert len(figures) == 90
    assert len(list((output_dir / "traces").glob("*.json"))) == 18
    assert len(list((output_dir / "configs").glob("*.json"))) == 18
    assert not list(output_dir.glob("*.pdf"))
    assert len(re.findall(r"\\includegraphics\[", report_tex)) == 90
    assert len(re.findall(r"\\captionof\{figure\}", report_tex)) == 90
    assert r"\documentclass[14pt,a4paper]{extarticle}" in report_tex
    assert "13pt" not in report_tex
    assert report_tex.count(r"height=.78\textheight") == 90
    assert ".235\\textheight" not in report_tex
    assert ".49\\textheight" not in report_tex
    assert "updates are implemented separately" in report_tex
    assert "They are not evaluated by these runs" in report_tex
    assert "historical pre-fix evidence from 2026-10-05" in report_tex
    assert "realigned historical trace (no rerun)" in report_tex
    assert r"\textbackslash{}cite" not in report_tex
    assert r"\begin{longtable}{@{}r p{0.54\linewidth} r@{}}" in report_tex
    assert "Native returned reward (separate table)" in report_tex
    assert "D\\_forecast[0]" in report_tex
    assert "a native reward of zero remains the zero actually recorded" in report_tex
    assert "0.0000001490" in report_tex
    assert r"\(t=0\) & 0.0000000000 & 0.0000001490 & 0 & 0.0000000000 \\" in report_tex
    assert "Raw cost" in report_tex and "Effective cost" in report_tex
    assert "default remains" in report_tex and "independent of the environment's" in report_tex
    assert "LIN, LOX, and LAR denote liquid nitrogen, liquid oxygen, and liquid argon" in report_tex
    assert r"\href{traces/" in report_tex and r"\href{configs/" in report_tex
    assert re.search(r"SHA-256 \\texttt\{[0-9a-f]{64}\}", report_tex)
    assert report_tex.count("canonical JSON SHA-256") == 18
    assert (output_dir / "source" / "manifest.json").read_bytes() == source_traces["manifest"]
    assert (output_dir / "source" / "review.json").is_file()

    for equation, _note in latex_report._FAMILY_EQUATIONS.values():
        assert equation in report_tex
    assert r"\cite{kender2022}" in report_tex
    assert r"\cite{carrion2006}" in report_tex
    for trace_bytes in source_traces.values():
        if trace_bytes != source_traces["manifest"]:
            assert hashlib.sha256(trace_bytes).hexdigest() in report_tex

    assert len(uc_calls) == 10
    assert all(call["env"] is None for call in uc_calls)
    assert all(call["timing"] == "served_period" for call in uc_calls)
    assert all("realigned historical trace (no rerun)" in call["title"] for call in uc_calls)
    snapshot_calls = [call for call in uc_calls if "state index" in call["title"]]
    assert len(snapshot_calls) == 8
    assert all(
        line.get_marker() == "o"
        for call in snapshot_calls
        for axes in call["figure"].axes
        for line in axes.lines
    )
    for call in uc_calls:
        data = call["data"]
        assert set(data) == {"states", "actions", "times"}
        assert data["actions"] == []
        assert data["times"] == [state["step_index"] for state in data["states"]]
        for state in data["states"]:
            assert set(state) == {
                "step_index",
                "t",
                "time",
                "D_forecast",
                "p",
                "u_seq",
            }
            assert len(state["D_forecast"]) == 1
            assert max(state["D_forecast"][0]) < 100.0
            assert "audit_only" not in state
    assert uc_calls[0]["data"]["times"] == [0, 1, 2, 3]
    assert uc_calls[1]["data"]["times"] == [0]
    assert uc_calls[2]["data"]["times"] == [0, 1]
    assert uc_calls[4]["data"]["times"] == [2, 3]

    assert all(path.read_bytes() == content for path, content in source_images.items())
    assert all(path.read_bytes() == old_image_bytes for path in figures[:80])
    assert all(path.read_bytes() != old_image_bytes for path in figures[80:])
    for slug, trace_bytes in source_traces.items():
        if slug == "manifest":
            continue
        assert any(trace_bytes == path.read_bytes() for path in (output_dir / "traces").glob("*.json"))
