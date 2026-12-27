from __future__ import annotations

import html
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from planning.anatomy.safety import SafetyFeedback
from planning.construct import (
    ConstructPlan, OsteotomySpec, ScrewCandidate,
    export_construct_html, export_construct_json, optimize_construct,
)
from planning.metrics import (
    SpinopelvicMetrics, compare_pre_post_spinopelvic, pre_post_table_to_dict,
)
from planning.plan import Plan


def _example():
    pools = {}
    for level, height in (("L3", 30), ("L4", 0)):
        entry = np.array([10.0, 20.0, height])
        pools[level, "L"] = [ScrewCandidate(
            level, "L", Plan(entry, [0, -1, 0], 40, 5.5), tulip_center_lps=entry,
            safety=SafetyFeedback("green", "A", 0, 4, 2.5, 12.0, 0.75),
            scores={"pullout_force_n": 745.0, "mechanical_score": 0.8},
        )]
    result = optimize_construct(
        "合成测试", ["L3", "L4"], pools,
        osteotomies=[OsteotomySpec("L4", "PSO", 12.0, np.array([0, 1, 2]))],
    )
    rows = compare_pre_post_spinopelvic(
        SpinopelvicMetrics(sva_mm=65, pi_deg=50.0, ll_deg=32),
        SpinopelvicMetrics(sva_mm=20, pi_deg=50.0 - 1e-12, ll_deg=47),
    )
    return result, rows


def test_json_round_trip_includes_only_the_optimization_summary():
    result, rows = _example()
    plan = result.best_plan
    with TemporaryDirectory() as folder:
        target = Path(folder) / "报告" / "detail" / "plan.json"
        returned = export_construct_json(
            plan, str(target), report=result.best_report, optimization=result, pre_post_rows=rows,
            extra_metadata={"labels": np.array([1, 2]), "missing": np.nan, "sample": np.bool_(True)},
        )
        assert returned == target
        raw = returned.read_text(encoding="utf-8")
    assert "合成测试" in raw
    data = json.loads(raw)
    assert data == {
        "schema_version": "construct_plan_v1",
        "construct": plan.to_dict(),
        "objective_report": result.best_report.to_dict(),
        "optimization_summary": {"method": "exhaustive", "evaluated_count": 1, "feasible_count": 1},
        "spinopelvic_pre_post": pre_post_table_to_dict(rows),
        "extra_metadata": {"labels": [1, 2], "missing": None, "sample": True},
    }
    json.dumps(data, allow_nan=False)


def test_minimal_json_omits_unprovided_reports_and_preserves_plan_metadata():
    plan = ConstructPlan("PHANTOM", [], metadata={"source": "synthetic"})
    with TemporaryDirectory() as folder:
        path = export_construct_json(plan, Path(folder) / "plan.json")
        data = json.loads(path.read_text(encoding="utf-8"))
    assert set(data) == {"schema_version", "construct", "extra_metadata"}
    assert data["construct"]["metadata"] == plan.metadata and data["extra_metadata"] == {}


def test_html_includes_printable_screws_rods_osteotomies_and_comparison():
    result, rows = _example()
    with TemporaryDirectory() as folder:
        target = Path(folder) / "sub" / "plan.html"
        path = export_construct_html(
            result.best_plan, target, report=result.best_report, optimization=result, pre_post_rows=rows,
        )
        assert path == target
        page = path.read_text(encoding="utf-8")
    assert all(text in page for text in (
        "合成测试", "Feasible", "exhaustive", "螺钉明细", "5.5 × 40", "green", "75.0%",
        "745.00 N", "0.80", "L3 → L4", "Ti6Al4V", "PSO", "0.00, 1.00, 2.00",
        "Pre/Post", "Delta", "参考说明", "PI-LL", "-45.00", "+15.00", "@media print",
    ))
    assert page.count("<table ") == 4 and "-0.00" not in page
    assert "<script" not in page.lower() and "<link" not in page.lower() and "http" not in page


def test_html_escapes_every_dynamic_section_and_does_not_embed_payloads():
    result, rows = _example()
    attack = """<script>alert("X & Y")</script>'"""
    plan = result.best_plan
    plan.case_id = "case" + attack
    plan.metadata["report_note"] = "note" + attack
    plan.rods[0].material = "alloy" + attack
    plan.osteotomies[0].level = "cut" + attack
    plan.screws[0].safety.status = "lamp" + attack
    result.method = "method" + attack
    result.best_report.violations.append("violation" + attack)
    rows[0] = replace(rows[0], metric="metric" + attack, reference_note="reference" + attack)
    with TemporaryDirectory() as folder:
        page = export_construct_html(
            plan, str(Path(folder) / "x.html"), title="title" + attack,
            report=result.best_report, optimization=result, pre_post_rows=rows,
        ).read_text(encoding="utf-8")
    assert "<script" not in page.lower() and attack not in page
    for prefix in ("title", "case", "note", "method", "lamp", "alloy", "cut", "violation",
                   "metric", "reference"):
        assert html.escape(prefix + attack, quote=True) in page


def test_missing_fields_use_dashes_and_no_optional_tables_or_status():
    screw = ScrewCandidate("L4", "R", Plan([0, 0, 0], [0, 1, 0], 40, 6))
    plan = ConstructPlan("PHANTOM", [screw])
    with TemporaryDirectory() as folder:
        page = export_construct_html(plan, Path(folder) / "x.html").read_text(encoding="utf-8")
    assert "6 × 40" in page and page.count("<td>—</td>") >= 7
    assert all(s not in page for s in ("Pre/Post", "Delta", "截骨节段", "Feasible", "None", "NaN"))
    assert page.count("<table ") == 2


def test_infeasible_status_and_scores_fallback_are_preserved():
    result, _ = _example()
    screw = result.best_plan.screws[0]
    screw.safety = SafetyFeedback("red", "C", 3.1, None, -1.5, violations=["wall"])
    screw.scores = {"fill_ratio": 0.625, "estimated_pullout_force_n": 500.0}
    report = replace(result.best_report, feasible=False, violations=["wall"])
    with TemporaryDirectory() as folder:
        page = export_construct_html(result.best_plan, Path(folder) / "x.html",
                                     report=report).read_text(encoding="utf-8")
    assert all(s in page for s in ("Infeasible", "red", "wall", "3.10", "-1.50", "62.5%", "500.00 N"))


def test_invalid_plan_cannot_replace_an_existing_file():
    result, _ = _example()
    result.best_plan.screws.append(result.best_plan.screws[0])
    with TemporaryDirectory() as folder:
        path = Path(folder) / "existing"
        path.write_text("previous", encoding="utf-8")
        for export in (export_construct_json, export_construct_html):
            with TestCase().assertRaisesRegex(ValueError, "duplicate"):
                export(result.best_plan, path)
            assert path.read_text(encoding="utf-8") == "previous"


def test_construct_export_import_in_fresh_process_is_headless():
    probe = """
import sys
from planning.construct import export_construct_html, export_construct_json
blocked = {"PyQt5", "pyvista", "pyvistaqt", "vtk", "vtkmodules", "SimpleITK", "scipy", "matplotlib"}
loaded = blocked.intersection(name.partition(".")[0] for name in sys.modules)
assert not loaded, sorted(loaded)
"""
    result = subprocess.run([sys.executable, "-B", "-c", probe],
                            cwd=Path(__file__).resolve().parents[1],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
