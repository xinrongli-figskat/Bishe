from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import SimpleITK as sitk

from tests.phantoms import vertebra_phantom
from tools.eval_real_case import ExistingPedicleAnalyzerAdapter, evaluate_case


def _pair(tmp_path, mask, ct):
    paths = tmp_path / "source_ct.mha", tmp_path / "source_mask.mha"
    for image, path in zip((ct, mask), paths):
        sitk.WriteImage(image, str(path))
    return paths


def test_anonymous_cli_headless_phantom(tmp_path):
    ct, mask = _pair(tmp_path, *vertebra_phantom())
    script = Path(__file__).resolve().parents[1]
    out = tmp_path / "output"
    probe = """
import sys
from tools.eval_real_case import main
assert main() == 0
assert not {'PyQt5','pyvista','vtk','vtkmodules','scipy'}.intersection(sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", probe, "--ct", str(ct), "--mask", str(mask),
         "--out-dir", str(out), "--weights", "safety_first", "--smooth-lambda", "0.25"],
        cwd=script, capture_output=True, text=True, encoding="utf-8", timeout=180)
    assert result.returncode == 0, result.stderr
    record = json.loads(result.stdout)
    assert record == json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert record["planned_sides"] == ["L", "R"] and record["status"] == "feasible"
    assert record["case_id"] == "ANON_CASE" and record["level"] == "L4"
    assert record["objective_report"]["breakdown"]["safety"]["weight"] == 20
    for side in record["sides"].values():
        assert side["status"] == "ok" and side["candidate_count"] > 0
        chosen = side["selected"]
        assert chosen["safety"]["status"] == "green" and not chosen["safety"]["missing"]
        assert chosen["scores"]["pullout_force_n"] > 0
        assert "f5_thread_hu" in chosen["scores"]
    report = json.loads((out / "construct_report.json").read_text(encoding="utf-8"))
    assert report["construct"]["metadata"]["smooth_lambda"] == .25
    assert "泡沫" in (out / "construct_report.html").read_text(encoding="utf-8")
    for path in out.iterdir():
        text = path.read_text(encoding="utf-8")
        assert ct.name not in text and mask.name not in text and str(tmp_path) not in text


def test_no_canal_produces_only_summary(tmp_path):
    ct = sitk.Image([20, 20, 20], sitk.sitkInt16)
    bone = sitk.Image(ct.GetSize(), sitk.sitkUInt8)
    bone[4:16, 4:16, 4:16] = 1
    out = tmp_path / "empty"
    result = evaluate_case(*_pair(tmp_path, bone, ct), out)
    assert result["status"] == "no_candidates" and result["objective_report"] is None
    assert result["reports"] == {} and result["evaluated_count"] == 0
    assert [p.name for p in out.iterdir()] == ["summary.json"]
    for side in result["sides"].values():
        assert side["failure_reason"] == "canal_not_found"
        assert side["candidate_count"] == 0 and side["selected"] is None


def test_nonconverged_side_does_not_block_valid_side(tmp_path):
    paths = _pair(tmp_path, *vertebra_phantom())
    analyze = ExistingPedicleAnalyzerAdapter.analyze

    def one_side(self, volume, bone, **options):
        context = analyze(self, volume, bone, **options)
        left = next(s for s in context.pedicles.sides.values() if s.side_lps == "left")
        left.status, left.exit_reason = "axis_not_converged", "iteration_limit"
        context.pedicles.status = "partial"
        return context

    with patch.object(ExistingPedicleAnalyzerAdapter, "analyze", one_side):
        result = evaluate_case(*paths, tmp_path / "partial", level="L5")
    assert result["status"] == "partial" and result["planned_sides"] == ["R"]
    assert result["sides"]["L"]["failure_reason"] == "axis_not_converged"
    assert result["sides"]["L"]["selected"] is None
    assert result["sides"]["R"]["selected"]["level"] == "L5"
    assert result["session"]["screw_count"] == 1 and result["session"]["rod_count"] == 0
    assert result["feasible"] and set(result["reports"]) == {"json", "html"}
