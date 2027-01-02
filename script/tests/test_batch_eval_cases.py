from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import SimpleITK as sitk

from tests.phantoms import vertebra_phantom
from tools import batch_eval_cases as batch


def _write(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(path))


def _cli(root, out, *opts):
    proc = subprocess.run(
        [sys.executable, "-B", str(Path(batch.__file__)), "--data-root", str(root),
         "--out-dir", str(out), *opts], capture_output=True, timeout=200)
    assert proc.returncode == 0, proc.returncode
    assert proc.stderr == b""
    text = proc.stdout.decode()
    for path in out.iterdir():
        text += path.read_text(encoding="utf-8")
    for token in ("private_stub", "input_mask", str(root), *(p.name for p in root.rglob("*") if p.is_file())):
        assert token not in text
    return json.loads((out / "failure_summary.json").read_text(encoding="utf-8")), proc.stdout


def test_pair_by_normalized_identity_reject_ambiguity(tmp_path):
    paths = [tmp_path / s for s in ("a_L3.nii.gz", "a_L3_seg.nii.gz", "b_L1.nii.gz",
                                     "b_L1_mask.nii.gz", "c_seg.mha")]
    pairs, rejected = batch.discover(paths)
    assert pairs == [(paths[0], paths[1], "L3"), (paths[2], paths[3], "L1")]
    assert rejected == {"no_ct": 1}
    pairs, rejected = batch.discover(paths + [tmp_path / "a_L3.mha"])
    assert len(pairs) == 1 and rejected["ambiguous_ct"] == 1
    paths = [tmp_path / "imagesTr" / "x_0000.nii.gz", tmp_path / "labelsTr" / "x.nii.gz"]
    assert batch.discover(paths)[0] == [(paths[0], paths[1], None)]


def test_lumase_merges_substructures_and_requires_explicit_mode():
    labels = sitk.GetImageFromArray(np.arange(8).reshape(2, 2, 2).astype(np.float32))
    kind, values, units = batch._labels(labels, "lumase", "L5")
    assert kind == "lumase" and values == list(range(1, 8)) and units == [["L5", None]]
    with pytest.raises(batch.InputError):
        batch._labels(labels, "auto", "L5")
    labels[1, 1, 1] = 8
    with pytest.raises(batch.InputError):
        batch._labels(labels, "lumase", "L5")


def test_nifti_non_ascii_parent_uses_same_file(tmp_path, monkeypatch):
    root = tmp_path / "测试"
    root.mkdir()
    monkeypatch.chdir(root)
    filename = root / "private_stub_L4_seg.nii.gz"
    _write(Path(filename.name), sitk.GetImageFromArray(np.arange(8, dtype=np.uint8).reshape(2, 2, 2)))
    name = batch._reader_path(filename)
    assert name.isascii() and Path(name).samefile(filename)
    result, _ = batch._isolate(dict(case_id="CASE_0001", op="probe", mode="lumase",
                                    level="L4", mask=name), 20)
    assert result["levels"] == [["L4", None]]


def test_reference_check_keeps_algorithm_status_and_measures_mm():
    labels = sitk.Image((11, 5, 5), sitk.sitkUInt8)
    labels.SetSpacing((0.5, 1.0, 2.0))
    labels.SetOrigin((8.0, 3.0, 1.0))
    labels.SetDirection((-1., 0., 0., 0., -1., 0., 0., 0., 1.))
    for x, value in [(1, 3), (5, 7), (7, 2), (9, 3)]:
        labels[x, 2, 2] = value
    sides = {name: SimpleNamespace(status="ok", side_lps=name,
                                  isthmus_center=labels.TransformIndexToPhysicalPoint((x, 2, 2)))
             for name, x in [("left", 1), ("right", 7)]}
    result = batch._reference_check(labels, labels > 0, SimpleNamespace(sides=sides),
                                    {"right": labels.TransformIndexToPhysicalPoint((9, 2, 2))})
    assert result["bilateral"] and result["contact_faces"] == 0
    assert result["initial"]["right"]["inside"]
    assert result["centers"]["left"]["inside"]
    assert result["centers"]["right"] == dict(inside=False, nearest_voxel_mm=1., label=2)
    assert sides["right"].status == "ok"


def test_batch_failure_isolation_privacy_resume_and_alignment(tmp_path):
    root, out = tmp_path / "private_stub", tmp_path / "results"
    mask, ct = vertebra_phantom()
    for name in ("a", "b", "c"):
        _write(root / name / "ct.mha", ct)
    (root / "a" / "input_mask.mha").write_bytes(b"invalid header private_stub")
    moved = sitk.Image(mask)
    moved.SetOrigin(tuple(np.asarray(mask.GetOrigin()) + 1))
    _write(root / "b" / "bone.mha", moved)
    _write(root / "c" / "bone.mha", mask)
    before = [(p, p.stat().st_mtime_ns) for p in root.rglob("*")]
    pilot, _ = _cli(root, out, "--max-cases", "1")
    assert pilot["cases"] == 1 and pilot["errors"]
    full, output = _cli(root, out, "--resume")
    assert b'"resumed": 1' in output
    assert [s["passed"] for s in full["funnel"]] == [1, 1, 1, 1, 1]
    assert full["errors"]["geometry_mismatch"] == 1
    assert full["outcomes"] == {"error": 2, "bilateral": 1}
    with (out / "per_level_results.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == batch.FIELDS
    assert rows[-1]["case_id"] == "CASE_0003" and rows[-1]["L_gr_grade"] == "A"
    assert before == [(p, p.stat().st_mtime_ns) for p in root.rglob("*")]


def test_consecutive_labels_in_shared_frame_generate_rods(tmp_path):
    mask, ct = vertebra_phantom()
    root, out = tmp_path / "private_stub", tmp_path / "results"
    for image, stem, multiplier, background in ((ct, "ct", 1, -100), (mask, "mask", 2, 0)):
        a = sitk.GetArrayFromImage(image)
        gap = np.full_like(a[:30], background)
        stack = sitk.GetImageFromArray(np.concatenate((a, gap, multiplier*a)))
        stack.SetOrigin(image.GetOrigin())
        stack.SetSpacing(image.GetSpacing())
        stack.SetDirection(image.GetDirection())
        _write(root / (stem+".mha"), stack)
    result, _ = _cli(root, out, "--mask-mode", "levels")
    assert result["cases"] == 1 and result["levels"] == 2
    joint, = result["multi_level"]
    assert joint["levels"] == ["V02", "V01"] and joint["rod_count"] == 2
    assert joint["feasible"] and joint["evaluated_count"] > 0


def test_timeout_and_crash_do_not_leak_worker_output(monkeypatch):
    job = {"case_id": "CASE_0001", "level": "L2"}

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("private_stub", 1, output=b"private_stub")

    monkeypatch.setattr(batch.subprocess, "run", timeout)
    result, _ = batch._isolate(job, 1)
    assert result["error"] == "timeout" and "private_stub" not in str(result)
    monkeypatch.setattr(batch.subprocess, "run",
                        lambda *a, **kw: subprocess.CompletedProcess([], 3, b"private_stub"))
    result, _ = batch._isolate(job, 1)
    assert result["error"] == "worker_crash" and "private_stub" not in str(result)


def test_funnel_deduplicates_sides_and_keeps_zero_denominators():
    rows = []
    for i, stage in enumerate([*batch.STAGES, None], 1):
        row = batch._new_row(f"CASE_{i:04d}", "L3")
        row.update(stage_failed=stage, elapsed_sec=i)
        rows.append(row)
    rows[1].update(L_status="axis_not_converged", R_status="axis_not_converged",
                   L_last_angle_deg=3., R_last_angle_deg=.6)
    summary = batch.summarize(rows)
    assert [s["passed"] for s in summary["funnel"]] == [5, 4, 3, 2, 1]
    assert summary["funnel"][-1]["conditional_rate"] == .5
    assert summary["top_5"][0]["levels"] == 1
    assert summary["side_metrics"]["L"]["axis_not_converged_deg"]["median"] == 3
    assert summary["elapsed_sec"]["median"] == 3.5
    assert batch.summarize([])["funnel"][0]["rate"] is None


def test_rejects_output_inside_input(tmp_path):
    with pytest.raises(batch.InputError, match="overlapping"):
        batch.main(["--data-root", str(tmp_path), "--out-dir", str(tmp_path / "output")])
    assert not (tmp_path / "output").exists()
