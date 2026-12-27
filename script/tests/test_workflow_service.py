from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from app import (
    CancellationToken, PlanningSession, TaskCancelledError, WEIGHT_PRESETS,
    build_demo_l3_l5_case, load_volume_and_mask, run_construct_planning,
)
from planning.construct import ScrewCandidate
from planning.plan import Plan


def test_demo_poses_candidates_and_session_commit():
    case = build_demo_l3_l5_case()
    volume = case["volume"]
    assert tuple(volume.geom.size) == case["bone_mask"].GetSize()
    assert len(case["pre_post_rows"]) == 7
    assert set(case["poses"]) == {"L3", "L4", "L5"}
    pools = case["candidates_by_slot"]
    assert len(pools) == 6
    for (level, side), pool in pools.items():
        assert len(pool) == 3
        delta = case["poses"][level][:3, 3]
        np.testing.assert_allclose(pool[0].plan.entry, pools["L4", side][0].plan.entry + delta)
        assert volume.sample_linear(delta + [0, -25, 0])[0] == 250
        assert pool[0].scores["pullout_force_n"] > 0
    session = PlanningSession(case["case_id"], volume=volume)
    progress = []
    result = run_construct_planning(
        session, candidates_by_slot=pools, levels=case["levels"],
        weights=WEIGHT_PRESETS["balanced"], smooth_lambda=0.1,
        report_progress=lambda p, msg: progress.append(p))
    assert progress == sorted(progress) and progress[-1] == 1.
    assert result.evaluated_count == 729 and session.objective_report.feasible
    assert session.construct.metadata["synthetic"] and len(session.construct.rods) == 2
    assert session.undo() and session.construct is None and session.redo()


def test_cancel_at_final_checkpoint_leaves_session_unchanged():
    session = PlanningSession("TEST")
    token = CancellationToken()
    candidate = ScrewCandidate("L4", "R", Plan([1, 0, 0], [0, -1, 0], 35, 3))

    def cancel(progress, message):
        if progress >= .95:
            token.cancel()

    with TestCase().assertRaises(TaskCancelledError):
        run_construct_planning(session, candidates_by_slot={("L4", "R"): [candidate]},
                               levels=["L4"], token=token, report_progress=cancel)
    assert session.construct is None and not session.can_undo
    assert WEIGHT_PRESETS["safety_first"]["safety"] > WEIGHT_PRESETS["balanced"]["safety"]
    assert WEIGHT_PRESETS["biomechanics_first"]["biomechanics"] == 3
    assert WEIGHT_PRESETS["rod_alignment_first"]["rod_bend"] == 3


def test_local_scalar_volume_optional_mask_and_misalignment():
    import SimpleITK as sitk

    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "ct.mha"
        mask_path = Path(tmp) / "mask.nii.gz"
        image = sitk.Image((5, 6, 7), sitk.sitkInt16)
        image.SetOrigin((1., 2., 3.))
        sitk.WriteImage(image, str(path))
        assert load_volume_and_mask(path)[1] is None
        mask = sitk.Cast(image + 1, sitk.sitkUInt8)
        sitk.WriteImage(mask, str(mask_path))
        volume, binary = load_volume_and_mask(path, mask_path)
        assert volume.array.shape == (7, 6, 5) and binary[2, 3, 4] == 1
        mask.SetOrigin((0., 2., 3.))
        sitk.WriteImage(mask, str(mask_path))
        with TestCase().assertRaises(ValueError):
            load_volume_and_mask(path, mask_path)
        with TestCase().assertRaises(ValueError):
            load_volume_and_mask(path, path)


def test_workflow_service_imports_are_headless():
    probe = """
import sys
import app.task_runner, app.workflow_service
from implant_lib import ScrewSpec, VtkPedicleScrewSource
source = VtkPedicleScrewSource.from_spec(ScrewSpec(6., 4., 45., 2., 8.))
blocked = {"PyQt5", "pyvista", "pyvistaqt", "vtk", "vtkmodules", "scipy"}
assert not blocked.intersection(m.split(".")[0] for m in sys.modules)
"""
    proc = subprocess.run([sys.executable, "-B", "-c", probe], capture_output=True,
                          text=True, cwd=Path(__file__).resolve().parents[1])
    assert proc.returncode == 0, proc.stderr
