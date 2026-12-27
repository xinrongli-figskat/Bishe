from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from app import (
    CT_WINDOW_PRESETS, WORKFLOW_STEPS, PlanningSession, SliceImage, apply_window_level,
    extract_oblique_slice, extract_orthogonal_slices, extract_screw_oblique_slices,
)
from planning.anatomy.safety import SafetyFeedback
from planning.construct import ConstructPlan, ScrewCandidate, evaluate_construct_objectives
from planning.coords import CTGeometry, Volume
from planning.metrics import SpinopelvicMetrics, compare_pre_post_spinopelvic, pre_post_table_to_dict
from planning.plan import Plan


def test_window_presets_and_bone_clipping():
    assert CT_WINDOW_PRESETS == {
        "bone": (400., 1800.), "soft_tissue": (40., 400.), "spine": (50., 250.),
    }
    hu = np.array([[-900, -500, 400, 1300], [1600, np.nan, -np.inf, np.inf]])
    pixels = apply_window_level(hu, *CT_WINDOW_PRESETS["bone"])
    assert pixels.dtype == np.uint8
    np.testing.assert_array_equal(pixels, [[0, 0, 128, 255], [255, 0, 0, 0]])


def test_invalid_windows_leave_session_unchanged():
    session = PlanningSession("TEST")
    for level, width in ((np.nan, 10), (np.inf, 20), (50, 0), (50, -1),
                         (50, np.nan), (50, np.inf)):
        with TestCase().assertRaises(ValueError):
            apply_window_level(np.zeros((1, 2)), level, width)
        with TestCase().assertRaises(ValueError):
            session.set_window(level, width)
        assert (session.window_level, session.window_width) == CT_WINDOW_PRESETS["bone"]


def _ramp():
    # Build the analytic field independently of the Volume coordinate transforms.
    rotation = np.array([[0.8, -0.6, 0.], [0.6, 0.8, 0.], [0., 0., 1.]])
    spacing = np.array([0.75, 1.25, 2.])
    origin = np.array([13., -21., 4.])
    z, y, x = np.indices((19, 21, 23))
    world = origin + (np.stack([x, y, z], axis=-1) * spacing) @ rotation.T
    gradient = np.array([2.3, -3.2, 7.25])
    hu = (world @ gradient - 18.).astype(np.float32)
    center = origin + rotation @ (spacing * [11.35, 10.2, 8.7])
    return Volume(hu, CTGeometry(origin, spacing, rotation)), center, gradient


def _assert_frame(image):
    frame = np.column_stack((image.u_axis_lps, image.v_axis_lps, image.normal_lps))
    np.testing.assert_allclose(frame.T @ frame, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(frame), 1., atol=1e-12)


def test_oblique_linear_ramp_rotated_anisotropic_grid():
    volume, center, gradient = _ramp()
    u = np.array([1., 2., 2.]) / 3.
    v = np.array([2., 1., -2.]) / 3.
    image = extract_oblique_slice(
        volume, center, 3 * u, 6 * u + 3 * v, width_mm=8., height_mm=5.5,
        spacing_mm=0.5, window_level=50., window_width=250.,
    )
    assert isinstance(image, SliceImage)
    assert image.hu.shape == image.display_u8.shape == (12, 17)
    assert image.hu.dtype == np.float32 and image.display_u8.dtype == np.uint8
    assert (image.spacing_mm, image.window_level, image.window_width) == (0.5, 50., 250.)
    _assert_frame(image)
    np.testing.assert_allclose(image.u_axis_lps, u)
    np.testing.assert_allclose(image.v_axis_lps, v)
    cols = np.linspace(-4., 4., 17)
    rows = np.linspace(-2.75, 2.75, 12)
    expected = center @ gradient - 18. + cols * (u @ gradient) + rows[:, None] * (v @ gradient)
    assert np.max(np.abs(image.hu - expected)) < 1e-4
    np.testing.assert_array_equal(image.display_u8, apply_window_level(image.hu, 50., 250.))
    center[:] = 0.
    assert np.any(image.center_lps != 0.)


def test_oblique_outside_hu_and_last_voxel_plane():
    volume = Volume(np.full((3, 3, 3), 42), CTGeometry([0, 0, 0], [1, 1, 1]))
    image = extract_oblique_slice(volume, [1, 1, 1], [1, 0, 0], [0, 1, 0],
                                  width_mm=4., height_mm=2., outside_hu=-1234.)
    np.testing.assert_array_equal(image.hu, [[-1234, 42, 42, 42, -1234]] * 3)
    assert (image.display_u8[:, [0, -1]] == 0).all()


def test_nearly_parallel_input_retains_an_orthonormal_frame():
    volume, center, _ = _ramp()
    image = extract_oblique_slice(volume, center, [1., 1., 1.],
                                  [1. + 1e-10, 1. - 1e-10, 1.],
                                  width_mm=2., height_mm=2.)
    _assert_frame(image)
    assert image.v_axis_lps @ [1., -1., 0.] > 0.


def test_oblique_invalid_geometry_is_rejected():
    volume, center, _ = _ramp()
    good = dict(center_lps=center, u_axis_lps=[1, 2, 3], v_axis_lps=[0, 1, 0])
    for change in (
        dict(center_lps=[0, np.nan, 0]), dict(center_lps=[1, 2]),
        dict(u_axis_lps=[0, 0, 0]), dict(v_axis_lps=[0, 0, 0]),
        dict(u_axis_lps=[1, 0, np.inf]), dict(v_axis_lps=[-2, -4, -6]),
        dict(width_mm=0), dict(height_mm=-2.), dict(spacing_mm=0),
        dict(width_mm=np.nan), dict(height_mm=np.inf), dict(spacing_mm=np.inf),
    ):
        with TestCase().assertRaises(ValueError):
            extract_oblique_slice(volume, **dict(good, **change))


def test_orthogonal_slices_have_lps_orientation_independent_of_ct_grid():
    volume, center, gradient = _ramp()
    slices = extract_orthogonal_slices(volume, center, size_mm=4., spacing_mm=0.5)
    x, y, z = np.eye(3)
    expected = {"axial": (x, y, z), "coronal": (x, -z, y), "sagittal": (y, -z, -x)}
    assert slices.keys() == expected.keys()
    for name, (u, v, normal) in expected.items():
        image = slices[name]
        _assert_frame(image)
        np.testing.assert_allclose([image.u_axis_lps, image.v_axis_lps, image.normal_lps],
                                   [u, v, normal])
        assert image.hu.shape == (9, 9)
        assert abs(image.hu[4, 4] - (center @ gradient - 18.)) < 1e-4


def test_screw_planes_share_midpoint_and_align_with_axis_including_vertical():
    volume, center, gradient = _ramp()
    for axis in ([1, -2, 0.5], [0, 0, 1], [0, 0, -1]):
        plan = Plan(center, axis, 4., 3.)
        views = extract_screw_oblique_slices(volume, plan, size_mm=4., spacing_mm=0.5)
        assert set(views) == {"in_plane", "cross_section"}
        long, cross = views["in_plane"], views["cross_section"]
        for image in (long, cross):
            _assert_frame(image)
            np.testing.assert_allclose(image.center_lps, (plan.entry + plan.tip) / 2.)
        np.testing.assert_allclose(long.u_axis_lps, plan.axis, atol=1e-12)
        np.testing.assert_allclose(cross.normal_lps, plan.axis, atol=1e-12)
        assert abs(long.normal_lps @ plan.axis) < 1e-12
        np.testing.assert_allclose(long.hu[4, [0, -1]],
                                   np.stack([plan.entry, plan.tip]) @ gradient - 18., atol=1e-4)
        np.testing.assert_allclose(long.hu[:, 4], cross.hu[:, 4], atol=1e-4)


def _construct(side="L", status="green"):
    plan = Plan([10, 20, 0], [0, -1, 0], 35, 3., level="L4", side=side)
    safety = SafetyFeedback(status, "A", 0., 4., 2.5)
    construct = ConstructPlan("TEST", [ScrewCandidate("L4", side, plan, safety=safety)])
    return construct, evaluate_construct_objectives(construct)


def test_session_workflow_window_and_strict_summary():
    session = PlanningSession("TEST")
    assert session.current_step == "load_case" and not session.summary()["has_volume"]
    assert session.summary()["feasible"] is None
    assert not session.undo() and not session.redo()
    for step in WORKFLOW_STEPS:
        session.set_step(step)
        assert session.current_step == step
    with TestCase().assertRaises(ValueError):
        session.set_step("unknown")
    session.volume, _, _ = _ramp()
    session.set_window(np.float32(40.), np.float32(400.))
    construct, report = _construct()
    session.update_construct(construct, report=report)
    summary = json.loads(json.dumps(session.summary(), allow_nan=False))
    assert summary["case_id"] == "TEST" and summary["current_step"] == "review_and_export"
    assert summary["has_volume"] and summary["has_construct"] and summary["feasible"]
    assert summary["screw_count"] == 1 and summary["can_undo"] and not summary["can_redo"]
    assert (summary["window_level"], summary["window_width"]) == (40., 400.)


def test_session_history_isolates_nested_arrays_and_restores_matching_reports():
    volume, _, _ = _ramp()
    session = PlanningSession("TEST", volume=volume)
    first, green = _construct()
    second, red = _construct("R", "red")
    session.update_construct(first, report=green)
    first.screws[0].plan.entry[0] = -999.
    green.breakdown["safety"]["green_count"] = 0
    assert session.construct.screws[0].plan.entry[0] == 10.
    assert session.objective_report.breakdown["safety"]["green_count"] == 1
    old_reference = session.construct
    session.update_construct(second, report=red)
    old_reference.screws.clear()
    second.screws.clear()
    red.violations.clear()
    session.set_window(50., 250.)
    assert session.undo() and session.can_redo
    assert session.construct.screws[0].side == "L" and session.objective_report.feasible
    assert session.undo() and not session.can_undo
    assert session.construct is None and session.objective_report is None
    assert session.redo() and session.redo() and not session.can_redo
    assert session.construct.screws[0].side == "R" and session.objective_report.violations
    assert session.summary()["feasible"] is False
    assert session.volume is volume and (session.window_level, session.window_width) == (50., 250.)


def test_session_new_edit_invalidates_redo_and_rejected_edits_preserve_history():
    session = PlanningSession("TEST")
    first, report = _construct()
    session.update_construct(first, report=report, record_history=False)
    assert not session.can_undo
    second, _ = _construct("R")
    session.update_construct(second)
    assert session.objective_report is None and session.undo()
    for invalid in (ConstructPlan("OTHER", []), ConstructPlan("TEST", first.screws * 2)):
        with TestCase().assertRaises(ValueError):
            session.update_construct(invalid)
        assert session.can_redo and session.objective_report.feasible
    session.update_construct(first)
    assert not session.redo() and session.objective_report is None
    assert session.undo() and session.objective_report.feasible


def test_session_export_uses_current_plan_report_title_and_comparison():
    rows = compare_pre_post_spinopelvic(SpinopelvicMetrics(sva_mm=60), SpinopelvicMetrics(sva_mm=20))
    session = PlanningSession("TEST", pre_post_rows=rows)
    with TemporaryDirectory() as root:
        target = Path(root) / "reports"
        with TestCase().assertRaisesRegex(ValueError, "construct"):
            session.export_report(target)
        assert not target.exists()
        construct, report = _construct()
        session.update_construct(construct, report=report)
        session.update_construct(_construct("R")[0])
        assert session.undo()
        paths = session.export_report(str(target), title="规划 <TEST>")
        assert set(paths) == {"json", "html"} and all(p.is_file() for p in paths.values())
        payload = json.loads(paths["json"].read_text(encoding="utf-8"))
        html = paths["html"].read_text(encoding="utf-8")
    assert payload["construct"] == construct.to_dict()
    assert payload["objective_report"] == report.to_dict()
    assert payload["spinopelvic_pre_post"] == pre_post_table_to_dict(rows)
    assert "规划 &lt;TEST&gt;" in html and "Feasible" in html and "L4" in html and "SVA" in html


def test_app_import_in_fresh_process_has_no_ui_rendering_or_scipy():
    probe = """
import sys
import app.session
import app.mpr_service
blocked = {"PyQt5", "pyvista", "pyvistaqt", "vtk", "vtkmodules", "scipy"}
loaded = blocked.intersection(name.partition(".")[0] for name in sys.modules)
assert not loaded, sorted(loaded)
"""
    result = subprocess.run([sys.executable, "-B", "-c", probe],
                            cwd=Path(__file__).resolve().parents[1],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
