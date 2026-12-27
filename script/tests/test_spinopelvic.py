from __future__ import annotations

import json
import math
import subprocess
import sys
from dataclasses import fields, replace
from pathlib import Path
from unittest import TestCase

import numpy as np

from planning.metrics import (
    PrePostMetricRow, SpinopelvicLandmarks, SpinopelvicMetrics,
    compare_pre_post_spinopelvic, compute_spinopelvic_metrics, pre_post_table_to_dict,
)


def _endplate(center, slope_deg):
    angle = math.radians(slope_deg)
    # The lateral component must not affect a sagittal measurement.
    half = np.array([6, -20 * math.cos(angle), -20 * math.sin(angle)])
    return center + half, center - half


def _sagittal(ss=35.0, pt=15.0, l1_slope=-12.0):
    midpoint = np.array([8.0, 30.0, 25.0])
    anterior, posterior = _endplate(midpoint, ss)
    l1_a, l1_p = _endplate(midpoint + [3, -10, 180], l1_slope)
    angle = math.radians(pt)
    hip = midpoint - [0, 100 * math.sin(angle), 100 * math.cos(angle)]
    half_axis = np.array([75.0, 6.0, -4.0])
    return SpinopelvicLandmarks(
        s1_anterior_lps=anterior, s1_posterior_lps=posterior,
        l1_anterior_lps=l1_a, l1_posterior_lps=l1_p,
        c7_center_lps=posterior + [10, -32, 450],
        femoral_head_left_lps=hip + half_axis, femoral_head_right_lps=hip - half_axis,
    )


def test_sagittal_geometry_uses_bilateral_hip_midpoint_and_downward_normal():
    m = compute_spinopelvic_metrics(_sagittal())
    np.testing.assert_allclose([m.ss_deg, m.pt_deg, m.pi_deg, m.ll_deg, m.pi_ll_deg],
                               [35, 15, 50, 47, 3], rtol=0, atol=1e-10)
    assert abs(m.pi_deg - (m.pt_deg + m.ss_deg)) < 1e-9
    assert m.sva_mm == 32 and m.coronal_cobb_deg is None


def test_signed_sagittal_angles_and_unsigned_incidence():
    for ss, pt, l1 in [(35, -10, 5), (-5, 20, 3), (62, 35, -3), (5, -12, 0)]:
        m = compute_spinopelvic_metrics(_sagittal(ss, pt, l1))
        np.testing.assert_allclose([m.ss_deg, m.pt_deg, m.pi_deg, m.ll_deg],
                                   [ss, pt, abs(ss + pt), ss - l1], rtol=0, atol=1e-9)


def test_negative_pi_ll_and_translation_invariance():
    points = _sagittal(l1_slope=-25)
    before = compute_spinopelvic_metrics(points)
    assert math.isclose(before.pi_ll_deg, -10.0)
    shift = np.array([570.0, -130.0, 240.0])
    translated = SpinopelvicLandmarks(**{
        key: None if point is None else point + shift for key, point in points.to_dict().items()
    })
    after = compute_spinopelvic_metrics(translated)
    for row in compare_pre_post_spinopelvic(before, after):
        if row.metric != "coronal_cobb_deg":
            assert abs(row.delta) < 1e-9


def test_sva_uses_only_posterior_s1_corner_and_c7_with_anterior_positive():
    for c7_y, expected in [(5, 15), (20, 0), (50, -30)]:
        points = SpinopelvicLandmarks(s1_posterior_lps=np.array([4, 20, 0]),
                                      c7_center_lps=np.array([-5, c7_y, 440]))
        assert compute_spinopelvic_metrics(points) == SpinopelvicMetrics(sva_mm=expected)


def test_cobb_uses_coronal_projection_and_acute_angle_of_lines():
    for angle, expected in [(0, 0), (25, 25), (-25, 25), (90, 90), (155, 25)]:
        theta = math.radians(angle)
        points = SpinopelvicLandmarks(
            cobb_upper_left_lps=np.array([20, 18, 230]),
            cobb_upper_right_lps=np.array([-20, 5, 230]),
            cobb_lower_left_lps=np.array([40 * math.cos(theta), 45, 40 * math.sin(theta)]),
            cobb_lower_right_lps=np.array([0, -27, 0]),
        )
        m = compute_spinopelvic_metrics(points)
        assert math.isclose(m.coronal_cobb_deg, expected, abs_tol=1e-10)
        assert m.pi_deg is None and m.ll_deg is None and m.sva_mm is None


def test_single_hip_and_partial_landmarks_leave_independent_results_available():
    base = _sagittal()
    hip = (base.femoral_head_left_lps + base.femoral_head_right_lps) / 2
    for side in ("left", "right"):
        points = SpinopelvicLandmarks(
            s1_anterior_lps=base.s1_anterior_lps, s1_posterior_lps=base.s1_posterior_lps,
            l1_posterior_lps=base.l1_posterior_lps, **{f"femoral_head_{side}_lps": hip},
        )
        m = compute_spinopelvic_metrics(points)
        np.testing.assert_allclose([m.ss_deg, m.pt_deg, m.pi_deg], [35, 15, 50])
        assert m.ll_deg is None and m.pi_ll_deg is None and m.sva_mm is None
    no_hips = replace(base, femoral_head_left_lps=None, femoral_head_right_lps=None)
    m = compute_spinopelvic_metrics(no_hips)
    assert m.pt_deg is None and m.pi_deg is None and m.pi_ll_deg is None
    np.testing.assert_allclose([m.ss_deg, m.ll_deg, m.sva_mm], [35, 47, 32])


def test_coincident_hip_projections_are_valid_when_hip_to_sacrum_is_defined():
    base = _sagittal()
    hip = (base.femoral_head_left_lps + base.femoral_head_right_lps) / 2
    points = replace(base, femoral_head_left_lps=hip + [70, 0, 0],
                     femoral_head_right_lps=hip - [70, 0, 0])
    assert math.isclose(compute_spinopelvic_metrics(points).pi_deg, 50)


def test_all_missing_returns_seven_nulls():
    m = compute_spinopelvic_metrics(SpinopelvicLandmarks())
    assert len(m.to_dict()) == 7 and all(value is None for value in m.to_dict().values())


def test_pre_post_order_units_signed_deltas_and_missing_data():
    pre = SpinopelvicMetrics(sva_mm=65, pt_deg=23, pi_deg=51, ss_deg=28,
                             ll_deg=35, pi_ll_deg=16)
    post = SpinopelvicMetrics(coronal_cobb_deg=15, sva_mm=-5, pt_deg=16,
                              pi_deg=51, ss_deg=35, ll_deg=48)
    rows = compare_pre_post_spinopelvic(pre, post)
    assert all(isinstance(row, PrePostMetricRow) for row in rows)
    assert [row.metric for row in rows] == [
        "coronal_cobb_deg", "sva_mm", "pt_deg", "pi_deg", "ss_deg", "ll_deg", "pi_ll_deg",
    ]
    assert [row.unit for row in rows] == ["deg", "mm", "deg", "deg", "deg", "deg", "deg"]
    assert [row.delta for row in rows] == [None, -70, -7, 0, 7, 13, None]
    assert [(r.pre, r.post) for r in rows] == [
        (None, 15), (65, -5), (23, 16), (51, 51), (28, 35), (35, 48), (16, None),
    ]
    assert all("参考" in r.reference_note for r in rows)
    assert "50 mm" in rows[1].reference_note and "20 deg" in rows[2].reference_note
    assert "10 deg" in rows[6].reference_note


def test_all_projected_endplate_pairs_reject_zero_length():
    for start, end, ignored_axis in (
        ("s1_anterior_lps", "s1_posterior_lps", 0),
        ("l1_anterior_lps", "l1_posterior_lps", 0),
        ("cobb_upper_left_lps", "cobb_upper_right_lps", 1),
        ("cobb_lower_left_lps", "cobb_lower_right_lps", 1),
    ):
        for shift in (0, 10):
            points = SpinopelvicLandmarks(**{start: np.zeros(3), end: np.eye(3)[ignored_axis] * shift})
            with TestCase().assertRaisesRegex(ValueError, "zero projected length"):
                points.validate()
            with TestCase().assertRaises(ValueError):
                compute_spinopelvic_metrics(points)


def test_degenerate_hip_to_sacrum_direction_is_rejected():
    points = SpinopelvicLandmarks(s1_anterior_lps=np.array([1, -10, 0]),
                                  s1_posterior_lps=np.array([1, 10, 0]),
                                  femoral_head_left_lps=np.array([80, 0, 0]))
    with TestCase().assertRaisesRegex(ValueError, "hip axis"):
        points.validate()


def test_invalid_coordinates_are_rejected_even_in_incomplete_pairs():
    for field in fields(SpinopelvicLandmarks):
        for point in (np.zeros(2), np.zeros((1, 3)), np.array([0, np.nan, 1]),
                      np.array([np.inf, 1, 2]), np.array([2, 3, -np.inf]), np.ones(3, dtype=complex)):
            with TestCase().assertRaisesRegex(ValueError, field.name):
                SpinopelvicLandmarks(**{field.name: point}).validate()


def test_landmarks_metrics_and_table_export_strict_json():
    points = _sagittal()
    pre = compute_spinopelvic_metrics(points)
    post = SpinopelvicMetrics(sva_mm=np.float32(-3.5))
    rows = compare_pre_post_spinopelvic(pre, post)
    data = pre_post_table_to_dict(rows)
    assert data == [row.to_dict() for row in rows]
    for value in (points.to_dict(), pre.to_dict(), post.to_dict(), data):
        assert json.loads(json.dumps(value, allow_nan=False)) == value
    assert data[0]["delta"] is None and data[1]["delta"] == -35.5
    restored = SpinopelvicLandmarks(**points.to_dict())
    assert compute_spinopelvic_metrics(restored) == pre


def test_metrics_import_is_headless_in_fresh_process():
    probe = """
import sys
import planning.metrics
blocked = {"PyQt5", "pyvista", "pyvistaqt", "vtk", "vtkmodules", "SimpleITK", "scipy", "matplotlib"}
loaded = blocked.intersection(name.partition(".")[0] for name in sys.modules)
assert not loaded, sorted(loaded)
"""
    result = subprocess.run([sys.executable, "-B", "-c", probe],
                            cwd=Path(__file__).resolve().parents[1],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
