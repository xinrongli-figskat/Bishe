"""Analytic plane distances exercise the real safety checks and feedback rules."""

import math
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from planning.anatomy.safety import (
    SafetyFeedback, classify_gr_grade, estimate_entry_obliquity_deg, evaluate_safety_feedback,
)
from planning.coords import CTGeometry
from planning.trajectory import Trajectory


class _Plane:
    """Signed distance to a plane perpendicular to one coordinate axis."""

    def __init__(self, axis, position):
        self.axis = axis
        self.position = position

    def query(self, points):
        return points[:, self.axis] - self.position


class _Bone:
    """Entry at y=0, inward along +y, with a lateral wall at x=wall."""

    def __init__(self, wall):
        self.wall = wall

    def query(self, points):
        return np.maximum(-points[:, 1], points[:, 0] - self.wall)


# The shaft spans x in [-3, 3] and y in [0, 10]. The tip probe is at y=12.
_TRAJ = Trajectory([0, 0, 0], [0, 1, 0], length=10.0, diameter=6.0)
_BONE = _Bone(5.0)
_CANAL = _Plane(0, -5.0)


def _tilted(degrees):
    angle = math.radians(degrees)
    return Trajectory([0, 0, 0], [0, math.cos(angle), math.sin(angle)], 10.0, diameter=2.0)


def test_gr_grade_boundaries():
    assert classify_gr_grade(-1.0) == "A"
    for edge, grade, above in ((0.0, "A", "B"), (2.0, "B", "C"),
                               (4.0, "C", "D"), (6.0, "D", "E")):
        assert classify_gr_grade(edge) == grade
        assert classify_gr_grade(math.nextafter(edge, math.inf)) == above
    for value in (math.nan, math.inf, -math.inf):
        assert classify_gr_grade(value) == "E"


def test_grade_a_green_and_measurements():
    feedback = evaluate_safety_feedback(_TRAJ, _BONE, _CANAL, pedicle_fill_ratio=0.75)
    assert isinstance(feedback, SafetyFeedback)
    assert (feedback.gr_grade, feedback.status) == ("A", "green")
    assert feedback.max_breach_mm == 0.0
    assert feedback.min_canal_dist_mm == 2.0
    assert feedback.tip_margin_mm == 5.0
    assert math.isclose(feedback.entry_obliquity_deg, 0.0, abs_tol=1e-6)
    assert feedback.pedicle_fill_ratio == 0.75
    assert feedback.violations == []


def test_grade_b_with_only_wall_violation_is_yellow():
    for breach in (1.0, 2.0):
        feedback = evaluate_safety_feedback(_TRAJ, _Bone(3.0 - breach), _CANAL)
        assert (feedback.gr_grade, feedback.status) == ("B", "yellow")
        assert feedback.max_breach_mm == breach
        assert feedback.violations == ["wall"]
        assert feedback.missing == []


def test_grade_c_red_even_without_canal():
    for canal in (_CANAL, None):
        feedback = evaluate_safety_feedback(_TRAJ, _Bone(0.5), canal)
        assert (feedback.gr_grade, feedback.status) == ("C", "red")
        assert feedback.max_breach_mm == 2.5
        assert feedback.violations == ["wall"]


def test_canal_violation_overrides_grade_b():
    feedback = evaluate_safety_feedback(_TRAJ, _Bone(1.0), _CANAL, canal_margin=2.1)
    assert (feedback.gr_grade, feedback.status) == ("B", "red")
    assert feedback.violations == ["wall", "canal"]


def test_tip_violation_overrides_grade_a():
    feedback = evaluate_safety_feedback(_TRAJ, _Plane(1, 12.0), _CANAL, tip_margin=3.0)
    assert (feedback.gr_grade, feedback.status) == ("A", "red")
    assert feedback.tip_margin_mm == -1.0
    assert feedback.violations == ["tip"]


def test_missing_canal_downgrades_grade_a():
    feedback = evaluate_safety_feedback(_TRAJ, _BONE)
    assert (feedback.gr_grade, feedback.status) == ("A", "yellow")
    assert feedback.min_canal_dist_mm is None
    assert feedback.pedicle_fill_ratio is None
    assert feedback.violations == []


def test_nonfinite_shaft_distance_preserved_and_red():
    empty = evaluate_safety_feedback(_TRAJ, _BONE, _CANAL, entry_zone=_TRAJ.length)
    assert math.isnan(empty.max_breach_mm)
    assert (empty.gr_grade, empty.status) == ("E", "red")
    for value in (math.inf, -math.inf):
        feedback = evaluate_safety_feedback(_TRAJ, _Plane(0, -value), _CANAL)
        assert feedback.max_breach_mm == value
        assert (feedback.gr_grade, feedback.status) == ("E", "red")


def test_hard_violations_make_grade_a_red():
    for violation in ("facet", "endplate", "diameter"):
        # In grid coordinates the shaft spans z=2..8. Only the chosen check fails.
        regions = SimpleNamespace(
            grid=CTGeometry([-5, 0, -5], [1, 1, 1]), step=1.0, posterior_limit=0.0,
            lower=np.zeros((11, 11)),
            upper=np.full((11, 11), 8 if violation == "endplate" else 10),
            facets={"left": np.array([[0.0 if violation == "facet" else 20.0, 0.0, 0.0]])},
        )
        feedback = evaluate_safety_feedback(
            _TRAJ, _BONE, _CANAL, regions=regions, side_lps="left",
            pedicle_min_width_mm=6.0 if violation == "diameter" else 8.0,
        )
        assert feedback.max_breach_mm == 0.0
        assert (feedback.gr_grade, feedback.status) == ("A", "red")
        assert feedback.violations == [violation]


def test_missing_required_regions_make_incomplete_report_red():
    feedback = evaluate_safety_feedback(_TRAJ, _BONE, _CANAL, pedicle_min_width_mm=8.0)
    assert feedback.violations == []
    assert feedback.missing == ["endplate", "facet"]
    assert feedback.status == "red"


def test_skive_warning_at_40_degrees():
    feedback = evaluate_safety_feedback(_tilted(40), _BONE, _CANAL)
    assert math.isclose(feedback.entry_obliquity_deg, 40.0, abs_tol=1e-6)
    assert (feedback.gr_grade, feedback.status) == ("A", "yellow")
    assert feedback.violations == ["skive_warn"]


def test_high_skive_at_60_degrees():
    feedback = evaluate_safety_feedback(_tilted(60), _BONE, _CANAL)
    assert math.isclose(feedback.entry_obliquity_deg, 60.0, abs_tol=1e-6)
    assert (feedback.gr_grade, feedback.status) == ("A", "red")
    assert feedback.violations == ["skive_high"]


def test_skive_warning_preserves_hard_failure():
    feedback = evaluate_safety_feedback(_tilted(40), _BONE, _CANAL, canal_margin=5.0)
    assert feedback.status == "red"
    assert feedback.violations == ["canal", "skive_warn"]


def test_default_skive_thresholds_are_inclusive():
    for degrees, status, labels in (
        (34.9999, "green", []),
        (35.0, "yellow", ["skive_warn"]),
        (35.0001, "yellow", ["skive_warn"]),
        (49.9999, "yellow", ["skive_warn"]),
        (50.0, "red", ["skive_high"]),
        (50.0001, "red", ["skive_high"]),
    ):
        feedback = evaluate_safety_feedback(_tilted(degrees), _BONE, _CANAL)
        assert (feedback.status, feedback.violations) == (status, labels), degrees


def test_custom_thresholds_and_step_override():
    warn = evaluate_safety_feedback(_tilted(60), _BONE, _CANAL, skive_high_deg=65.0)
    assert (warn.status, warn.violations) == ("yellow", ["skive_warn"])
    high = evaluate_safety_feedback(_tilted(40), _BONE, _CANAL, skive_high_deg=40.0)
    assert (high.status, high.violations) == ("red", ["skive_high"])
    safe = evaluate_safety_feedback(_tilted(40), _BONE, _CANAL, skive_warn_deg=45.0)
    assert (safe.status, safe.violations) == ("green", [])
    unknown = evaluate_safety_feedback(_tilted(60), _BONE, _CANAL, obliquity_step_mm=0.0)
    assert unknown.entry_obliquity_deg is None
    assert (unknown.status, unknown.violations) == ("green", [])


def test_constant_field_has_no_skive_warning():
    bone = SimpleNamespace(query=lambda points: np.full(len(points), -1.0))
    feedback = evaluate_safety_feedback(_TRAJ, bone, _CANAL)
    assert feedback.entry_obliquity_deg is None
    assert (feedback.status, feedback.violations) == ("green", [])


def test_obliquity_samples_six_world_points_once_and_folds_obtuse_angles():
    traj = Trajectory([1, 2, 3], [1, 1, 0], 10.0)
    bone = SimpleNamespace(query=Mock(side_effect=_Plane(0, 1.0).query))
    angle = estimate_entry_obliquity_deg(traj, bone, step_mm=0.25)
    assert math.isclose(angle, 45.0, abs_tol=1e-6)
    bone.query.assert_called_once()
    points = bone.query.call_args.args[0]
    offsets = np.eye(3) * 0.25
    assert points.shape == (6, 3)
    assert set(map(tuple, points - traj.entry)) == set(map(tuple, np.vstack([offsets, -offsets])))
    assert estimate_entry_obliquity_deg(_TRAJ, _Plane(0, 0.0)) == 90.0


def test_invalid_samples_steps_and_weak_gradient_return_none():
    bone = SimpleNamespace(query=Mock())
    for step in (0.0, -0.5, math.nan, math.inf):
        assert estimate_entry_obliquity_deg(_TRAJ, bone, step) is None
    bone.query.assert_not_called()
    for value in (math.nan, math.inf, -math.inf):
        bone.query.return_value = np.array([0., 0., 0., 0., 0., value])
        assert estimate_entry_obliquity_deg(_TRAJ, bone) is None
    bone.query.side_effect = lambda points: points[:, 1] * 1e-7
    assert estimate_entry_obliquity_deg(_TRAJ, bone) is None
    bone.query.side_effect = lambda points: np.sign(points[:, 1]) * 1e308
    assert estimate_entry_obliquity_deg(_TRAJ, bone) is None
