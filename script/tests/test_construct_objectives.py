from __future__ import annotations

import json
import math
from dataclasses import replace
from unittest import TestCase

import numpy as np

from implant_lib import ScrewSpec
from planning.anatomy.safety import SafetyFeedback
from planning.construct import (
    ConstructObjectiveReport, ConstructPlan, RodPlan, ScrewCandidate,
    evaluate_construct_objectives, fit_rod_from_screws,
)
from planning.plan import Plan


_CORNER = [[0, 0, 0], [12, 0, 0], [12, 12, 0]]


def _screws(points=_CORNER, side="L"):
    return [
        ScrewCandidate(
            f"L{i}", side, Plan(point, [0, 0, 1], 40, 6),
            tulip_center_lps=np.array(point, dtype=float),
            safety=SafetyFeedback("green", "A", 0, 5, 3),
        )
        for i, point in enumerate(points, 1)
    ]


def test_straight_rod_filters_side_and_preserves_input_order():
    left = _screws([[1, 2, 3], [3, 4, 5], [5, 6, 7]])
    right = _screws(side="R")
    rod = fit_rod_from_screws([left[2], right[0], left[1], left[0]], "L")
    assert rod.levels == ["L3", "L2", "L1"]
    assert rod.bend_angles_deg == [0.0] and rod.max_bend_deg == 0
    assert rod.tulip_offsets_mm == {"L3": 0.0, "L2": 0.0, "L1": 0.0}
    np.testing.assert_array_equal(rod.control_points_lps, [[5, 6, 7], [3, 4, 5], [1, 2, 3]])


def test_turning_angles_match_90_and_30_degree_polyline():
    points = _CORNER + [[12, 12 + 6 * math.sqrt(3), 6]]
    rod = fit_rod_from_screws(_screws(points), "L")
    np.testing.assert_array_equal(rod.control_points_lps, points)
    np.testing.assert_allclose(rod.bend_angles_deg, [90, 30], atol=1e-10)
    assert rod.max_bend_deg == 90


def test_free_endpoint_smoothing_matches_three_point_solution():
    screws = _screws()
    rod = fit_rod_from_screws(screws, "L", smooth_lambda=1.0)
    # With D2 = [1, -2, 1] the correction is -D2.T @ (D2 @ P) / 7.
    expected = np.array([[12, -12, 0], [60, 24, 0], [96, 72, 0]]) / 7
    np.testing.assert_allclose(rod.control_points_lps, expected)
    assert 0 < rod.max_bend_deg < fit_rod_from_screws(screws, "L").max_bend_deg
    offsets = np.array(list(rod.tulip_offsets_mm.values()))
    assert np.isfinite(offsets).all() and np.all(offsets > 0)
    np.testing.assert_allclose(offsets, np.linalg.norm(expected - _CORNER, axis=1))
    np.testing.assert_array_equal([s.tulip_center_lps for s in screws], _CORNER)


def test_large_smoothing_preserves_position_and_converges_to_linear_fit():
    points = np.asarray(_CORNER) + [200, -150, 90]
    rod = fit_rod_from_screws(_screws(points), "L", smooth_lambda=1e20)
    expected = points.mean(axis=0) + np.array([[-6, -6, 0], [0, 0, 0], [6, 6, 0]])
    np.testing.assert_allclose(rod.control_points_lps, expected, rtol=0, atol=1e-10)
    assert rod.max_bend_deg == 0.0


def test_two_screw_rod_uses_resolved_centers_without_bending():
    screws = _screws(side="R")[:2]
    for screw in screws:
        screw.tulip_center_lps = None
        screw.spec = ScrewSpec(6, 4, 40, 2.5, 8, -3)
    rod = fit_rod_from_screws(screws, "R", smooth_lambda=3, diameter_mm=6, material="CoCr")
    assert rod.side == "R" and rod.diameter_mm == 6 and rod.material == "CoCr"
    assert rod.bend_angles_deg == [] and rod.max_bend_deg == 0.0
    assert rod.tulip_offsets_mm == {"L1": 0.0, "L2": 0.0}
    np.testing.assert_array_equal(rod.control_points_lps, [[0, 0, -3], [12, 0, -3]])


def test_fit_rejects_incomplete_duplicate_or_degenerate_input():
    a, b, _ = _screws()
    for screws in ([a], [a, _screws(side="R")[0]], [a, a],
                   [a, replace(b, tulip_center_lps=None)],
                   [a, replace(b, tulip_center_lps=a.tulip_center_lps)]):
        with TestCase().assertRaises(ValueError):
            fit_rod_from_screws(screws, "L")
    for options in ({"smooth_lambda": -1}, {"smooth_lambda": np.nan}, {"diameter_mm": 0}):
        with TestCase().assertRaises(ValueError):
            fit_rod_from_screws([a, b], "L", **options)


def test_rod_validation_rejects_duplicate_levels_and_negative_maximum():
    rod = RodPlan("L", ["L1", "L2"], np.array(_CORNER[:2]))
    with TestCase().assertRaisesRegex(ValueError, "duplicate"):
        replace(rod, levels=["L1", "L1"]).validate()
    with TestCase().assertRaisesRegex(ValueError, "max_bend_deg"):
        replace(rod, max_bend_deg=-0.1).validate()


def test_evaluation_runs_construct_validation_first():
    screw = _screws()[0]
    with TestCase().assertRaisesRegex(ValueError, "duplicate screw"):
        evaluate_construct_objectives(ConstructPlan("PHANTOM", [screw, screw]))


def test_safety_counts_and_missing_are_independent_of_weights():
    screws = _screws()
    screws[0].safety = SafetyFeedback("red", "C", 3, 5, 3, violations=["wall"])
    screws[1].safety = SafetyFeedback("yellow", "B", 1, 5, 3, violations=["wall"])
    plan = ConstructPlan("PHANTOM", screws)
    report = evaluate_construct_objectives(plan, weights={"safety": 0})
    assert not report.feasible and report.total_cost == 0
    safety = report.breakdown["safety"]
    assert [safety[f"{color}_count"] for color in ("red", "yellow", "green")] == [1, 1, 1]
    assert safety["hard_violation_count"] == 1
    assert "L1 L" in report.violations[0]
    screws[0].safety.missing = ["facet"]
    assert len(evaluate_construct_objectives(plan).violations) == 1
    screws[0].safety = SafetyFeedback("green", "A", 0, 5, 3, missing=["facet"])
    incomplete = evaluate_construct_objectives(plan)
    assert not incomplete.feasible and "facet" in incomplete.violations[0]
    screws[0].safety.missing.clear()
    assert evaluate_construct_objectives(plan).feasible


def test_rod_hard_limits_allow_equality_and_reject_excess():
    screws = _screws()
    corner = fit_rod_from_screws(screws, "L")
    plan = ConstructPlan("PHANTOM", screws, [corner])
    report = evaluate_construct_objectives(plan)
    assert not report.feasible and "bend" in report.violations[0]
    assert evaluate_construct_objectives(plan, max_bend_limit_deg=90).feasible
    smooth = fit_rod_from_screws(screws, "L", smooth_lambda=1)
    plan.rods = [smooth]
    peak = smooth.tulip_offsets_mm["L2"]
    assert evaluate_construct_objectives(plan, max_tulip_offset_mm=peak).feasible
    report = evaluate_construct_objectives(plan, max_tulip_offset_mm=4)
    assert not report.feasible and len(report.violations) == 1
    assert "L2" in report.violations[0] and "offset" in report.violations[0]


def test_rod_statistics_pool_all_offsets_and_turns():
    left = _screws(_CORNER + [[12, 24, 0]])
    right = _screws(side="R")
    rods = [fit_rod_from_screws(left, "L"), fit_rod_from_screws(right, "R", smooth_lambda=1)]
    report = evaluate_construct_objectives(ConstructPlan("PHANTOM", left + right, rods))
    align = report.breakdown["rod_alignment"]
    bend = report.breakdown["rod_bend"]
    assert align["offset_count"] == 7 and bend["angle_count"] == 3
    assert align["max_offset_mm"] == rods[1].tulip_offsets_mm["L2"]
    assert math.isclose(align["rms_offset_mm"], (24 / 7) * math.sqrt(3 / 7))
    assert bend["max_bend_deg"] == 90
    assert math.isclose(bend["mean_bend_deg"], (90 + rods[1].max_bend_deg) / 3)


def test_fill_penalty_is_zero_inside_and_monotone_outside():
    screw = _screws()[0]
    screw.scores["fill_ratio"] = 0.25
    plan = ConstructPlan("PHANTOM", [screw])

    def penalty(ratio):
        screw.safety.pedicle_fill_ratio = ratio
        return evaluate_construct_objectives(plan).breakdown["pedicle_fill"]["cost"]

    assert penalty(0.55) == penalty(0.7) == penalty(0.85) == 0
    assert penalty(0.3) > penalty(0.45) > 0
    assert penalty(1.1) > penalty(0.95) > 0
    assert math.isclose(penalty(None), 0.30)


def test_mechanics_normalizes_newtons_and_weights_screws_equally():
    screws = _screws()
    screws[0].scores = {"mechanical_score": 1.0, "pullout_force_n": 850.0}
    screws[1].scores = {"stability_score": 0.25}
    screws[2].scores = {"stability_score": np.nan}
    mechanics = evaluate_construct_objectives(ConstructPlan("PHANTOM", screws)).breakdown["biomechanics"]
    assert mechanics["count"] == 2 and mechanics["missing_count"] == 1
    assert mechanics["mean_score"] == mechanics["cost"] == 0.5


def test_weights_override_only_selected_terms():
    screw = _screws()[0]
    screw.scores = {"mechanical_score": 0.75, "fill_ratio": 0.45}
    plan = ConstructPlan("PHANTOM", [screw])
    default = evaluate_construct_objectives(plan)
    custom = evaluate_construct_objectives(plan, weights={"pedicle_fill": 3.0})
    assert math.isclose(default.total_cost, 0.25 + 0.1)
    assert math.isclose(custom.total_cost, 0.25 + 3 * 0.1)
    assert custom.breakdown["biomechanics"]["weight"] == 1.0
    assert custom.feasible and not custom.violations


def test_absent_observations_are_explicit_and_json_is_strict():
    screw = replace(_screws()[0], safety=None, scores={"fill_ratio": np.inf})
    report = evaluate_construct_objectives(ConstructPlan("PHANTOM", [screw]))
    assert isinstance(report, ConstructObjectiveReport)
    data = report.to_dict()
    assert json.loads(json.dumps(data, allow_nan=False)) == data
    assert report.total_cost == 0.0
    assert report.breakdown["safety"]["unassessed_count"] == 1
    assert report.breakdown["safety"]["green_count"] == 0
    assert report.breakdown["biomechanics"]["mean_score"] is None
    assert report.breakdown["pedicle_fill"]["mean_penalty"] is None
    assert report.breakdown["rod_alignment"]["rms_offset_mm"] is None
    assert report.breakdown["rod_bend"]["max_bend_deg"] is None


def test_invalid_objective_settings_are_rejected():
    plan = ConstructPlan("PHANTOM", _screws())
    for options in ({"fill_target_range": (0.85, 0.55)}, {"weights": {"unknown": 1}},
                    {"weights": {"safety": np.inf}}, {"weights": {"rod_bend": -1}},
                    {"max_tulip_offset_mm": -1}, {"max_bend_limit_deg": np.nan}):
        with TestCase().assertRaises(ValueError):
            evaluate_construct_objectives(plan, **options)
