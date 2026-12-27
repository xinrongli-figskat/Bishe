from __future__ import annotations

import json
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from planning.anatomy.safety import SafetyFeedback
from planning.construct import (
    ConstructOptimizationResult, OsteotomySpec, RankedConstruct, ScrewCandidate,
    evaluate_construct_objectives, optimize_construct,
)
from planning.plan import Plan


_LEVELS = ("L3", "L4", "L5")
_ALIGNED = (0, 0, 1, 1, 0, 0)


def _candidate(level="L4", side="L", shift=0.0, score=0.95, red=False):
    x = (15 if side == "L" else -15) + shift
    center = np.array([x, 20, 30 * (1 - _LEVELS.index(level))], dtype=float)
    safety = (SafetyFeedback("red", "C", 3, 5, 3, violations=["wall"]) if red
              else SafetyFeedback("green", "A", 0, 5, 3))
    return ScrewCandidate(
        level, side, Plan(center, [0, -1, 0], 40, 6, level=level, side=side),
        tulip_center_lps=center, safety=safety, scores={"mechanical_score": score},
    )


def _bilateral(right_shift=3.0):
    pools = {}
    for level in _LEVELS:
        for side in ("L", "R"):
            if level == "L4":
                shift = 6.0 if side == "L" else right_shift
                pools[level, side] = [_candidate(level, side, shift), _candidate(level, side, score=0.94)]
            else:
                pools[level, side] = [_candidate(level, side), _candidate(level, side, score=0.60)]
    return pools


def test_exhaustive_trades_small_mechanical_gain_for_bilateral_alignment():
    pools = _bilateral()
    result = optimize_construct("PHANTOM", _LEVELS, pools, exhaustive_limit=64)
    assert isinstance(result, ConstructOptimizationResult)
    assert result.method == "exhaustive"
    assert result.evaluated_count == result.feasible_count == 64
    assert result.top_results[0].candidate_indices == _ALIGNED
    assert result.best_report.feasible
    assert math.isclose(result.best_report.total_cost, 1 - (4 * 0.95 + 2 * 0.94) / 6)
    assert [rod.max_bend_deg for rod in result.best_plan.rods] == [0, 0]
    single_best = {slot: pool[:1] for slot, pool in pools.items()}
    bent = optimize_construct("PHANTOM", _LEVELS, single_best)
    assert bent.best_report.feasible and bent.best_plan.rods[0].max_bend_deg > 20
    assert result.best_report.total_cost < bent.best_report.total_cost


def test_hard_feasibility_precedes_cost_even_with_zero_safety_weight():
    pool = [_candidate(score=1.0, red=True), _candidate(score=0.2)]
    pools = {("L4", "L"): pool, ("L4", "R"): [_candidate(side="R")]}
    for limit in (1, 2):
        result = optimize_construct("PHANTOM", ["L4"], pools,
                                    exhaustive_limit=limit, weights={"safety": 0.0})
        assert result.feasible_count == 1 and result.evaluated_count == 2
        best, red = result.top_results
        assert best.report.feasible and not red.report.feasible
        assert best.report.total_cost > red.report.total_cost
        assert best.candidate_indices == (1, 0)


def test_descent_matches_exhaustive_with_distinct_full_evaluations_only():
    pools = _bilateral()
    exact = optimize_construct("PHANTOM", _LEVELS, pools)
    with patch("planning.construct.optimizer.evaluate_construct_objectives",
               wraps=evaluate_construct_objectives) as evaluate:
        result = optimize_construct("PHANTOM", _LEVELS, pools, exhaustive_limit=8, top_k=64)
    assert result.method == "coordinate_descent"
    assert result.best_plan.to_dict() == exact.best_plan.to_dict()
    assert result.best_report.to_dict() == exact.best_report.to_dict()
    assert result.evaluated_count == result.feasible_count == 10 < 64
    assert len(result.top_results) == len({r.candidate_indices for r in result.top_results}) == 10
    assert [r.candidate_indices for r in result.top_results[:3]] == [
        r.candidate_indices for r in exact.top_results
    ]
    plans = [call.args[0] for call in evaluate.call_args_list]
    assert sum(len(plan.screws) == 1 and not plan.rods for plan in plans) == 12
    assert sum(len(plan.screws) == 6 for plan in plans) == result.evaluated_count


def test_descent_applies_each_improvement_before_the_next_slot():
    result = optimize_construct("PHANTOM", _LEVELS, _bilateral(), exhaustive_limit=8,
                                max_rounds=1, top_k=64)
    assert result.evaluated_count == 7
    visited = {item.candidate_indices for item in result.top_results}
    assert (0, 0, 0, 0, 0, 0) in visited
    assert (0, 0, 1, 0, 0, 0) in visited
    assert (0, 0, 0, 1, 0, 0) not in visited
    assert result.top_results[0].candidate_indices == _ALIGNED


def test_descent_stops_at_local_optimum_when_both_rods_require_a_joint_change():
    # With equal bends, replacing just one screw leaves the peak bend unchanged.
    pools = _bilateral(right_shift=6.0)
    exact = optimize_construct("PHANTOM", _LEVELS, pools)
    local = optimize_construct("PHANTOM", _LEVELS, pools, exhaustive_limit=8)
    assert local.evaluated_count == 7
    assert local.top_results[0].candidate_indices == (0,) * 6
    assert local.best_report.total_cost > exact.best_report.total_cost


def test_all_red_returns_lowest_cost_infeasible_plan_for_both_methods():
    pools = {(level, "L"): [_candidate(level, score=0.1, red=True),
                           _candidate(level, score=0.9, red=True)] for level in _LEVELS}
    for limit in (1, 8):
        result = optimize_construct("PHANTOM", _LEVELS, pools, exhaustive_limit=limit)
        assert result.feasible_count == 0 and not result.best_report.feasible
        assert result.top_results[0].candidate_indices == (1, 1, 1)
        assert len(result.best_report.violations) == 3
        assert math.isclose(result.best_report.total_cost, 30.1)


def test_single_screw_needs_no_center_and_serializes_to_strict_json():
    screw = replace(_candidate(), tulip_center_lps=None, scores={"fill_ratio": np.nan})
    result = optimize_construct("PHANTOM", _LEVELS, {("L4", "L"): [screw]})
    assert result.best_plan.rods == [] and result.evaluated_count == 1
    assert result.feasible_count == 1 and len(result.top_results) == 1
    assert isinstance(result.top_results[0], RankedConstruct)
    data = result.to_dict()
    assert json.loads(json.dumps(data, allow_nan=False)) == data
    assert data["top_results"][0]["candidate_indices"] == [0]
    assert data["best_plan"] == data["top_results"][0]["plan"]
    assert data["best_report"] == data["top_results"][0]["report"]
    assert data["best_plan"]["screws"][0]["scores"]["fill_ratio"] is None


def test_single_slot_descent_counts_each_seed_once():
    pool = [_candidate(score=score) for score in (0.2, 0.9, 0.5)]
    result = optimize_construct("PHANTOM", ["L4"], {("L4", "L"): pool},
                                exhaustive_limit=2, top_k=2)
    assert result.method == "coordinate_descent"
    assert result.evaluated_count == result.feasible_count == 3
    assert [item.candidate_indices for item in result.top_results] == [(1,), (2,)]
    assert result.best_plan.rods == []


def test_stable_ties_use_level_then_left_right_order_and_truncate_top_k():
    pools = {("L4", "R"): [_candidate(side="R") for _ in range(3)],
             ("L4", "L"): [_candidate() for _ in range(2)]}
    for limit in (1, 6):
        a = optimize_construct("PHANTOM", ["L4"], pools, top_k=3, exhaustive_limit=limit)
        b = optimize_construct("PHANTOM", ["L4"], dict(reversed(list(pools.items()))),
                               top_k=3, exhaustive_limit=limit)
        assert a.to_dict() == b.to_dict()
        assert [s.side for s in a.best_plan.screws] == ["L", "R"]
        assert [r.candidate_indices for r in a.top_results] == [(0, 0), (0, 1), (0, 2)]
        assert a.feasible_count == a.evaluated_count == (4 if limit == 1 else 6)


def test_sparse_slots_preserve_level_order_and_forward_rod_and_objective_options():
    pools = {(level, "L"): pool[:1] for (level, side), pool in _bilateral().items() if side == "L"}
    pools["L5", "R"] = [replace(_candidate("L5", "R"), tulip_center_lps=None)]
    cut = OsteotomySpec("L4", "PSO", 15)
    pools["L3", "L"][0].scores["fill_ratio"] = 0.6
    result = optimize_construct(
        "PHANTOM", _LEVELS[::-1], pools, smooth_lambda=1, rod_diameter_mm=6, rod_material="CoCr",
        osteotomies=[cut], fill_target_range=(0.7, 0.8), max_bend_limit_deg=1,
        max_tulip_offset_mm=0.1, weights={"pedicle_fill": 2}, top_k=1,
    )
    plan = result.best_plan
    assert plan.case_id == "PHANTOM" and plan.osteotomies == [cut]
    rod, = plan.rods
    assert rod.side == "L" and rod.levels == ["L5", "L4", "L3"]
    assert rod.diameter_mm == 6 and rod.material == "CoCr"
    assert rod.tulip_offsets_mm["L4"] > 0.1
    assert not result.best_report.feasible
    assert any("bend" in reason for reason in result.best_report.violations)
    assert any("offset" in reason for reason in result.best_report.violations)
    assert math.isclose(result.best_report.breakdown["pedicle_fill"]["weighted_cost"], 0.2)


def test_invalid_levels_slots_and_candidates_are_rejected_before_search():
    valid = {("L4", "L"): [_candidate()]}
    for levels, pools in (
        ([], valid), ({"L4"}, valid), (["L4", "L4"], valid), ([""], valid), (_LEVELS, {}),
        (_LEVELS, {"L4": [_candidate()]}), (_LEVELS, {("L6", "L"): [_candidate()]}),
        (_LEVELS, {("L4", "X"): [_candidate()]}), (_LEVELS, {("L4", "L"): []}),
        (_LEVELS, {("L4", "L"): [_candidate(), _candidate(side="R")]}),
        (_LEVELS, {("L4", "L"): [replace(_candidate(), tulip_center_lps=np.full(3, np.nan))]}),
        (_LEVELS, {("L4", "L"): [_candidate()], ("L3", "L"): [
            _candidate("L3"), replace(_candidate("L3"), tulip_center_lps=None)]}),
    ):
        with TestCase().assertRaises(ValueError):
            optimize_construct("PHANTOM", levels, pools)


def test_search_controls_must_be_positive_integers():
    for name in ("top_k", "exhaustive_limit", "max_rounds"):
        for invalid in (0, -1, 1.5, True):
            with TestCase().assertRaisesRegex(ValueError, name):
                optimize_construct("PHANTOM", ["L4"], {("L4", "L"): [_candidate()]},
                                   **{name: invalid})


def test_optimizer_import_in_fresh_process_has_no_ui_or_heavy_dependencies():
    probe = """
import sys
from planning.construct import ConstructOptimizationResult, RankedConstruct, optimize_construct
blocked = {"PyQt5", "pyvista", "pyvistaqt", "vtk", "vtkmodules", "SimpleITK", "scipy", "matplotlib"}
loaded = blocked.intersection(name.partition(".")[0] for name in sys.modules)
assert not loaded, sorted(loaded)
"""
    result = subprocess.run([sys.executable, "-B", "-c", probe],
                            cwd=Path(__file__).resolve().parents[1],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
