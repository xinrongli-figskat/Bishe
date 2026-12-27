from __future__ import annotations

import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "script"))

from implant_lib import ScrewSpec
from planning.anatomy.distance_fields import DistanceField
from planning.anatomy.safety import evaluate_safety_feedback
from planning.biomechanics import estimate_pullout_force_varghese_surrogate
from planning.construct import (
    ScrewCandidate, export_construct_html, export_construct_json, optimize_construct,
)
from planning.coords import Volume
from planning.metrics import (
    SpinopelvicLandmarks, compare_pre_post_spinopelvic, compute_spinopelvic_metrics,
)
from planning.plan import Plan
from planning.providers import (
    ExistingPoseRegistrationAdapter, PassthroughMaskProvider, PedicleAnatomyLandmarkProvider,
)
from planning.trajectory import Trajectory, rot_z
from tests.phantoms import vertebra_phantom


_LEVELS = ("L3", "L4", "L5")
_SPEC = ScrewSpec(4.0, 2.5, 35.0, 2.5, 8.0, tulip_offset_mm=-5.0)
_FOAM = dict(density_kg_m3=160.0, insertion_depth_percent=100.0, reinsertion=0)
_OUT = ROOT / "result" / "smoke_m2_headless"


def _candidate(level, side, pedicle, translation, bone, canal, shift_mm, turn_deg):
    """Evaluate in the local phantom, then translate the whole placement into LPS."""
    sign = 1 if side == "R" else -1
    local = Plan(
        pedicle.entry_std + [-sign * shift_mm, 0, 0],
        rot_z(sign * turn_deg) @ pedicle.axis,
        _SPEC.length_mm, _SPEC.outer_diameter_mm, _SPEC.inner_diameter_mm, level, side,
    )
    traj = Trajectory(local.entry, local.axis, local.length, local.outer_diameter)
    feedback = evaluate_safety_feedback(
        traj, bone, canal, entry_zone=4.0,
        pedicle_fill_ratio=local.outer_diameter / pedicle.width_inscribed_outer,
    )
    # Synthetic foam experiment. The test angle is the commanded axis deviation.
    estimate = estimate_pullout_force_varghese_surrogate(
        **_FOAM, insertion_angle_deg=abs(turn_deg),
    )
    force = estimate["estimated_pullout_force_n"]
    assert force is not None and math.isfinite(force) and force > 0
    return ScrewCandidate(
        level, side, replace(local, entry=local.entry + translation),
        spec=_SPEC, safety=feedback, scores={"pullout_force_n": force},
    )


def _pools():
    mask, ct = vertebra_phantom()
    volume = Volume.from_sitk(ct)
    mask = PassthroughMaskProvider(mask).segment(volume)
    anatomy = PedicleAnatomyLandmarkProvider().localize(volume, mask)
    assert anatomy.status == "ok", anatomy.status
    pedicles = {p.side_lps: p for p in anatomy.sides.values()}
    bone = DistanceField.from_mask(anatomy.bone_mask)
    canal = DistanceField.from_mask(anatomy.canal_mask)
    pools = {}
    for level, height in zip(_LEVELS, (45.0, 0.0, -45.0)):
        transform = np.eye(4)
        transform[2, 3] = height
        pose = ExistingPoseRegistrationAdapter(transform).align(volume, volume)
        for side, name in (("L", "left"), ("R", "right")):
            pedicle = pedicles[name]
            assert pedicle.status == "ok", (name, pedicle.status)
            oblique = (1.0, 2.0) if level == "L4" else (0.0, -5.0)
            pool = [
                _candidate(level, side, pedicle, pose[:3, 3], bone, canal, shift, turn)
                for shift, turn in ((0.0, 0.0), oblique, (0.0, 20.0))
            ]
            aligned, tilted, breach = (s.safety for s in pool)
            assert aligned.status == "green" and aligned.gr_grade == "A", aligned
            assert tilted.status != "red", tilted
            assert breach.status == "red" and "wall" in breach.violations, breach
            pools[level, side] = pool
    return pools


def _metrics(ss, pt, ll, sva, cobb):
    """Independent synthetic landmarks, not a prediction of surgical correction."""
    def edge(degrees):
        angle = math.radians(degrees)
        return 18.0 * np.array([0, math.cos(angle), math.sin(angle)])

    sacrum = np.array([0., 0., -120.])
    l1 = np.array([0., -20., 135.])
    hip = sacrum - 100.0 * np.array([0, math.sin(math.radians(pt)), math.cos(math.radians(pt))])
    posterior = sacrum + edge(ss)
    upper = edge(cobb)[[1, 0, 2]]
    points = SpinopelvicLandmarks(
        s1_anterior_lps=sacrum - edge(ss), s1_posterior_lps=posterior,
        l1_anterior_lps=l1 - edge(ss - ll), l1_posterior_lps=l1 + edge(ss - ll),
        c7_center_lps=posterior + [0, -sva, 450],
        femoral_head_left_lps=hip + [75, 0, 0], femoral_head_right_lps=hip - [75, 0, 0],
        cobb_upper_left_lps=l1 + upper, cobb_upper_right_lps=l1 - upper,
        cobb_lower_left_lps=sacrum + [18, 0, 0], cobb_lower_right_lps=sacrum - [18, 0, 0],
    )
    metrics = compute_spinopelvic_metrics(points)
    np.testing.assert_allclose([metrics.ss_deg, metrics.pt_deg, metrics.pi_deg, metrics.ll_deg,
                                metrics.pi_ll_deg, metrics.sva_mm, metrics.coronal_cobb_deg],
                               [ss, pt, ss + pt, ll, ss + pt - ll, sva, cobb], atol=1e-9, rtol=0)
    return metrics


def main() -> None:
    pools = _pools()
    result = optimize_construct("M2_PHANTOM", _LEVELS, pools, top_k=3)
    plan, report = result.best_plan, result.best_report
    assert report.feasible and not report.violations and len(result.top_results) == 3
    assert len(plan.screws) == 6 and [rod.side for rod in plan.rods] == ["L", "R"]
    assert all(rod.levels == list(_LEVELS) and rod.max_bend_deg == 0 for rod in plan.rods)
    assert result.top_results[0].candidate_indices == (0,) * 6
    assert result.evaluated_count == 3**6 and result.feasible_count == 2**6
    pre = _metrics(ss=27, pt=23, ll=32, sva=65, cobb=25)
    post = _metrics(ss=35, pt=15, ll=47, sva=20, cobb=8)
    rows = compare_pre_post_spinopelvic(pre, post)
    assert len(rows) == 7 and all(row.delta is not None for row in rows)

    plan.metadata["report_note"] = (
        "合成体模沿 Z 轴平移生成 L3–L5。拔出力为泡沫代理模型参考值，"
        "Pre/Post 来自独立合成标定点，仅用于流程验证。"
    )
    options = dict(report=report, optimization=result, pre_post_rows=rows)
    json_path = export_construct_json(
        plan, _OUT / "construct_report.json", **options,
        extra_metadata={
            "synthetic": True, "phantom": "vertebra_phantom", "level_spacing_mm": 45.0,
            "pullout_reference": {"model": "Varghese 2016 foam surrogate", **_FOAM,
                                  "insertion_angle_deg": 0.0},
            "spinopelvic_source": "independent synthetic landmarks",
        },
    )
    html_path = export_construct_html(
        plan, _OUT / "construct_report.html", title="L3–L5 手术规划摘要 · 合成体模", **options,
    )
    assert json_path.is_file() and html_path.is_file()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "construct_plan_v1"
    assert payload["construct"] == plan.to_dict() and payload["objective_report"] == report.to_dict()
    assert payload["spinopelvic_pre_post"] == [row.to_dict() for row in rows]
    document = html_path.read_text(encoding="utf-8")
    assert all(text in document for text in (*_LEVELS, "Feasible", "螺钉明细", "GR 分级",
                                            "连接棒与截骨", "Pre/Post", "Delta", "PI-LL"))
    blocked = {"PyQt5", "pyvista", "vtk", "vtkmodules", "scipy"}
    loaded = sorted(blocked.intersection(name.partition(".")[0] for name in sys.modules))
    assert not loaded, loaded
    print(json.dumps({
        "case_id": plan.case_id, "levels": _LEVELS, "candidates": sum(map(len, pools.values())),
        "screws": len(plan.screws), "rods": len(plan.rods),
        **payload["optimization_summary"], "feasible": report.feasible,
        "total_cost": round(report.total_cost, 6), "top_k": len(result.top_results),
        "pre_post_rows": len(rows), "forbidden_imports": loaded,
        "json": json_path.relative_to(ROOT).as_posix(), "html": html_path.relative_to(ROOT).as_posix(),
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
