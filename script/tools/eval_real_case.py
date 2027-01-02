from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import re
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import PlanningSession, WEIGHT_PRESETS, load_volume_and_mask, run_construct_planning
from planning.biomechanics import estimate_pullout_force_varghese_surrogate
from planning.construct.model import _json_value
from planning.features import axis_bone_features, thread_shell_feature
from planning.params import load_params
from planning.providers import ExistingPedicleAnalyzerAdapter, TrajectoryOptimizerGenerator
from planning.trajectory_optimizer import OptimizeConfig


_GRID = OptimizeConfig(entry_range_mm=1., angle_range_deg=2.5, refine_top_k=0,
                       lengths_mm=(30., 35., 40.), diameters_mm=(3., 5.5, 6.5))
_NOTE = ("单节段研究评测，仅评估有合格候选的侧别。搜索尺寸为脚本参数，非临床处方。"
         "F5 为 CT 螺纹壳采样值，内径按参数估算。拔出力仅为 Varghese 泡沫代理参考值"
         "（160 kg/m³、100% 深度、F9 轴线偏角、无重复置入），不代表个体实测力学性能。")


def _measure(candidate, anatomy, params):
    """Keep measured thread HU separate from the fixed-density foam reference."""
    plan = candidate.plan
    entry = axis_bone_features(plan, anatomy.phi_bone, params["entry"]["step_mm"])
    shell = thread_shell_feature(anatomy.volume, anatomy.phi_bone, plan, entry["t_in_mm"], params)
    for key in ("f5_thread_hu", "f5_valid_coverage"):
        if math.isfinite(shell[key]):
            candidate.scores[key] = float(shell[key])
    angle = candidate.scores.get("f9_offset_deg")
    if angle is not None:
        reference = estimate_pullout_force_varghese_surrogate(
            density_kg_m3=160., insertion_depth_percent=100.,
            insertion_angle_deg=angle, reinsertion=0)
        force = reference.get("estimated_pullout_force_n")
        if force is not None and math.isfinite(force):
            candidate.scores["pullout_force_n"] = float(force)


def _side_pool(anatomy, generator, level, side, params):
    pedicles = anatomy.pedicles
    label = {"L": "left", "R": "right"}[side]
    matches = [s for s in pedicles.sides.values() if s.side_lps == label]
    info = dict(status="not_localized", exit_reason=None, iterations=0,
                last_angle_change_deg=None, width_inscribed_inner_mm=None,
                candidate_count=0, failure_reason=None, selected=None)
    if len(matches) != 1:
        reason = "ambiguous_side" if matches else "missing_side"
        info["failure_reason"] = reason if pedicles.sides else pedicles.status.split(":")[0]
        return info, []
    located = matches[0]
    width = located.width_inscribed_inner
    info.update(status=located.status, iterations=located.iterations,
                last_angle_change_deg=located.last_angle_change_deg,
                exit_reason=located.exit_reason, width_inscribed_inner_mm=width)
    if located.status != "ok":
        info["failure_reason"] = located.status
    elif located.axis is None or located.entry_std is None or width is None or not math.isfinite(width):
        info["failure_reason"] = "incomplete_pedicle_geometry"
    elif anatomy.phi_canal is None or anatomy.regions is None:
        info["failure_reason"] = "safety_geometry_unavailable"
    elif width < min(_GRID.diameters_mm) + 1.:
        info["failure_reason"] = "no_diameter_fits"
    else:
        pool = generator.propose(anatomy, level, side, top_k=5, config=_GRID)
        if pool:
            for candidate in pool:
                _measure(candidate, anatomy, params)
            info["candidate_count"] = len(pool)
            return info, pool
        info["failure_reason"] = "no_candidate_passed_screening"
    return info, []


def evaluate_case(ct, mask, out_dir, *, level="L4", case_id="ANON_CASE",
                  smooth_lambda=0., weights="balanced", tight_roi=False):
    """Evaluate a paired scalar CT and single-vertebra mask without recording file paths.

    A missing side never receives a substitute screw. Feasibility applies only to
    the explicitly listed planned sides. With no candidates there is no objective.
    """
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", case_id) or not re.fullmatch(r"[A-Za-z]+[0-9]+", level):
        raise ValueError("Use an anonymous case code and a vertebral level such as L4")
    if not math.isfinite(smooth_lambda) or smooth_lambda < 0 or weights not in WEIGHT_PRESETS:
        raise ValueError("Invalid smoothing coefficient or weight preset")
    volume, bone = load_volume_and_mask(ct, mask)
    original_size = volume.geom.size.copy()
    params = load_params()
    anatomy = ExistingPedicleAnalyzerAdapter().analyze(volume, bone, params=params, tight_roi=tight_roi)
    volume, bone = anatomy.volume, anatomy.bone_mask
    pad = (volume.geom.size - original_size) // 2
    session = PlanningSession(case_id, volume=volume, bone_mask=bone, anatomy=anatomy,
                              metadata={"synthetic": False, "report_note": _NOTE,
                                        "padding_xyz": pad.tolist()})
    session.set_step("anatomy_and_landmarks")
    generator = TrajectoryOptimizerGenerator()
    sides, pools = {}, {}
    for side in ("L", "R"):
        info, pool = _side_pool(anatomy, generator, level, side, params)
        sides[side] = info
        if pool:
            pools[level, side] = pool

    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    summary = dict(schema_version="single_level_eval_v1", case_id=case_id, level=level,
                   geometry=anatomy.geometry, aligned=True, params_fingerprint=anatomy.params_fingerprint,
                   tight_roi=tight_roi, padding_xyz=pad.tolist(), original_size_xyz=original_size.tolist(),
                   pedicle_status=anatomy.pedicles.status.split(":")[0], flags=anatomy.flags,
                   sides=sides, planned_sides=[], status="no_candidates", feasible=False,
                   weights=weights, smooth_lambda=smooth_lambda, search_grid=asdict(_GRID),
                   evaluated_count=0, feasible_count=0, objective_report=None,
                   reports={}, note=_NOTE)
    if pools:
        session.set_step("construct_planning")
        result = run_construct_planning(session, candidates_by_slot=pools, levels=[level],
                                        weights=WEIGHT_PRESETS[weights], smooth_lambda=smooth_lambda)
        report = session.objective_report
        for screw in session.construct.screws:
            sides[screw.side]["selected"] = screw.to_dict()
            summary["planned_sides"].append(screw.side)
        summary.update(status="infeasible", feasible=report.feasible,
                       evaluated_count=result.evaluated_count, feasible_count=result.feasible_count,
                       method=result.method, objective_report=report.to_dict())
        if report.feasible:
            session.set_step("review_and_export")
            summary["status"] = "feasible" if len(pools) == 2 else "partial"
            paths = session.export_report(root)
            summary["reports"] = {key: path.name for key, path in paths.items()}
    summary["session"] = session.summary()
    summary = _json_value(summary)
    (root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="单节段匿名 CT 与配对骨掩膜研究评测")
    parser.add_argument("--ct", required=True, type=Path)
    parser.add_argument("--mask", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--level", default="L4")
    parser.add_argument("--case-id", default="ANON_CASE", help="仅使用匿名代号")
    parser.add_argument("--smooth-lambda", type=float, default=0.)
    parser.add_argument("--weights", choices=tuple(WEIGHT_PRESETS), default="balanced")
    parser.add_argument("--tight-roi", action="store_true",
                        help="Pad known complete bounding-box crops only. Do not use for physical cuts.")
    args = parser.parse_args(argv)
    try:
        summary = evaluate_case(**vars(args))
    except (ValueError, OSError, RuntimeError) as exc:
        # File readers can include identifying paths in their diagnostic strings.
        parser.error(f"{type(exc).__name__}，请检查输入参数、CT 与掩膜格式及几何、输出目录。")
    print(json.dumps(summary, ensure_ascii=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
