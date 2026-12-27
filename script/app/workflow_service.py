from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict

import numpy as np

from implant_lib import ScrewSpec
from planning.construct import ConstructOptimizationResult, optimize_construct
from planning.construct.objectives import _DEFAULT_WEIGHTS
from planning.coords import CTGeometry, Volume
from planning.metrics import SpinopelvicMetrics, compare_pre_post_spinopelvic
from planning.providers import (
    ExistingPoseRegistrationAdapter, PassthroughMaskProvider,
    PedicleAnatomyLandmarkProvider, TrajectoryOptimizerGenerator,
)

from .session import PlanningSession


WEIGHT_PRESETS = {
    "balanced": dict(_DEFAULT_WEIGHTS),
    "safety_first": dict(_DEFAULT_WEIGHTS, safety=20.0),
    "biomechanics_first": dict(_DEFAULT_WEIGHTS, biomechanics=3.0),
    "rod_alignment_first": dict(_DEFAULT_WEIGHTS, rod_alignment=3.0, rod_bend=3.0),
}
_DEMO_ID = "DEMO_L3_L5"
_LEVELS = ("L3", "L4", "L5")
_DEMO_NOTE = ("合成 L3–L5 体模。拔出力为固定密度泡沫代理模型参考值，"
              "Pre/Post 为合成示例，仅用于流程验证。")


def _checkpoint(token, report_progress, fraction, message):
    if token is not None:
        token.check()
    if report_progress is not None:
        report_progress(fraction, message)
    if token is not None:
        token.check()


def _stack_levels(image, offsets, background):
    """Stack identical axial phantoms at their exact translations in LPS mm."""
    source = Volume.from_sitk(image)
    geom = source.geom
    top = max(offsets)
    bottom = min(offsets)
    z = geom.spacing[2]
    n, h, w = source.array.shape
    stack = np.full((n + round((top - bottom) / z), h, w), background, source.array.dtype)
    for offset in offsets:
        start = round((offset - bottom) / z)
        stack[start:start + n] = source.array
    return Volume(stack, CTGeometry(geom.origin + [0., 0., bottom], geom.spacing, geom.direction))


def build_demo_l3_l5_case(*, token=None, report_progress=None) -> Dict[str, Any]:
    """Return a synthetic case. Anatomy is the L4 template, poses map it to each level.

    The CT and mask cover all three levels. Rigid translations preserve the template's
    geometry checks, so localization and scoring run only once per distinct anatomy.
    """
    from planning.biomechanics import estimate_pullout_force_varghese_surrogate
    from tests.phantoms import vertebra_phantom

    _checkpoint(token, report_progress, 0.02, "生成合成椎体")
    mask, ct = vertebra_phantom()
    volume = Volume.from_sitk(ct)
    mask = PassthroughMaskProvider(mask).segment(volume)
    _checkpoint(token, report_progress, 0.18, "定位双侧椎弓根")
    anatomy = PedicleAnatomyLandmarkProvider().localize(volume, mask)
    if anatomy.status != "ok":
        raise ValueError(f"demo localization failed: {anatomy.status}")
    generator = TrajectoryOptimizerGenerator()
    spec = ScrewSpec(3., 2., 35., 1.5, 5., tulip_offset_mm=-4.)
    template = {}
    for side, fraction in (("L", 0.60), ("R", 0.76)):
        _checkpoint(token, report_progress, fraction, f"生成 {side} 侧候选")
        pool = generator.propose(anatomy, "L4", side, top_k=3, spec=spec)
        if not pool:
            raise ValueError(f"no valid demo candidates on side {side}")
        for screw in pool:
            estimate = estimate_pullout_force_varghese_surrogate(
                density_kg_m3=160., insertion_depth_percent=100.,
                insertion_angle_deg=screw.scores["f9_offset_deg"], reinsertion=0,
            )
            force = estimate["estimated_pullout_force_n"]
            if force is not None and np.isfinite(force):
                screw.scores["pullout_force_n"] = float(force)
        template[side] = pool

    _checkpoint(token, report_progress, 0.92, "组合 L3–L5 体数据")
    heights = (45., 0., -45.)
    poses, pools = {}, {}
    for level, height in zip(_LEVELS, heights):
        pose = np.eye(4)
        pose[2, 3] = height
        poses[level] = ExistingPoseRegistrationAdapter(pose).align(volume, volume)
        translation = poses[level][:3, 3]
        for side, candidates in template.items():
            pool = deepcopy(candidates)
            for screw in pool:
                screw.level = screw.plan.level = level
                screw.plan.entry += translation
                if screw.tulip_center_lps is not None:
                    screw.tulip_center_lps += translation
                screw.validate()
            pools[level, side] = pool

    pre = SpinopelvicMetrics(ss_deg=27., pt_deg=23., pi_deg=50., ll_deg=32.,
                             pi_ll_deg=18., sva_mm=65., coronal_cobb_deg=25.)
    post = SpinopelvicMetrics(ss_deg=35., pt_deg=15., pi_deg=50., ll_deg=47.,
                              pi_ll_deg=3., sva_mm=20., coronal_cobb_deg=8.)
    case = dict(case_id=_DEMO_ID, levels=_LEVELS, poses=poses, anatomy=anatomy,
                metadata=dict(synthetic=True, report_note=_DEMO_NOTE),
                volume=_stack_levels(ct, heights, -100),
                bone_mask=_stack_levels(mask, heights, 0).to_sitk(),
                candidates_by_slot=pools, pre_post_rows=compare_pre_post_spinopelvic(pre, post))
    _checkpoint(token, report_progress, 1., "合成病例就绪")
    return case


def run_construct_planning(session: PlanningSession, *, candidates_by_slot, levels,
                           weights=None, smooth_lambda=0.0, token=None,
                           report_progress=None) -> ConstructOptimizationResult:
    """Commit only a completed search. Cancellation is cooperative between phases."""
    _checkpoint(token, report_progress, 0.05, "准备候选池")
    _checkpoint(token, report_progress, 0.20, "评估多钉组合与连接棒")
    result = optimize_construct(session.case_id, levels, candidates_by_slot,
                                weights=weights, smooth_lambda=smooth_lambda)
    _checkpoint(token, report_progress, 0.95, "校验最优构造")
    preset = next((key for key, values in WEIGHT_PRESETS.items()
                   if values == (weights or _DEFAULT_WEIGHTS)), "custom")
    meta = result.best_plan.metadata
    meta.update(weight_preset=preset, smooth_lambda=float(smooth_lambda))
    if session.metadata.get("synthetic", session.case_id == _DEMO_ID):
        meta["synthetic"] = True
        if session.case_id == _DEMO_ID:
            meta["report_note"] = _DEMO_NOTE
    if "report_note" in session.metadata:
        meta["report_note"] = session.metadata["report_note"]
    result.best_plan.validate()
    _checkpoint(token, report_progress, 1., "规划完成")
    session.update_construct(result.best_plan, report=result.best_report)
    return result


def load_volume_and_mask(ct_path, mask_path=None):
    """Read a local scalar 3D CT and an optional aligned, nonempty bone mask.

    Return (Volume, SimpleITK image or None). No implicit mask registration,
    threshold segmentation or patient identifiers are generated.
    """
    import SimpleITK as sitk
    from planning.anatomy.body import same_image_geometry

    def read(path):
        path = Path(path)
        if not path.name.lower().endswith((".mha", ".mhd", ".nii", ".nii.gz")):
            raise ValueError("仅支持 MHA、MHD 或 NIfTI 影像")
        if not path.is_file():
            raise FileNotFoundError("找不到影像文件")
        image = sitk.ReadImage(str(path))
        if (image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1
                or image.GetPixelID() in (sitk.sitkComplexFloat32, sitk.sitkComplexFloat64)):
            raise ValueError("需要三维标量影像")
        if not np.isfinite(sitk.GetArrayViewFromImage(image)).all():
            raise ValueError("影像包含非有限数值")
        return image

    ct = read(ct_path)
    mask = None
    if mask_path is not None:
        mask = read(mask_path)
        if not same_image_geometry(ct, mask):
            raise ValueError("CT 与掩膜的几何信息不一致")
        mask = sitk.Cast(mask > 0, sitk.sitkUInt8)
        if not np.any(sitk.GetArrayViewFromImage(mask)):
            raise ValueError("骨掩膜为空")
    return Volume.from_sitk(ct), mask
