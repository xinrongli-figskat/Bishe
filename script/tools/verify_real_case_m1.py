from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from filecmp import cmp as same_file_content
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
import SimpleITK as sitk

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from planning.anatomy.body import body_region_from_pedicles, same_image_geometry
from planning.anatomy.distance_fields import DistanceField
from planning.anatomy.frames import orthonormal_frame
from planning.anatomy.pedicle import safety_regions
from planning.anatomy.safety import evaluate_safety_feedback, screw_surface_points
from planning.biomechanics import estimate_pullout_force_varghese_surrogate
from planning.coords import Volume
from planning.feature_pipeline import geometry_record, volume_fingerprint
from planning.features import pedicle_min_width
from planning.params import load_params, parameter_fingerprint
from planning.plan import Plan
from planning.providers import PassthroughMaskProvider, PedicleAnatomyLandmarkProvider
from planning.trajectory import Trajectory


LENGTH_MM = 40.0
DIAMETER_MM = 5.5
OFFSET_DEG = 15.0


def checked_volume(image):
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("expected_scalar_3d")
    volume = Volume.from_sitk(image)
    g = volume.geom
    if (not np.isfinite(volume.array).all() or not np.isfinite(g.origin).all()
            or not np.isfinite(g.spacing).all() or np.any(g.spacing <= 0)
            or not np.allclose(g.direction.T @ g.direction, np.eye(3), atol=1e-6, rtol=0)):
        raise ValueError("invalid_voxels_or_geometry")
    return volume


def describe_pair(ct_image, ct, mask_image, mask):
    geom = geometry_record(ct)
    other = geometry_record(mask)
    checks = {k: bool(np.allclose(geom[k], other[k], atol=1e-6, rtol=0)) for k in geom}
    if not same_image_geometry(ct_image, mask_image):
        raise ValueError("ct_mask_geometry_mismatch")
    values = np.unique(mask.array)
    if len(values) != 2 or values[0] != 0 or values[1] <= 0:
        raise ValueError("expected_nonempty_single_label_mask")
    zyx = np.nonzero(mask.array)
    bounds = [[int(i.min()), int(i.max())] for i in zyx[::-1]]
    touches = any(lo == 0 or hi == n - 1 for (lo, hi), n in zip(bounds, geom["size"]))
    binary = sitk.Cast(mask_image > 0, sitk.sitkUInt8)
    components = sitk.GetArrayFromImage(sitk.ConnectedComponent(binary, True))
    return {
        "geometry": geom, "mask_geometry": other, "coordinate_space": "LPS_mm",
        "ct_mask_alignment": dict(checks, aligned=True, resampled=False, atol=1e-6, rtol=0),
        "volume_fingerprint": volume_fingerprint(ct),
        "mask_fingerprint": volume_fingerprint(mask),
        "ct_value_range": [float(ct.array.min()), float(ct.array.max())],
        "mask": {"labels": values.tolist(), "foreground_voxels": len(zyx[0]),
                 "components_26": int(components.max()), "bounds_xyz_inclusive": bounds,
                 "touches_boundary": touches},
    }


def compare_reference(path, image, fingerprint, reference):
    ref_image = sitk.ReadImage(str(reference))
    ref_volume = checked_volume(ref_image)
    return {"same_geometry": same_image_geometry(image, ref_image),
            "same_volume_fingerprint": fingerprint == volume_fingerprint(ref_volume),
            "byte_identical": same_file_content(path, reference, shallow=False)}


def mechanics_example():
    inputs = dict(density_kg_m3=160.0, insertion_depth_percent=100.0,
                  insertion_angle_deg=0.0, reinsertion=0)
    with redirect_stdout(StringIO()):
        result = estimate_pullout_force_varghese_surrogate(**inputs)
    force = result["estimated_pullout_force_n"]
    if force is None or not np.isfinite(force):
        raise ValueError("reference_force_unavailable")
    return {"model": result["pullout_model_type"], "inputs": inputs,
            "input_source": "固定聚氨酯泡沫试验参考点，仅用于接口验证。未使用 CASE_A 的 HU 或钉道参数。",
            "uses_case_data": False, "estimated_pullout_force_n": force}


def make_plans(side, key, frame):
    # The comparison changes direction only, by a true 3D angle toward the canal.
    length = min(LENGTH_MM, side.length_max)
    if not np.isfinite(side.length_max) or length <= 0:
        raise ValueError("invalid_localized_length")
    baseline = Plan(side.entry_std, side.axis, length, DIAMETER_MM, side=key)
    toward = orthonormal_frame(baseline.axis, frame.canal_center - side.isthmus_center)[:, 0]
    rad = np.deg2rad(OFFSET_DEG)
    offset = replace(baseline, axis=np.cos(rad) * baseline.axis + np.sin(rad) * toward)
    return {"baseline": baseline, "offset_15deg": offset}


def evaluate(plan, side, phi_bone, phi_canal, regions, safety):
    traj = Trajectory(plan.entry, plan.axis, plan.length, plan.outer_diameter)
    surface, _ = screw_surface_points(traj, safety["axial_step"], safety["n_ring"])
    probe = plan.tip + safety["tip_margin"] * plan.axis
    for field, points in ((phi_bone, np.vstack([surface, probe])), (phi_canal, surface)):
        if field is not None:
            grid = field.volume.geom
            indices = grid.world_to_cindex(points)
            if not np.all((indices >= 0) & (indices <= grid.size - 1)):
                raise ValueError("safety_samples_outside_distance_field")
    feedback = evaluate_safety_feedback(
        traj, phi_bone, phi_canal, **safety, side_lps=side.side_lps,
        pedicle_min_width_mm=pedicle_min_width(side, "inner"), regions=regions,
    )
    return {"entry_lps_mm": plan.entry, "axis_lps": plan.axis, "tip_lps_mm": plan.tip,
            "length_mm": plan.length, "outer_diameter_mm": plan.outer_diameter,
            "inner_diameter_mm": plan.inner_diameter, "feedback": asdict(feedback)}


def overlay(path, key, ct, mask, plans, evaluations):
    """Two longitudinal, mutually orthogonal sections per plan on the original CT grid."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 9), facecolor="#101822")
    FigureCanvasAgg(fig)
    fig.subplots_adjust(left=.07, right=.97, top=.86, bottom=.10, wspace=.18, hspace=.32)
    title = "LEFT" if key == "L" else "RIGHT"
    fig.text(.07, .944, f"CASE_A   /   {title} PEDICLE", color="white", fontsize=17, weight="bold")
    fig.text(.07, .908, "Bone window  -200 to 1200 HU     |     Orthogonal sections through each axis",
             color="#b5c4d4", fontsize=11)
    for row, (name, plan) in enumerate(plans.items()):
        frame = orthonormal_frame(plan.axis, [0., 0., 1.] if abs(plan.axis[2]) < .9 else [1., 0., 0.])
        t = np.linspace(-10., plan.length + 10., 361)
        v = np.linspace(-19., 19., 229)
        label = ("Baseline", "15° offset")[row]
        fb = evaluations[name]["feedback"]
        for col, cross in enumerate((frame[:, 2], frame[:, 0])):
            ax = fig.add_subplot(2, 2, 1 + 2 * row + col)
            points = (plan.entry + t[None, :, None] * plan.axis
                      + v[:, None, None] * cross).reshape(-1, 3)
            shape = (len(v), len(t))
            hu = ct.sample_linear(points).reshape(shape)
            bone = mask.sample_nearest(points, fill=0).reshape(shape) > 0
            ax.set_facecolor("#27323c")
            ax.pcolormesh(t, v, hu, shading="nearest", cmap="gray", vmin=-200, vmax=1200)
            if bone.any() and not bone.all():
                ax.contour(t, v, bone, levels=[.5], colors=["#33ebf4"], linewidths=1.1)
            ax.plot([0, plan.length], [0, 0], color="#ffcc42", linewidth=1.6)
            for h in (-plan.outer_diameter / 2, plan.outer_diameter / 2):
                ax.plot([0, plan.length], [h, h], color="#ffcc42", linestyle="--", linewidth=.9)
            ax.plot(0, 0, "o", mfc="#101822", mec="#ffcc42", mew=1.7, ms=7)
            ax.plot(plan.length, 0, ">", color="#ffcc42", ms=8)
            ax.set_title(f"{label}    /    Plane {col+1}    /    GR-{fb['gr_grade']}   {fb['status']}",
                         loc="left", color="white", fontsize=11, pad=9)
            ax.set(aspect="equal", xlim=(t[0], t[-1]), ylim=(v[0], v[-1]))
            ax.set_xlabel("Along axis (mm)", color="#c6ced8", fontsize=9)
            ax.set_ylabel("Offset (mm)", color="#c6ced8", fontsize=9)
            ax.tick_params(colors="#b5c4d4", labelsize=8)
            for spine in ax.spines.values():
                spine.set_color("#475567")
    fig.text(.07, .036, "Cyan: bone mask    |    Gold: axis and diameter    |    Circle: entry    |    Triangle: tip",
             color="white", fontsize=10)
    fig.text(.97, .036, "RESEARCH ONLY", ha="right", color="#ffcc42", fontsize=10)
    fig.savefig(path, dpi=155, metadata={"Title": f"CASE_A / {key}", "Software": "M1"})


def run_case(ct_image, mask_image, folder):
    ct, mask = checked_volume(ct_image), checked_volume(mask_image)
    params = load_params()
    report = describe_pair(ct_image, ct, mask_image, mask)
    report.update({
        "case_id": "CASE_A", "level": None, "parameters_fingerprint": parameter_fingerprint(params),
        "defaults": {"note": "脚本默认参数，非临床处方", "length_cap_mm": LENGTH_MM,
                     "length_rule": "min(length_cap_mm, localized_length_max_mm)",
                     "outer_diameter_mm": DIAMETER_MM, "inner_diameter_mm": None,
                     "offset_deg": OFFSET_DEG, "offset_direction": "toward_canal",
                     "localization": params["localization"], "safety": params["safety"]},
        "plans": {}, "overlays": {},
    })
    bone = PassthroughMaskProvider(mask_image).segment(ct)
    ped = PedicleAnatomyLandmarkProvider().localize(ct, bone, **params["localization"])

    # Keep the original CT-aligned label grid for safety, as in prepare_anatomy.
    bone = sitk.Cast(bone > 0, sitk.sitkUInt8)
    ped = replace(ped, bone_mask=bone)
    phi_bone = DistanceField.from_mask(sitk.ConstantPad(bone, [1]*3, [1]*3, 0))
    phi_canal = None
    if ped.canal_mask is not None and sitk.GetArrayViewFromImage(ped.canal_mask).any():
        phi_canal = DistanceField.from_mask(ped.canal_mask)
    report["distance_fields"] = {"phi_bone": True, "phi_canal": phi_canal is not None}
    report["pedicle"] = {"status": ped.status.split(":")[0], "sides": {}}
    regions = None
    if any(s.status == "ok" for s in ped.sides.values()):
        body = body_region_from_pedicles(ct, ped, params)
        regions = safety_regions(bone, ped, body)
        report["body_flags"] = body.flags

    for key, label in (("L", "left"), ("R", "right")):
        matches = [s for s in ped.sides.values() if s.side_lps == label]
        side = matches[0] if len(matches) == 1 else None
        status = side.status if side else ("ambiguous_side" if matches else "not_localized")
        info = {"status": status, "exit_reason": side.exit_reason if side else ped.status.split(":")[0],
                "iterations": side.iterations if side else 0,
                "last_angle_change_deg": side.last_angle_change_deg if side else None,
                "entry_std_lps_mm": None, "axis_lps": None, "length_max_mm": None}
        report["pedicle"]["sides"][key] = info
        report["overlays"][key] = None
        if status != "ok":
            report["plans"][key] = {"baseline": None, "offset_15deg": None, "skip_reason": status}
            continue

        info.update(entry_std_lps_mm=side.entry_std, axis_lps=side.axis,
                    length_max_mm=side.length_max, width_inner_mm=side.width_inscribed_inner)
        plans = make_plans(side, key, ped.frame)
        evaluations = {name: evaluate(plan, side, phi_bone, phi_canal, regions, params["safety"])
                       for name, plan in plans.items()}
        report["plans"][key] = evaluations
        filename = f"overlay_{key}.png"
        overlay(folder / filename, key, ct, mask, plans, evaluations)
        report["overlays"][key] = filename

    report["biomechanics_example"] = mechanics_example()
    return report


def json_ready(value):
    if isinstance(value, dict):
        return {k: json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, np.generic):
        return json_ready(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def main():
    parser = argparse.ArgumentParser(description="Headless, de-identified CASE_A verification")
    for flag in ("ct", "mask", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--reference-ct", type=Path)
    parser.add_argument("--reference-mask", type=Path)
    args = parser.parse_args()
    if bool(args.reference_ct) != bool(args.reference_mask):
        parser.error("provide both reference volumes or neither")
    if args.out.exists() or args.out.is_symlink():
        parser.error("output already exists, choose a new directory")

    ct_image = sitk.ReadImage(str(args.ct))
    mask_image = sitk.ReadImage(str(args.mask))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        stage = Path(tmp) / "verification"
        stage.mkdir()
        report = run_case(ct_image, mask_image, stage)
        if args.reference_ct:
            report["reference_comparison"] = {
                "ct": compare_reference(args.ct, ct_image, report["volume_fingerprint"], args.reference_ct),
                "mask": compare_reference(args.mask, mask_image, report["mask_fingerprint"], args.reference_mask),
            }
        if {"PyQt5", "PyQt6", "pyvista", "vtk", "vtkmodules"}.intersection(sys.modules):
            raise RuntimeError("unexpected_ui_import")
        data = json.dumps(json_ready(report), ensure_ascii=False, indent=2, allow_nan=False)
        (stage / "report.json").write_text(data + "\n", encoding="utf-8")
        stage.rename(args.out)
    print("CASE_A", report["pedicle"]["status"], "overlays", sum(bool(v) for v in report["overlays"].values()))


if __name__ == "__main__":
    sitk.ProcessObject.SetGlobalWarningDisplay(False)
    try:
        main()
    except Exception as exc:
        # Reader exceptions can contain the original paths or medical metadata.
        reason = type(exc).__name__
        if str(exc) in {"expected_scalar_3d", "invalid_voxels_or_geometry", "ct_mask_geometry_mismatch",
                        "expected_nonempty_single_label_mask", "reference_force_unavailable",
                        "invalid_localized_length", "safety_samples_outside_distance_field", "unexpected_ui_import"}:
            reason = str(exc)
        sys.exit(f"CASE_A verification failed ({reason})")
