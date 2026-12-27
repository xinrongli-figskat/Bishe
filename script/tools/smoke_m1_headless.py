from __future__ import annotations

import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

# Direct script execution must resolve the repository's tests.phantoms.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from implant_lib import ScrewSpec
from planning.anatomy.distance_fields import DistanceField
from planning.anatomy.safety import SafetyFeedback, evaluate_safety_feedback
from planning.biomechanics import estimate_pullout_force_varghese_surrogate
from planning.coords import Volume
from planning.plan import Plan
from planning.providers import (
    ExistingPoseRegistrationAdapter,
    PassthroughMaskProvider,
    PedicleAnatomyLandmarkProvider,
)
from planning.trajectory import Trajectory, rot_z
from tests.phantoms import vertebra_phantom


def _evaluate(plan: Plan, phi_bone: DistanceField, phi_canal: DistanceField) -> SafetyFeedback:
    traj = Trajectory(plan.entry, plan.axis, plan.length, plan.outer_diameter)
    # Use the same entry zone as the vertebra phantom regression.
    return evaluate_safety_feedback(traj, phi_bone, phi_canal, entry_zone=4.0)


def _summary(feedback: SafetyFeedback) -> dict:
    assert feedback.entry_obliquity_deg is not None, feedback
    return {
        "status": feedback.status,
        "gr_grade": feedback.gr_grade,
        "max_breach_mm": round(feedback.max_breach_mm, 4),
        "tip_margin_mm": round(feedback.tip_margin_mm, 4),
        "entry_obliquity_deg": round(feedback.entry_obliquity_deg, 4),
        "violations": feedback.violations,
    }


def _pullout_example() -> dict:
    # Fixed foam reference point, independent of phantom HU and entry obliquity.
    result = estimate_pullout_force_varghese_surrogate(
        density_kg_m3=160.0, insertion_depth_percent=100.0,
        insertion_angle_deg=0.0, reinsertion=0,
    )
    force = result["estimated_pullout_force_n"]
    assert force is not None and np.isfinite(force) and force > 0, result
    return {key: result[key] for key in (
        "pullout_model_type", "density_kg_m3", "insertion_depth_percent",
        "insertion_angle_deg", "reinsertion", "estimated_pullout_force_n",
    )}


def main() -> None:
    mask, ct = vertebra_phantom()
    volume = Volume.from_sitk(ct)
    bone_mask = PassthroughMaskProvider(mask).segment(volume)
    assert bone_mask is mask
    pose = ExistingPoseRegistrationAdapter(np.eye(4)).align(volume, volume)
    np.testing.assert_array_equal(pose, np.eye(4))

    anatomy = PedicleAnatomyLandmarkProvider().localize(volume, bone_mask)
    assert anatomy.status == "ok", anatomy.status
    right = next((s for s in anatomy.sides.values() if s.side_lps == "right"), None)
    assert right is not None and right.status == "ok", "Right pedicle localization failed"
    phi_bone = DistanceField.from_mask(anatomy.bone_mask)
    phi_canal = DistanceField.from_mask(anatomy.canal_mask)

    safe_plan = Plan(right.entry_std, right.axis, length=35.0,
                     outer_diameter=4.0, inner_diameter=2.5, side="R")
    # In this LPS phantom, rotating the right axis +20 degrees turns it medially.
    breach_plan = replace(safe_plan, axis=rot_z(20.0) @ safe_plan.axis)
    safe = _evaluate(safe_plan, phi_bone, phi_canal)
    breach = _evaluate(breach_plan, phi_bone, phi_canal)
    assert safe.gr_grade == "A" and safe.status in {"green", "yellow"}, safe
    assert breach.gr_grade != "A" and "wall" in breach.violations and breach.status == "red", breach

    mechanics = _pullout_example()
    spec = ScrewSpec(outer_diameter_mm=safe_plan.outer_diameter,
                     inner_diameter_mm=safe_plan.inner_diameter,
                     length_mm=safe_plan.length, pitch_mm=2.5, head_height_mm=8.0)
    spec.validate()
    loaded = {"PyQt5", "pyvista", "vtk", "vtkmodules"}.intersection(sys.modules)
    assert not loaded, f"Unexpected UI or rendering imports: {sorted(loaded)}"
    print(json.dumps({
        "safe": _summary(safe),
        "breach": _summary(breach),
        "biomechanics_example": mechanics,
        "screw_spec": asdict(spec),
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
