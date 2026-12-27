from __future__ import annotations

from dataclasses import replace
from itertools import product
from types import SimpleNamespace
from typing import List

import numpy as np

from ..construct import ScrewCandidate


class PedicleAnatomyLandmarkProvider:
    """Run the existing pedicle localizer with a SimpleITK mask and optional CT."""

    def localize(self, volume, bone_mask, **opts):
        from ..anatomy.pedicle import localize_pedicles
        from ..coords import Volume

        ct = volume.to_sitk() if isinstance(volume, Volume) else volume
        return localize_pedicles(bone_mask, ct, **opts)


class ExistingPedicleAnalyzerAdapter:
    """Prepare the CT, both LPS sides and shared distance fields in one pass."""

    def analyze(self, volume, bone_mask, **opts):
        from ..feature_pipeline import prepare_anatomy

        return prepare_anatomy(volume, bone_mask, **opts)


class ExistingPoseRegistrationAdapter:
    """Use a supplied moving_LPS_mm_to_fixed_LPS_mm pose without fitting a new one."""

    def __init__(self, matrix=None):
        self._matrix = matrix

    def align(self, moving, fixed, **opts) -> np.ndarray:
        """Validate the supplied matrix, allowing a per-call matrix override."""
        matrix = opts.get("matrix", self._matrix)
        if matrix is None:
            raise ValueError("An external registration matrix is required")
        return self.validated_matrix(matrix)

    @staticmethod
    def validated_matrix(matrix) -> np.ndarray:
        """Check a proper rigid transform and return an independent float64 copy."""
        raw = np.asarray(matrix)
        if raw.shape != (4, 4) or raw.dtype.kind not in "iuf":
            raise ValueError("Expected a real numeric 4x4 registration matrix")

        with np.errstate(over="ignore", invalid="ignore"):
            pose = raw.astype(np.float64, copy=True)
            if not np.isfinite(pose).all():
                raise ValueError("Registration matrix must be finite")
            if not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6, rtol=0):
                raise ValueError("Registration matrix must end in [0, 0, 0, 1]")
            rotation = pose[:3, :3]
            if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0):
                raise ValueError("Registration rotation must be orthogonal")
            if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5, rtol=0):
                raise ValueError("Registration rotation must have determinant +1")
        return pose


class PassthroughMaskProvider:
    """Return a pre-segmented mask supplied at construction or via segment(mask=...)."""

    def __init__(self, mask=None):
        self._mask = mask

    def segment(self, volume, **opts):
        mask = opts.get("mask", self._mask)
        if mask is None:
            raise ValueError("A pre-segmented mask is required")
        return mask


def _geometry_context(pedicles, params):
    """Rebuild only geometry for a landmark provider result. The mask supplies no HU."""
    from ..anatomy.body import body_region_from_pedicles
    from ..anatomy.distance_fields import DistanceField
    from ..anatomy.pedicle import safety_regions
    from ..coords import Volume

    bone = pedicles.bone_mask
    volume = Volume.from_sitk(bone)
    body = body_region_from_pedicles(volume, pedicles, params)
    return SimpleNamespace(
        volume=volume, pedicles=pedicles, side=None,
        phi_bone=DistanceField.from_mask(bone),
        phi_canal=DistanceField.from_mask(pedicles.canal_mask),
        regions=safety_regions(bone, pedicles, body),
    )


class TrajectoryOptimizerGenerator:
    """Bridge the single-screw optimizer's coarse grid to construct optimization."""

    def propose(self, anatomy, level: str, side: str, top_k: int = 5, **opts) -> List[ScrewCandidate]:
        """Return up to top_k distinct, checked placements in CT LPS millimetres.

        Accept prepare_anatomy's Anatomy or a landmark provider's PedicleResult.
        A missing, ambiguous or non-ok side, unavailable geometry or no passing
        placement yields []. Invalid arguments raise ValueError.

        config is an OptimizeConfig (coarse grid only, no fine refinement).
        The default grid uses the synthetic fixture size 3 x 35 mm. A custom
        config with unspecified lengths searches 30, 35 and 40 mm.
        An optional ScrewSpec (spec) pins all dimensions and its signed tulip
        offset. Without a spec the entry is a zero-offset tulip approximation.

        With prepared CT anatomy, risk_model enables optimizer scoring (optional
        calib and age). Prefer green over yellow, then lower risk if available,
        larger minimum clearance and smaller axis deviation. Grid order breaks ties.
        Optional mechanical_scorer(plan) supplies a mapping of M2 mechanical
        metrics for retained candidates only. It does not affect this ranking.
        """
        from .. import trajectory_optimizer as opt
        from ..feature_pipeline import validate_context
        from ..params import load_params
        from ..plan import Plan
        from ..trajectory import angles_to_direction, direction_to_angles

        if not isinstance(level, str) or not level.strip() or side not in ("L", "R"):
            raise ValueError("a non-empty level and L/R side are required")
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if getattr(anatomy, "side", None) not in (None, side):
            raise ValueError("requested side differs from prepared anatomy side")
        pedicles = getattr(anatomy, "pedicles", anatomy)
        if pedicles is None:
            return []
        label = {"L": "left", "R": "right"}[side]
        matches = [s for s in pedicles.sides.values() if s.side_lps == label]
        if len(matches) != 1 or matches[0].status != "ok":
            return []
        located = matches[0]
        width = located.width_inscribed_inner
        if (located.entry_std is None or located.axis is None or width is None
                or not np.isfinite(width) or width <= 0):
            return []

        config = opts.pop("config", None)
        spec = opts.pop("spec", None)
        model = opts.pop("risk_model", None)
        mechanical_scorer = opts.pop("mechanical_scorer", None)
        calib, age = opts.pop("calib", None), opts.pop("age", None)
        if opts:
            raise ValueError("unknown trajectory options: " + ", ".join(sorted(opts)))
        if config is None:
            config = opt.OptimizeConfig(entry_range_mm=1., angle_range_deg=2.5,
                                        lengths_mm=(35.,), diameters_mm=(3.,), refine_top_k=0)
        if spec is not None:
            spec.validate()
            config = replace(config, lengths_mm=(spec.length_mm,), diameters_mm=(spec.outer_diameter_mm,))
        lengths, diameters = config.sizes(35.)
        diameters = [d for d in diameters if d <= width - 1.]
        if not diameters:
            return []
        params = config.params if config.params is not None else load_params()
        if anatomy is pedicles:
            if model is not None:
                raise ValueError("risk_model requires CT anatomy from prepare_anatomy")
            if pedicles.bone_mask is None or pedicles.canal_mask is None:
                return []
            anatomy = _geometry_context(pedicles, params)
        else:
            validate_context(anatomy.volume, anatomy, params)
        if anatomy.phi_bone is None or anatomy.phi_canal is None or anatomy.regions is None:
            return []

        core = spec.inner_diameter_mm if spec is not None else None
        base = Plan(located.entry_std, located.axis, lengths[0], diameters[0], core, level, side)
        offsets = opt._ticks(config.entry_range_mm, config.entry_step_mm)
        entries = opt._entry_grid(anatomy.phi_bone, base, offsets, config.snap_limit_mm)
        tx, ty = direction_to_angles(base.axis)
        angles = opt._ticks(config.angle_range_deg, config.coarse_step_deg)
        ranked = []
        for entry, dx, dy in product(entries.values(), angles, angles):
            axis = angles_to_direction(tx + dx, ty + dy)
            if not anatomy.phi_bone.query((entry + 0.25 * axis)[None, :])[0] < 0:
                continue
            for length, diameter in product(lengths, diameters):
                plan = Plan(entry.copy(), axis, length, diameter, core, level, side)
                item = self._evaluate(anatomy, located, plan, spec, params, model, calib, age)
                if item is not None:
                    ranked.append(item)
        ranked.sort(key=lambda item: item[0])
        selected = [candidate for _, candidate in ranked[:top_k]]
        if mechanical_scorer is not None:
            for candidate in selected:
                metrics = mechanical_scorer(candidate.plan)
                for key in ("mechanical_score", "stability_score", "long_term_stability_score",
                            "pullout_force_n", "estimated_pullout_force_n"):
                    value = metrics.get(key)
                    if value is not None and np.isfinite(value):
                        candidate.scores[key] = float(value)
        return selected

    @staticmethod
    def _evaluate(anatomy, located, plan, spec, params, model, calib, age):
        from .. import trajectory_optimizer as opt
        from ..anatomy.safety import evaluate_safety_feedback
        from ..feature_pipeline import geometry_checks
        from ..features import axis_bone_features, geometric_features, pedicle_min_width
        from ..trajectory import Trajectory

        # Keep the entry-zone shift identical for optimizer screening and feedback.
        axial = axis_bone_features(plan, anatomy.phi_bone, params["entry"]["step_mm"])
        t_in = axial["t_in_mm"]
        geometry = geometry_checks(anatomy.volume, anatomy, plan, t_in, params, [])
        if geometry["geometry_status"] != "pass":
            return None
        width = pedicle_min_width(located, params["f8"]["width"])
        features = geometric_features(plan, t_in, width, located.axis)
        features["f7_insert_len_mm"] = axial["f7_insert_len_mm"]
        fill = features["f8_fill_ratio"]
        cfg = dict(params["safety"])
        cfg["entry_zone"] += t_in
        feedback = evaluate_safety_feedback(
            Trajectory(plan.entry, plan.axis, plan.length, plan.outer_diameter),
            anatomy.phi_bone, anatomy.phi_canal, **cfg,
            pedicle_min_width_mm=located.width_inscribed_inner, regions=anatomy.regions,
            side_lps=located.side_lps, pedicle_fill_ratio=fill if np.isfinite(fill) else None,
        )
        if feedback.status == "red" or feedback.missing:
            return None

        scores = {k: v for k, v in geometry.items() if k.endswith("_mm")}
        scores.update({k: v for k, v in features.items() if np.isfinite(v)})
        risk = None
        if model is not None:
            evaluation = opt._score(anatomy, plan, geometry, params, model, calib, age)
            risk = evaluation.risk
            if risk is None:
                return None
            key = "placeholder_risk" if getattr(model, "is_placeholder", False) else "optimizer_risk"
            scores[key] = risk
        clearance = min(geometry["wall_min_clearance_mm"] - cfg["wall_margin"],
                        geometry["canal_min_distance_mm"] - cfg["canal_margin"],
                        -geometry["tip_probe_phi_mm"])
        scores["min_clearance_mm"] = clearance
        candidate = ScrewCandidate(plan.level, plan.side, plan, spec=spec, safety=feedback,
                                   tulip_center_lps=plan.entry.copy() if spec is None else None,
                                   scores=scores)
        candidate.validate()
        return (feedback.status != "green", risk, -clearance, features["f9_offset_deg"]), candidate
