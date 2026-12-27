"""Distance-based safety constraints for one trajectory (Task 4).

The pipeline adds SI endplates, superior facet proxy and inner width.
Legacy callers without regional inputs only evaluate the original checks.

  wall  : max over shaft surface of phi_bone <= -wall_margin   (stays in bone)
  canal : min over screw surface of phi_canal >= canal_margin  (>= 1 mm from canal)
  tip   : phi_bone(e + (L + tip_margin) a) < 0                  (>= 2 mm to anterior cortex)

The shaft excludes the first ``entry_zone`` mm, where the screw has to cross
the posterior cortex anyway.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from ..trajectory import Trajectory, axial_frame


def screw_surface_points(traj: Trajectory, axial_step: float = 0.5, n_ring: int = 16,
                         up=(0.0, 0.0, 1.0)):
    """Points on the cylinder of radius d/2 from entry to tip; returns (P, t)."""
    c, b = axial_frame(traj.direction, up)
    r = traj.diameter / 2.0
    ts = np.arange(0.0, traj.length + 1e-9, axial_step)
    if ts[-1] < traj.length:
        ts = np.append(ts, traj.length)
    ang = np.arange(n_ring) * 2.0 * math.pi / n_ring
    ring = r * (np.cos(ang)[:, None] * c[None, :] + np.sin(ang)[:, None] * b[None, :])
    P = traj.entry[None, None, :] + ts[:, None, None] * traj.direction[None, None, :] \
        + ring[None, :, :]
    t = np.repeat(ts, n_ring)
    return P.reshape(-1, 3), t


@dataclass
class SafetyReport:
    ok: bool
    max_phi_bone_shaft: float          # mm; <= 0 means the shaft stays in bone
    min_dist_canal: Optional[float]    # mm; None if no canal field given
    tip_phi_bone: float                # mm at e + (L + tip_margin) a
    violations: List[str] = field(default_factory=list)
    missing: List[str] = field(default_factory=list)


def check_safety(traj: Trajectory, phi_bone, phi_canal=None, entry_zone: float = 3.0,
                 wall_margin: float = 0.0, canal_margin: float = 1.0,
                 tip_margin: float = 2.0, axial_step: float = 0.5,
                 n_ring: int = 16, *, pedicle_min_width_mm=None, regions=None,
                 side_lps=None, head_envelope=None,
                 endplate_margin_mm: float = 1.0) -> SafetyReport:
    if (isinstance(endplate_margin_mm, bool) or not math.isfinite(endplate_margin_mm)
            or endplate_margin_mm < 0):
        raise ValueError("endplate_margin_mm must be finite and nonnegative")
    P, t = screw_surface_points(traj, axial_step, n_ring)
    shaft = t > entry_zone
    pb = phi_bone.query(P[shaft])
    max_pb = float(pb.max()) if pb.size else float("nan")
    violations = []
    if not (max_pb <= -wall_margin):
        violations.append("wall")
    min_c = None
    if phi_canal is not None:
        min_c = float(phi_canal.query(P).min())
        if min_c < canal_margin:
            violations.append("canal")
    tip = traj.entry + (traj.length + tip_margin) * traj.direction
    tip_phi = float(phi_bone.query(tip[None, :])[0])
    if not tip_phi < 0:
        violations.append("tip")
    missing = []
    if pedicle_min_width_mm is not None:
        if not np.isfinite(pedicle_min_width_mm) or pedicle_min_width_mm <= 0:
            missing.append("diameter")
        elif traj.diameter > pedicle_min_width_mm - 1.0:
            violations.append("diameter")
    if regions is not None:
        # Include the axis and intermediate rings across both caps and shaft.
        axis = traj.entry + t[:, None] * traj.direction
        radii = np.linspace(0, 1, int(np.ceil(traj.diameter)) + 1)
        samples = (axis[:, None] + radii[None, :, None] * (P-axis)[:, None]).reshape(-1, 3)
        xyz = regions.grid.world_to_cindex(samples)
        body = xyz[xyz[:, 1] >= regions.posterior_limit]
        i, j = np.rint(body[:, :2]).astype(int).T
        rows, cols = regions.lower.shape
        valid = (i >= 0) & (j >= 0) & (i < cols) & (j < rows)
        i, j, z = i[valid], j[valid], body[valid, 2]
        gap = np.minimum(z-regions.lower[j, i], regions.upper[j, i]-z) * regions.step
        if np.any(gap < endplate_margin_mm - 1e-8):
            violations.append("endplate")
        elif not len(gap) or not valid.all() or not np.isfinite(gap).all():
            missing.append("endplate")
        facet = regions.facets.get(side_lps)
        if (not isinstance(facet, np.ndarray) or facet.ndim != 2
                or facet.shape[1] != 3 or facet.shape[0] == 0
                or facet.dtype.kind not in "iuf" or not np.isfinite(facet).all()):
            missing.append("facet")
        else:
            # Distance from proxy voxel centres to the solid entry cylinder.
            delta = facet - traj.entry
            depth = delta @ traj.direction
            radial = np.linalg.norm(delta-depth[:, None]*traj.direction, axis=1)
            axial_gap = depth - np.clip(depth, 0, min(entry_zone, traj.length))
            distance = np.hypot(axial_gap, np.maximum(0, radial-traj.diameter/2))
            pad = math.sqrt(3)*regions.step/2
            if np.any(distance <= pad) or (head_envelope is not None and
                                           head_envelope(traj, facet, pad)):
                violations.append("facet")
    elif pedicle_min_width_mm is not None:
        missing.extend(["endplate", "facet"])
    return SafetyReport(not violations and not missing, max_pb, min_c, tip_phi, violations, missing)


@dataclass
class SafetyFeedback:
    """Trajectory feedback with distances in mm and entry obliquity in degrees."""

    status: str
    gr_grade: str
    max_breach_mm: float
    min_canal_dist_mm: Optional[float]
    tip_margin_mm: float  # Negated bone distance at the extended tip probe.
    entry_obliquity_deg: Optional[float] = None
    pedicle_fill_ratio: Optional[float] = None
    violations: List[str] = field(default_factory=list)
    missing: List[str] = field(default_factory=list)


def classify_gr_grade(max_breach_mm: float) -> str:
    """Gertzbein-Robbins grade with inclusive upper bounds in millimetres."""
    if not math.isfinite(max_breach_mm):
        return "E"
    if max_breach_mm <= 0.0:
        return "A"
    if max_breach_mm <= 2.0:
        return "B"
    if max_breach_mm <= 4.0:
        return "C"
    if max_breach_mm <= 6.0:
        return "D"
    return "E"


def estimate_entry_obliquity_deg(traj: Trajectory, phi_bone,
                                 step_mm: float = 0.5) -> Optional[float]:
    """Estimate the smaller angle between the screw axis and the entry normal.

    0° means entry perpendicular to the bone surface (low skive risk).
    Near 90° means tangential entry along the bone surface (high skive risk).
    Return None when the local normal cannot be estimated.
    """
    if not math.isfinite(step_mm) or step_mm <= 0.0:
        return None

    offsets = step_mm * np.eye(3)
    points = np.vstack((traj.entry + offsets, traj.entry - offsets))
    values = np.asarray(phi_bone.query(points), dtype=float).ravel()
    if values.size != 6 or not np.isfinite(values).all():
        return None

    # Bone distance is negative inside, so the gradient points outward.
    with np.errstate(over="ignore", invalid="ignore"):
        gradient = (values[:3] - values[3:]) / (2.0 * step_mm)
    norm = math.hypot(*gradient)
    if not math.isfinite(norm) or norm < 1e-6:
        return None

    cosine = float(np.dot(gradient / norm, -traj.direction))
    if not math.isfinite(cosine):
        return None
    angle = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
    # Remove acos roundoff at inclusive thresholds (e.g. 34.99999999999999°).
    return round(min(angle, 180.0 - angle), 12)


def evaluate_safety_feedback(traj: Trajectory, phi_bone, phi_canal=None, *,
                             pedicle_fill_ratio: Optional[float] = None,
                             skive_warn_deg: float = 35.0,
                             skive_high_deg: float = 50.0,
                             obliquity_step_mm: float = 0.5,
                             **check_kwargs) -> SafetyFeedback:
    """Combine the full safety report with the entry angle's skive risk."""
    report = check_safety(traj, phi_bone, phi_canal, **check_kwargs)
    breach = report.max_phi_bone_shaft
    if math.isfinite(breach):
        breach = max(0.0, breach)
    grade = classify_gr_grade(breach)

    # 纯 wall 的 GR-B (0, 2] mm 走黄灯提醒，完整硬约束结果仍以 SafetyReport.ok 为准。
    if grade in {"C", "D", "E"} or any(v != "wall" for v in report.violations) or report.missing:
        status = "red"
    elif grade == "B" or phi_canal is None:
        status = "yellow"
    else:
        status = "green"

    violations = report.violations.copy()
    angle = estimate_entry_obliquity_deg(traj, phi_bone, obliquity_step_mm)
    if angle is not None:
        if angle >= skive_high_deg:
            violations.append("skive_high")
            status = "red"
        elif angle >= skive_warn_deg:
            violations.append("skive_warn")
            if status == "green":
                status = "yellow"

    return SafetyFeedback(
        status=status,
        gr_grade=grade,
        max_breach_mm=breach,
        min_canal_dist_mm=report.min_dist_canal,
        tip_margin_mm=-report.tip_phi_bone,
        entry_obliquity_deg=angle,
        pedicle_fill_ratio=pedicle_fill_ratio,
        violations=violations,
        missing=report.missing.copy(),
    )
