from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from numbers import Real
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .model import (
    ConstructPlan, RodPlan, ScrewCandidate, _finite, _json_value, _side,
)


_DEFAULT_WEIGHTS = {
    "safety": 10.0,
    "biomechanics": 1.0,
    "pedicle_fill": 1.0,
    "rod_alignment": 1.0,
    "rod_bend": 1.0,
}
_BEND_SCALE_DEG = 45.0
_OFFSET_SCALE_MM = 6.0


def _nonnegative(name: str, value: float) -> None:
    _finite(name, value)
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")


def _turns_deg(points: np.ndarray) -> List[float]:
    segments = np.diff(points, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    if np.any(lengths == 0):
        raise ValueError("adjacent rod control points must be distinct")
    directions = segments / lengths[:, None]
    before, after = directions[:-1], directions[1:]
    sine = np.linalg.norm(np.cross(before, after), axis=1)
    cosine = np.sum(before * after, axis=1)
    return np.round(np.degrees(np.arctan2(sine, cosine)), 12).tolist()


def fit_rod_from_screws(
    screws: Sequence[ScrewCandidate],
    side: str,
    *,
    diameter_mm: float = 5.5,
    material: str = "Ti6Al4V",
    smooth_lambda: float = 0.0,
) -> RodPlan:
    """Fit a rod in LPS mm in the supplied cranial-to-caudal order.

    Both endpoints are free. Minimize ||X-P||² + smooth_lambda * ||D2 X||²
    with unscaled second differences over successive screws. Each offset is
    the distance to the corresponding fitted point, not a segment projection.
    """
    _side(side)
    _nonnegative("smooth_lambda", smooth_lambda)
    centers = {}
    for screw in screws:
        if screw.side != side:
            continue
        screw.validate()
        if screw.level in centers:
            raise ValueError(f"duplicate screw at {screw.level} {side}")
        center = screw.resolved_tulip_center_lps()
        if center is None:
            raise ValueError(f"missing tulip center at {screw.level} {side}")
        centers[screw.level] = center

    n = len(centers)
    if n < 2:
        raise ValueError(f"at least two screws required on side {side}")
    targets = np.array(list(centers.values()), dtype=float)
    points = targets
    if smooth_lambda > 0 and n >= 3:
        d2 = np.diff(np.eye(n), n=2, axis=0)
        # Solve (I + lambda D2 D2.T) Y = lambda D2 P, then X = P - D2.T Y.
        # D2 has full row rank. Scaling both sides keeps large lambda stable
        # without penalizing the constant and linear parts of the rod.
        lam = float(smooth_lambda)
        gain = lam / (1.0 + lam)
        system = np.eye(n - 2) / (1.0 + lam) + gain * (d2 @ d2.T)
        correction = np.linalg.solve(system, gain * np.diff(targets, n=2, axis=0))
        points = targets - d2.T @ correction

    distances = np.linalg.norm(points - targets, axis=1)
    angles = _turns_deg(points)
    rod = RodPlan(
        side=side, levels=list(centers), control_points_lps=points,
        diameter_mm=diameter_mm, material=material, bend_angles_deg=angles,
        max_bend_deg=max(angles, default=0.0),
        tulip_offsets_mm=dict(zip(centers, distances.tolist())),
    )
    rod.validate()
    return rod


@dataclass
class ConstructObjectiveReport:
    """Costs use observed data only. Feasibility concerns known hard violations."""

    feasible: bool
    total_cost: float
    breakdown: Dict[str, Dict[str, Any]]
    violations: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return _json_value(asdict(self))


def _observed(value) -> Optional[float]:
    if isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def _mechanical_score(scores: Dict[str, float]) -> Optional[float]:
    """Average available [0, 1] indices once per screw, including force in N."""
    mechanical = _observed(scores.get("mechanical_score"))
    stability = _observed(scores.get("stability_score", scores.get("long_term_stability_score")))
    force = _observed(scores.get("pullout_force_n", scores.get("estimated_pullout_force_n")))
    # Invert the default linear mapping in biomechanics/pullout_force_estimator.py.
    force_index = (force - 200.0) / (1500.0 - 200.0) if force is not None else None
    indices = [min(1.0, max(0.0, x)) for x in (mechanical, stability, force_index)
               if x is not None]
    return sum(indices) / len(indices) if indices else None


def _screw_terms(screws, low, high, violations):
    counts = {"red": 0, "yellow": 0, "green": 0}
    unassessed = missing = 0
    scores, penalties = [], []
    for screw in screws:
        safety = screw.safety
        if safety is None:
            unassessed += 1
        else:
            if safety.status not in counts:
                raise ValueError(f"unknown safety status: {safety.status}")
            counts[safety.status] += 1
            reasons = ["red"] if safety.status == "red" else []
            if safety.missing:
                missing += 1
                reasons.append("missing=" + ",".join(safety.missing))
            if reasons:
                violations.append(f"screw {screw.level} {screw.side}: " + ", ".join(reasons))

        score = _mechanical_score(screw.scores)
        if score is not None:
            scores.append(score)
        ratio = safety.pedicle_fill_ratio if safety is not None else None
        fill = _observed(screw.scores.get("fill_ratio") if ratio is None else ratio)
        if fill is not None:
            penalties.append(max(low - fill, 0.0, fill - high))

    mean_score = sum(scores) / len(scores) if scores else None
    penalty = sum(penalties) / len(penalties) if penalties else None
    return {
        "safety": {
            "red_count": counts["red"], "yellow_count": counts["yellow"],
            "green_count": counts["green"], "unassessed_count": unassessed,
            "missing_count": missing, "hard_screw_count": len(violations),
        },
        "biomechanics": {
            "count": len(scores), "missing_count": len(screws) - len(scores),
            "mean_score": mean_score, "cost": 1.0 - mean_score if scores else 0.0,
        },
        "pedicle_fill": {
            "target_range": [low, high], "count": len(penalties),
            "missing_count": len(screws) - len(penalties),
            "mean_penalty": penalty, "cost": penalty if penalties else 0.0,
        },
    }


def _rod_terms(rods, bend_limit, offset_limit, violations):
    offsets, angles, maxima = [], [], []
    for index, rod in enumerate(rods):
        label = f"rod[{index}] {rod.side}"
        turns = [abs(float(angle)) for angle in rod.bend_angles_deg]
        angles.extend(turns)
        # A hand-built rod may carry individual angles but a default maximum.
        peak = max(float(rod.max_bend_deg), max(turns, default=0.0))
        maxima.append(peak)
        if peak > bend_limit:
            violations.append(f"{label}: bend {peak:g} deg > {bend_limit:g} deg")
        for level, distance in rod.tulip_offsets_mm.items():
            offset = abs(float(distance))
            offsets.append(offset)
            if offset > offset_limit:
                violations.append(f"{label} {level}: tulip offset {offset:g} mm > {offset_limit:g} mm")

    rms = math.hypot(*offsets) / math.sqrt(len(offsets)) if offsets else None
    max_bend = max(maxima, default=None)
    return {
        "rod_alignment": {
            "offset_count": len(offsets), "limit_mm": offset_limit,
            "max_offset_mm": max(offsets, default=None), "rms_offset_mm": rms,
            "cost": rms / _OFFSET_SCALE_MM if offsets else 0.0,
        },
        "rod_bend": {
            "rod_count": len(rods), "angle_count": len(angles), "limit_deg": bend_limit,
            "max_bend_deg": max_bend,
            "mean_bend_deg": sum(angles) / len(angles) if angles else None,
            "cost": max_bend / _BEND_SCALE_DEG if maxima else 0.0,
        },
    }


def evaluate_construct_objectives(
    construct: ConstructPlan,
    *,
    weights: Optional[Dict[str, float]] = None,
    fill_target_range: Tuple[float, float] = (0.55, 0.85),
    max_bend_limit_deg: float = 45.0,
    max_tulip_offset_mm: float = 6.0,
) -> ConstructObjectiveReport:
    """Return a weighted sum to minimize and an independent hard feasibility flag.

    Count each red or incomplete screw once, each over-bent rod once and each
    excessive offset once. Yellow adds 0.25 per screw to this safety term.
    The other costs are one minus mean screw score, mean distance outside the
    fill interval, RMS offset / 6 mm and peak bend / 45 degrees. The last two
    scales stay fixed when the hard limits change. Default weights are 10 for
    safety and 1 for each other term. Missing observations contribute no cost.
    """
    construct.validate()
    low, high = fill_target_range
    _finite("fill_target_range lower bound", low)
    _finite("fill_target_range upper bound", high)
    if low > high:
        raise ValueError("fill_target_range lower bound exceeds upper bound")
    _nonnegative("max_bend_limit_deg", max_bend_limit_deg)
    _nonnegative("max_tulip_offset_mm", max_tulip_offset_mm)
    effective = _DEFAULT_WEIGHTS.copy()
    for name, weight in (weights or {}).items():
        if name not in effective:
            raise ValueError(f"unknown objective weight: {name}")
        _nonnegative(f"weight {name}", weight)
        effective[name] = float(weight)

    violations = []
    terms = _screw_terms(construct.screws, float(low), float(high), violations)
    terms.update(_rod_terms(construct.rods, max_bend_limit_deg, max_tulip_offset_mm, violations))
    safety = terms["safety"]
    safety["hard_violation_count"] = len(violations)
    safety["cost"] = len(violations) + 0.25 * safety["yellow_count"]
    for name, term in terms.items():
        term["weight"] = effective[name]
        term["weighted_cost"] = term["cost"] * term["weight"]
    total = sum(term["weighted_cost"] for term in terms.values())
    _finite("total_cost", total)
    return ConstructObjectiveReport(not violations, float(total), terms, violations)
