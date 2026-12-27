from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


@dataclass
class SpinopelvicLandmarks:
    """Physical CT landmarks in LPS mm (+X left, +Y posterior, +Z superior)."""

    s1_anterior_lps: Optional[np.ndarray] = None
    s1_posterior_lps: Optional[np.ndarray] = None
    l1_anterior_lps: Optional[np.ndarray] = None
    l1_posterior_lps: Optional[np.ndarray] = None
    c7_center_lps: Optional[np.ndarray] = None
    femoral_head_left_lps: Optional[np.ndarray] = None
    femoral_head_right_lps: Optional[np.ndarray] = None
    cobb_upper_left_lps: Optional[np.ndarray] = None
    cobb_upper_right_lps: Optional[np.ndarray] = None
    cobb_lower_left_lps: Optional[np.ndarray] = None
    cobb_lower_right_lps: Optional[np.ndarray] = None

    def validate(self) -> None:
        """Check all supplied points and each available projected direction."""
        _project(self)

    def to_dict(self) -> Dict[str, Any]:
        self.validate()
        return {name: None if point is None else np.asarray(point, dtype=float).tolist()
                for name, point in asdict(self).items()}


def _number(value: Optional[float]) -> Optional[float]:
    return float(value) if value is not None and math.isfinite(value) else None


@dataclass
class SpinopelvicMetrics:
    ss_deg: Optional[float] = None
    pt_deg: Optional[float] = None
    pi_deg: Optional[float] = None
    ll_deg: Optional[float] = None
    pi_ll_deg: Optional[float] = None
    sva_mm: Optional[float] = None
    coronal_cobb_deg: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {name: _number(value) for name, value in asdict(self).items()}


@dataclass
class _Projection:
    s1: Optional[np.ndarray]
    l1: Optional[np.ndarray]
    hip_to_sacrum: Optional[np.ndarray]
    cobb_upper: Optional[np.ndarray]
    cobb_lower: Optional[np.ndarray]
    sva_mm: Optional[float]


def _direction(start, end, horizontal: int, label: str) -> Optional[np.ndarray]:
    if start is None or end is None:
        return None
    vector = (end - start)[[horizontal, 2]]
    length = math.hypot(*vector)
    if length == 0:
        raise ValueError(f"{label} has zero projected length")
    return vector / length


def _project(landmarks: SpinopelvicLandmarks) -> _Projection:
    points = {}
    for field in fields(landmarks):
        value = getattr(landmarks, field.name)
        if value is None:
            points[field.name] = None
            continue
        point = np.asarray(value)
        if point.shape != (3,) or point.dtype.kind not in "iuf" or not np.isfinite(point).all():
            raise ValueError(f"{field.name} must be a finite 3-vector in LPS mm")
        points[field.name] = point.astype(float, copy=False)

    anterior, posterior = points["s1_anterior_lps"], points["s1_posterior_lps"]
    midpoint = None
    if anterior is not None and posterior is not None:
        midpoint = 0.5 * anterior + 0.5 * posterior
    left, right = points["femoral_head_left_lps"], points["femoral_head_right_lps"]
    if left is not None and right is not None:
        hip = 0.5 * left + 0.5 * right
    else:
        hip = left if left is not None else right

    c7 = points["c7_center_lps"]
    return _Projection(
        s1=_direction(posterior, anterior, 1, "S1"),
        l1=_direction(points["l1_posterior_lps"], points["l1_anterior_lps"], 1, "L1"),
        hip_to_sacrum=_direction(hip, midpoint, 1, "hip axis to S1 midpoint"),
        cobb_upper=_direction(points["cobb_upper_right_lps"], points["cobb_upper_left_lps"],
                              0, "upper Cobb endplate"),
        cobb_lower=_direction(points["cobb_lower_right_lps"], points["cobb_lower_left_lps"],
                              0, "lower Cobb endplate"),
        sva_mm=float(posterior[1] - c7[1]) if posterior is not None and c7 is not None else None,
    )


def _angle_deg(a: np.ndarray, b: np.ndarray, *, acute: bool = False) -> float:
    """Signed rotation between vectors, or the acute angle between unoriented lines."""
    det = a[0] * b[1] - a[1] * b[0]
    dot = a @ b
    if acute:
        det, dot = abs(det), abs(dot)
    return math.degrees(math.atan2(det, dot))


def compute_spinopelvic_metrics(landmarks: SpinopelvicLandmarks) -> SpinopelvicMetrics:
    """Measure geometry in CT LPS without inferring a standing posture.

    In sagittal (Y, Z), SS is positive for anterior descent of S1. PT is
    positive when the S1 midpoint M is posterior to the hip centre H. PI is
    the unsigned angle from the downward S1 normal to M -> H, so PI = PT + SS
    for conventional anatomy. LL is the signed L1-to-S1 rotation of the
    posterior-to-anterior vectors (lordosis positive). Anterior C7 offset is
    positive. Coronal Cobb uses the acute angle of the two lines in (X, Z).
    """
    p = _project(landmarks)
    result = SpinopelvicMetrics(sva_mm=p.sva_mm)
    if p.s1 is not None:
        dy, dz = p.s1
        result.ss_deg = math.degrees(math.atan2(-dz, -dy))
        if p.hip_to_sacrum is not None:
            posterior, superior = p.hip_to_sacrum
            result.pt_deg = math.degrees(math.atan2(posterior, superior))
            normal = np.array([-dz, dy])
            if normal[1] > 0:
                normal = -normal
            result.pi_deg = abs(_angle_deg(normal, -p.hip_to_sacrum))
        if p.l1 is not None:
            result.ll_deg = _angle_deg(p.l1, p.s1)
        if result.pi_deg is not None and result.ll_deg is not None:
            result.pi_ll_deg = result.pi_deg - result.ll_deg
    if p.cobb_upper is not None and p.cobb_lower is not None:
        result.coronal_cobb_deg = _angle_deg(p.cobb_upper, p.cobb_lower, acute=True)
    return result


@dataclass
class PrePostMetricRow:
    metric: str
    unit: str
    pre: Optional[float]
    post: Optional[float]
    delta: Optional[float]
    reference_note: str

    def to_dict(self) -> Dict[str, Any]:
        return dict(metric=self.metric, unit=self.unit, pre=_number(self.pre),
                    post=_number(self.post), delta=_number(self.delta),
                    reference_note=self.reference_note)


# Descriptive references only. These values do not affect computation or feasibility.
_TABLE = (
    ("coronal_cobb_deg", "deg", "参考范围需结合曲线类型，前后比较宜选取相同端椎。"),
    ("sva_mm", "mm", "成人站立位参考范围 SVA < 50 mm，前移为正。"),
    ("pt_deg", "deg", "成人站立位参考范围 PT < 20 deg，结合年龄与 PI 解读。"),
    ("pi_deg", "deg", "参考范围因个体骨盆形态而异，结合 PT 与 SS 核对。"),
    ("ss_deg", "deg", "参考范围随骨盆形态和体位变化，结合 PI 与 PT 解读。"),
    ("ll_deg", "deg", "L1–S1 前凸为正，参考范围需结合 PI 和年龄。"),
    ("pi_ll_deg", "deg", "成人站立位参考范围 PI-LL <= 10 deg，需结合年龄与体位解读。"),
)


def compare_pre_post_spinopelvic(
    pre: SpinopelvicMetrics, post: SpinopelvicMetrics,
) -> List[PrePostMetricRow]:
    """Return all seven rows in display order. Delta is post minus pre."""
    before, after = pre.to_dict(), post.to_dict()
    rows = []
    for metric, unit, note in _TABLE:
        a, b = before[metric], after[metric]
        delta = b - a if a is not None and b is not None else None
        rows.append(PrePostMetricRow(metric, unit, a, b, delta, note))
    return rows


def pre_post_table_to_dict(rows: Sequence[PrePostMetricRow]) -> List[Dict[str, Any]]:
    """Export an ordered JSON array with one dictionary per row."""
    return [row.to_dict() for row in rows]
