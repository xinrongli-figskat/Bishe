from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from numbers import Real
from typing import Any, Dict, List, Optional

import numpy as np

from implant_lib import ScrewSpec
from ..anatomy.safety import SafetyFeedback
from ..plan import Plan


def _nonempty(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _side(value: str) -> None:
    if not isinstance(value, str) or value not in ("L", "R"):
        raise ValueError("side must be L or R")


def _finite(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")


def _point(name: str, value: np.ndarray) -> None:
    point = np.asarray(value)
    if point.shape != (3,) or point.dtype.kind not in "iuf" or not np.isfinite(point).all():
        raise ValueError(f"{name} must be a finite 3-vector")


def _json_value(value: Any) -> Any:
    """Convert NumPy data and encode unavailable numeric results as JSON null."""
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if value is None or isinstance(value, (str, int)):
        return value
    raise TypeError(f"Unsupported JSON value: {type(value).__name__}")


class _ConstructRecord(ABC):
    @abstractmethod
    def validate(self) -> None:
        """Raise ValueError for invalid geometry or references."""

    def to_dict(self) -> Dict[str, Any]:
        """Return a detached JSON snapshot after validating the whole record."""
        self.validate()
        return _json_value(asdict(self))


@dataclass
class ScrewCandidate(_ConstructRecord):
    """One screw placement and its optional measurements in CT LPS millimetres."""

    level: str
    side: str
    plan: Plan
    spec: Optional[ScrewSpec] = None
    tulip_center_lps: Optional[np.ndarray] = None
    safety: Optional[SafetyFeedback] = None
    scores: Dict[str, float] = field(default_factory=dict)

    def resolved_tulip_center_lps(self) -> Optional[np.ndarray]:
        """Prefer the explicit centre, or return None if the spec is also absent.

        The signed offset starts at the entry and is positive towards the tip.
        """
        if self.tulip_center_lps is not None:
            return np.array(self.tulip_center_lps, copy=True)
        if self.spec is None:
            return None
        return self.plan.entry + self.plan.axis * self.spec.tulip_offset_mm

    def validate(self) -> None:
        _nonempty("level", self.level)
        _side(self.side)
        if self.plan.side and self.plan.side != self.side:
            raise ValueError("plan.side differs from candidate side")
        if self.plan.level and self.plan.level != self.level:
            raise ValueError("plan.level differs from candidate level")
        _point("plan.entry", self.plan.entry)
        _point("plan.axis", self.plan.axis)
        _point("plan.tip", self.plan.tip)
        if self.spec is not None:
            self.spec.validate()
        center = self.resolved_tulip_center_lps()
        if center is not None:
            _point("tulip_center_lps", center)


@dataclass
class OsteotomySpec(_ConstructRecord):
    """Requested correction only. No geometric cut is applied."""

    level: str
    kind: str
    target_wedge_deg: float = 0.0
    apex_lps: Optional[np.ndarray] = None

    def validate(self) -> None:
        _nonempty("level", self.level)
        if self.kind not in ("PSO", "SPO", "VCR", "NONE"):
            raise ValueError("kind must be PSO, SPO, VCR or NONE")
        _finite("target_wedge_deg", self.target_wedge_deg)
        if self.apex_lps is not None:
            _point("apex_lps", self.apex_lps)


@dataclass
class RodPlan(_ConstructRecord):
    """Ordered screw levels and the rod's control polygon in LPS millimetres."""

    side: str
    levels: List[str]
    control_points_lps: np.ndarray
    diameter_mm: float = 5.5
    material: str = "Ti6Al4V"
    bend_angles_deg: List[float] = field(default_factory=list)
    max_bend_deg: float = 0.0
    tulip_offsets_mm: Dict[str, float] = field(default_factory=dict)

    def validate(self) -> None:
        _side(self.side)
        if not self.levels or isinstance(self.levels, str):
            raise ValueError("rod levels must be a non-empty sequence of labels")
        for level in self.levels:
            _nonempty("rod level", level)
        if len(set(self.levels)) != len(self.levels):
            raise ValueError("duplicate rod levels")
        points = np.asarray(self.control_points_lps)
        if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] != 3:
            raise ValueError("control_points_lps must have shape (N, 3) with N >= 2")
        if points.dtype.kind not in "iuf" or not np.isfinite(points).all():
            raise ValueError("control_points_lps must contain finite coordinates")
        _finite("diameter_mm", self.diameter_mm)
        if self.diameter_mm <= 0:
            raise ValueError("diameter_mm must be positive")
        _nonempty("material", self.material)
        for angle in self.bend_angles_deg:
            _finite("bend_angles_deg", angle)
        _finite("max_bend_deg", self.max_bend_deg)
        if self.max_bend_deg < 0:
            raise ValueError("max_bend_deg must be nonnegative")
        for offset in self.tulip_offsets_mm.values():
            _finite("tulip_offsets_mm", offset)


@dataclass
class ConstructPlan(_ConstructRecord):
    """Multi-level construct with unique screws keyed by (level, side)."""

    case_id: str
    screws: List[ScrewCandidate]
    rods: List[RodPlan] = field(default_factory=list)
    osteotomies: List[OsteotomySpec] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        _nonempty("case_id", self.case_id)
        keys = set()
        for screw in self.screws:
            screw.validate()
            key = (screw.level, screw.side)
            if key in keys:
                raise ValueError(f"duplicate screw at {screw.level} {screw.side}")
            keys.add(key)
        for rod in self.rods:
            rod.validate()
            for level in rod.levels:
                if (level, rod.side) not in keys:
                    raise ValueError(f"rod references missing screw at {level} {rod.side}")
        for osteotomy in self.osteotomies:
            osteotomy.validate()
