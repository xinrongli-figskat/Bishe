from __future__ import annotations

from dataclasses import dataclass, fields
import math
from numbers import Real


@dataclass
class ScrewSpec:
    """Screw dimensions in millimetres, with a signed tulip offset."""

    outer_diameter_mm: float
    inner_diameter_mm: float
    length_mm: float
    pitch_mm: float
    head_height_mm: float
    tulip_offset_mm: float = 0.0

    def validate(self) -> None:
        """Raise ValueError for non-finite values or inconsistent dimensions."""
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{field.name} must be a finite number")

        if not self.outer_diameter_mm > self.inner_diameter_mm >= 0:
            raise ValueError("expected outer_diameter_mm > inner_diameter_mm >= 0")
        if self.length_mm <= 0:
            raise ValueError("length_mm must be positive")
        if self.pitch_mm <= 0:
            raise ValueError("pitch_mm must be positive")
        if self.head_height_mm < 0:
            raise ValueError("head_height_mm must be nonnegative")
