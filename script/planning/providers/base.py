from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class SegmentationProvider(Protocol):
    def segment(self, volume, **opts): ...


@runtime_checkable
class LandmarkProvider(Protocol):
    def localize(self, volume, bone_mask, **opts): ...


@runtime_checkable
class TrajectoryGenerator(Protocol):
    def propose(self, anatomy, level: str, side: str, top_k: int = 5, **opts): ...


@runtime_checkable
class RegistrationAdapter(Protocol):
    def align(self, moving, fixed, **opts) -> np.ndarray:
        """Return a 4x4 rigid transform in the moving_LPS_mm_to_fixed_LPS_mm direction."""
        ...
