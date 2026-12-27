from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import Dict, Sequence, Tuple

import numpy as np

from planning.coords import Volume
from planning.plan import Plan
from planning.trajectory import axial_frame


# Each pair is (window level, window width) in HU.
CT_WINDOW_PRESETS = {
    "bone": (400.0, 1800.0),
    "soft_tissue": (40.0, 400.0),
    "spine": (50.0, 250.0),
}


def _finite(value: float, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    return float(value)


def _validate_window(window_level: float, window_width: float) -> Tuple[float, float]:
    return (_finite(window_level, "window_level"),
            _finite(window_width, "window_width", positive=True))


def apply_window_level(hu_slice: np.ndarray, window_level: float,
                       window_width: float) -> np.ndarray:
    """Map WL +/- WW/2 to 0..255, leaving all non-finite samples black."""
    level, width = _validate_window(window_level, window_width)
    hu = np.asarray(hu_slice, dtype=np.float64)
    display = np.zeros(hu.shape, dtype=np.uint8)
    valid = np.isfinite(hu)
    with np.errstate(over="ignore"):
        fraction = (hu[valid] - level) / width + 0.5
    display[valid] = np.rint(255.0 * np.clip(fraction, 0.0, 1.0)).astype(np.uint8)
    return display


@dataclass
class SliceImage:
    """Two aligned [row, column] images with a pixel-to-world basis in LPS mm."""

    hu: np.ndarray
    display_u8: np.ndarray
    center_lps: np.ndarray
    u_axis_lps: np.ndarray
    v_axis_lps: np.ndarray
    normal_lps: np.ndarray
    spacing_mm: float
    window_level: float
    window_width: float


def _vector(values: Sequence[float], name: str) -> np.ndarray:
    vector = np.asarray(values)
    if vector.shape != (3,) or vector.dtype.kind not in "iuf" or not np.isfinite(vector).all():
        raise ValueError(f"{name} must be a finite 3-vector")
    return vector.astype(np.float64, copy=True)


def _unit(values: Sequence[float], name: str) -> np.ndarray:
    vector = _vector(values, name)
    scale = np.max(np.abs(vector))
    if scale == 0:
        raise ValueError(f"{name} must be non-zero")
    vector /= scale
    return vector / np.linalg.norm(vector)


def _offsets(extent: float, spacing: float) -> np.ndarray:
    intervals = round(extent / spacing)
    return (np.arange(intervals + 1) - intervals / 2.0) * spacing


def extract_oblique_slice(
    volume: Volume,
    center_lps: Sequence[float],
    u_axis_lps: Sequence[float],
    v_axis_lps: Sequence[float],
    *,
    width_mm: float = 120.0,
    height_mm: float = 120.0,
    spacing_mm: float = 1.0,
    window_level: float = 400.0,
    window_width: float = 1800.0,
    outside_hu: float = -1000.0,
) -> SliceImage:
    """Sample one centered LPS plane. Columns advance along u and rows along v.

    As in planning.anatomy.frames, each extent spans the first and last pixel
    centers, giving round(extent / spacing) + 1 samples. Even-sized images
    place the requested center halfway between the two central samples.
    """
    width = _finite(width_mm, "width_mm", positive=True)
    height = _finite(height_mm, "height_mm", positive=True)
    spacing = _finite(spacing_mm, "spacing_mm", positive=True)
    level, window = _validate_window(window_level, window_width)
    center = _vector(center_lps, "center_lps")
    u = _unit(u_axis_lps, "u_axis_lps")
    v = _unit(v_axis_lps, "v_axis_lps")
    # A second projection removes round-off left by near-parallel input axes.
    for _ in range(2):
        v -= (v @ u) * u
    length = np.linalg.norm(v)
    if length < 1e-12:
        raise ValueError("u_axis_lps and v_axis_lps must not be collinear")
    v /= length
    normal = np.cross(u, v)

    x = _offsets(width, spacing)
    y = _offsets(height, spacing)
    points = center + x[None, :, None] * u + y[:, None, None] * v
    samples = volume.sample_linear(points.reshape(-1, 3), fill=outside_hu)
    hu = samples.reshape(len(y), len(x)).astype(np.float32)
    return SliceImage(hu, apply_window_level(hu, level, window), center, u, v, normal,
                      spacing, level, window)


def extract_orthogonal_slices(
    volume: Volume,
    center_lps: Sequence[float],
    *,
    size_mm: float = 120.0,
    spacing_mm: float = 1.0,
    window_level: float = 400.0,
    window_width: float = 1800.0,
) -> Dict[str, SliceImage]:
    """Return axial, coronal and sagittal planes in patient LPS coordinates.

    Increasing columns/rows point left/posterior (+X/+Y) for axial,
    left/inferior (+X/-Z) for coronal and posterior/inferior (+Y/-Z)
    for sagittal. Normals are +Z, +Y and -X respectively.
    """
    left, posterior, superior = np.eye(3)
    planes = {"axial": (left, posterior), "coronal": (left, -superior),
              "sagittal": (posterior, -superior)}
    return {
        name: extract_oblique_slice(volume, center_lps, u, v, width_mm=size_mm,
                                    height_mm=size_mm, spacing_mm=spacing_mm,
                                    window_level=window_level, window_width=window_width)
        for name, (u, v) in planes.items()
    }


def extract_screw_oblique_slices(
    volume: Volume,
    plan: Plan,
    *,
    size_mm: float = 80.0,
    spacing_mm: float = 0.5,
    window_level: float = 400.0,
    window_width: float = 1800.0,
) -> Dict[str, SliceImage]:
    """Center both planes at mid-shaft. The longitudinal columns and the
    cross-section normal point from entry towards tip. Both share the same
    row direction, using axial_frame's fallback for a cranio-caudal screw.
    """
    axis = _unit(plan.axis, "plan.axis")
    center = (plan.entry + plan.tip) / 2.0
    up, transverse = axial_frame(axis)
    return {
        name: extract_oblique_slice(volume, center, u, -up, width_mm=size_mm,
                                    height_mm=size_mm, spacing_mm=spacing_mm,
                                    window_level=window_level, window_width=window_width)
        for name, u in (("in_plane", axis), ("cross_section", transverse))
    }
