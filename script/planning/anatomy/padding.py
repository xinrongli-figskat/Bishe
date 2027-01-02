from __future__ import annotations

"""Physical-grid padding for explicitly identified tight, complete vertebra ROIs."""
import numpy as np
import SimpleITK as sitk

from ..coords import CTGeometry, Volume


def pad_volume_and_mask_if_touching_boundary(
    volume: Volume, mask: sitk.Image, *, margin_mm: float = 12.0
) -> tuple[Volume, sitk.Image]:
    """Pad a *known complete* crop equally on both ends of each physical image axis.

    Calling this function asserts that exterior background is appropriate.
    Contact alone cannot distinguish truncation from a tight bounding box.
    Unknown or physically truncated input must use the unpadded safety checks.
    """
    if not np.isfinite(margin_mm) or margin_mm < 12:
        raise ValueError("Require a finite margin of at least 12 mm")
    g = volume.geom
    if mask.GetDimension() != 3 or mask.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("Expected a 3D scalar mask")
    b = CTGeometry.from_sitk(mask)
    if not (np.array_equal(g.size, b.size) and np.isfinite(g.spacing).all() and
            np.all(g.spacing > 0) and all(np.allclose(x, y, atol=1e-9, rtol=0)
            for x, y in ((g.spacing, b.spacing), (g.origin, b.origin), (g.direction, b.direction)))):
        raise ValueError("CT and mask must share a physical grid")
    array = sitk.GetArrayViewFromImage(mask)
    if not np.isfinite(array).all():
        raise ValueError("Nonfinite mask")
    if not any(array.take(i, axis=a).any() for a in range(3) for i in (0, -1)):
        return volume, mask

    pad = np.ceil(margin_mm / g.spacing).astype(int)
    # Voxel i becomes i+pad. Undo that displacement along the image axes
    # in the world frame, including rotations and negative axis directions.
    origin = g.origin - g.direction @ (pad * g.spacing)
    grid = CTGeometry(origin, g.spacing.copy(), g.direction.copy(), g.size + 2*pad)
    ct = volume.array
    if ct.dtype.kind in "ub" or (ct.dtype.kind == "i" and ct.itemsize == 1):
        ct = ct.astype(np.promote_types(ct.dtype, np.int16))
    data = np.pad(ct, [(int(n), int(n)) for n in pad[::-1]], constant_values=-1000)
    padded = sitk.ConstantPad(mask, pad.tolist(), pad.tolist(), 0)
    padded.SetOrigin(tuple(origin))
    return Volume(data, grid), padded
