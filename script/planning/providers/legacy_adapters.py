from __future__ import annotations

import numpy as np


class PedicleAnatomyLandmarkProvider:
    """Run the existing pedicle localizer with a SimpleITK mask and optional CT."""

    def localize(self, volume, bone_mask, **opts):
        from ..anatomy.pedicle import localize_pedicles
        from ..coords import Volume

        ct = volume.to_sitk() if isinstance(volume, Volume) else volume
        return localize_pedicles(bone_mask, ct, **opts)


class ExistingPoseRegistrationAdapter:
    """Use a supplied moving_LPS_mm_to_fixed_LPS_mm pose without fitting a new one."""

    def __init__(self, matrix=None):
        self._matrix = matrix

    def align(self, moving, fixed, **opts) -> np.ndarray:
        """Validate the supplied matrix, allowing a per-call matrix override."""
        matrix = opts.get("matrix", self._matrix)
        if matrix is None:
            raise ValueError("An external registration matrix is required")
        raw = np.asarray(matrix)
        if raw.shape != (4, 4) or raw.dtype.kind not in "iuf":
            raise ValueError("Expected a real numeric 4x4 registration matrix")

        # Match planning.screw_review.registration_record without its case metadata.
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
