from __future__ import annotations

from unittest import TestCase
from unittest.mock import patch

import numpy as np

from planning.providers import (
    ExistingPoseRegistrationAdapter,
    LandmarkProvider,
    PassthroughMaskProvider,
    PedicleAnatomyLandmarkProvider,
    RegistrationAdapter,
    SegmentationProvider,
    TrajectoryGenerator,
)


def test_provider_protocols_are_runtime_checkable():
    assert isinstance(PassthroughMaskProvider(), SegmentationProvider)
    assert isinstance(PedicleAnatomyLandmarkProvider(), LandmarkProvider)
    assert isinstance(ExistingPoseRegistrationAdapter(), RegistrationAdapter)
    assert not isinstance(object(), TrajectoryGenerator)


def test_landmarks_forward_mask_ct_and_options():
    import SimpleITK as sitk

    from planning.coords import Volume

    ct = sitk.Image([3, 4, 5], sitk.sitkInt16)
    ct.SetOrigin((10.0, -3.0, 2.0))
    ct.SetSpacing((0.5, 0.5, 1.0))
    mask = sitk.Image(ct.GetSize(), sitk.sitkUInt8)
    mask.CopyInformation(ct)
    provider = PedicleAnatomyLandmarkProvider()
    with patch("planning.anatomy.pedicle.localize_pedicles") as localize:
        result = provider.localize(ct, mask, spacing=0.75, max_iter=3)
        localize.assert_called_once_with(mask, ct, spacing=0.75, max_iter=3)
        assert result is localize.return_value

        provider.localize(Volume.from_sitk(ct), mask)
        forwarded_mask, forwarded_ct = localize.call_args.args
        assert forwarded_mask is mask
        assert forwarded_ct.GetOrigin() == ct.GetOrigin()
        assert forwarded_ct.GetSpacing() == ct.GetSpacing()


def test_existing_pose_preserves_direction_and_returns_float64_copy():
    matrix = np.array([[0, -1, 0, 10], [1, 0, 0, -2],
                       [0, 0, 1, 3], [0, 0, 0, 1]], dtype=np.float32)
    adapter = ExistingPoseRegistrationAdapter(matrix)
    pose = adapter.align(None, None)
    assert pose.dtype == np.float64
    np.testing.assert_array_equal(pose @ [1, 2, 3, 1], [8, -1, 6, 1])

    other = np.eye(4)
    copy = adapter.align(None, None, matrix=other)
    np.testing.assert_array_equal(copy, other)
    assert not np.shares_memory(copy, other)
    np.testing.assert_array_equal(adapter.align(None, None), matrix)


def _assert_rejected(matrix):
    with TestCase().assertRaises(ValueError):
        ExistingPoseRegistrationAdapter(matrix).align(None, None)


def test_existing_pose_rejects_shear_and_reflection():
    shear = np.eye(4)
    shear[0, 1] = 0.1  # determinant is still +1
    _assert_rejected(shear)
    _assert_rejected(np.diag([-1.0, 1.0, 1.0, 1.0]))


def test_existing_pose_rejects_bad_last_row_and_nonfinite_values():
    for index, value in [((3, 0), 0.1), ((3, 3), 0.0), ((1, 1), np.nan),
                         ((2, 3), np.inf), ((0, 3), -np.inf)]:
        matrix = np.eye(4)
        matrix[index] = value
        _assert_rejected(matrix)


def test_existing_pose_rejects_missing_malformed_and_nonnumeric_matrices():
    for matrix in (None, np.eye(3), np.zeros((3, 4)), np.eye(4).ravel(),
                   np.eye(4, dtype=bool), np.eye(4, dtype=complex), np.eye(4).astype(str)):
        _assert_rejected(matrix)


def test_existing_pose_uses_registration_record_absolute_tolerances():
    matrix = np.eye(4)
    matrix[3, 3] += 0.9e-6
    matrix[0, 1] = 0.9e-5
    np.testing.assert_array_equal(ExistingPoseRegistrationAdapter(matrix).align(None, None), matrix)
    matrix[3, 3] = 1.0 + 1.1e-6
    _assert_rejected(matrix)
    matrix[3, 3] = 1.0
    matrix[0, 1] = 1.1e-5
    _assert_rejected(matrix)
    # The Gram matrix passes, but the determinant differs from one by > 1e-5.
    _assert_rejected(np.diag([1.000004, 1.000004, 1.000004, 1.0]))


def test_passthrough_mask_preserves_identity():
    mask = np.zeros((2, 3, 4), dtype=np.uint8)
    provider = PassthroughMaskProvider(mask)
    assert provider.segment(None) is mask
    other = np.ones_like(mask)
    assert provider.segment(None, mask=other) is other
    assert provider.segment(None) is mask


def test_passthrough_mask_requires_explicit_mask():
    with TestCase().assertRaisesRegex(ValueError, "mask"):
        PassthroughMaskProvider().segment(None)
