from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
import SimpleITK as sitk

from planning.anatomy import pedicle
from planning.anatomy.padding import pad_volume_and_mask_if_touching_boundary
from planning.coords import Volume
from tests.phantoms import vertebra_phantom
from tools.eval_real_case import evaluate_case


def test_oblique_pad_preserves_every_world_point_and_air():
    ct = sitk.GetImageFromArray(np.arange(7 * 9 * 11, dtype=np.uint16).reshape(7, 9, 11))
    ct.SetSpacing((.63, 1.1, 2.2))
    ct.SetOrigin((24.1, -48.3, 113.5))
    ct.SetDirection((.6, -.8, 0., 0., 0., -1., .8, .6, 0.))
    mask = ct > 0
    vol = Volume.from_sitk(ct)
    padded, bone = pad_volume_and_mask_if_touching_boundary(vol, mask)
    pad = np.ceil(12. / np.array(ct.GetSpacing())).astype(int)
    idx = np.indices(ct.GetSize()).reshape(3, -1).T
    xyz = vol.geom.index_to_world(idx)
    for grid in (padded.geom, Volume.from_sitk(bone).geom):
        error = np.linalg.norm(grid.index_to_world(idx+pad)-xyz, axis=1)
        assert error.max() < 1e-9
        np.testing.assert_array_equal(grid.size, vol.geom.size + 2*pad)
        np.testing.assert_array_equal(grid.direction, vol.geom.direction)
    inner = tuple(slice(i, -i) for i in pad[::-1])
    np.testing.assert_array_equal(padded.array[inner], vol.array)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(bone)[inner], sitk.GetArrayFromImage(mask))
    exterior = np.ones_like(padded.array, dtype=bool)
    exterior[inner] = False
    assert np.all(padded.array[exterior] == -1000)
    assert not sitk.GetArrayFromImage(bone)[exterior].any()
    v2, m2 = pad_volume_and_mask_if_touching_boundary(padded, bone)
    assert v2 is padded and m2 is bone
    mask.SetOrigin((0., 0., 0.))
    with pytest.raises(ValueError, match="physical grid"):
        pad_volume_and_mask_if_touching_boundary(vol, mask)


@pytest.mark.parametrize("margin", [float("nan"), float("inf"), -1., 11.9])
def test_unsafe_margin_rejected(margin):
    ct = sitk.Image(5, 6, 7, sitk.sitkInt16)
    with pytest.raises(ValueError, match="margin"):
        pad_volume_and_mask_if_touching_boundary(Volume.from_sitk(ct), ct > 0, margin_mm=margin)


def test_only_explicit_complete_roi_can_restore_safety_and_candidates(tmp_path):
    mask, ct = vertebra_phantom()
    bounds = sitk.LabelShapeStatisticsImageFilter()
    bounds.Execute(mask)
    box = bounds.GetBoundingBox(1)
    paths = []
    for image, name in ((ct, "ct"), (mask, "mask")):
        paths.append(tmp_path / (name + ".mha"))
        sitk.WriteImage(sitk.RegionOfInterest(image, box[3:], box[:3]), str(paths[-1]))
    raw = evaluate_case(*paths, tmp_path / "raw")
    assert raw["padding_xyz"] == [0, 0, 0]
    assert raw["status"] == "no_candidates"
    assert all(r["failure_reason"] == "safety_geometry_unavailable" for r in raw["sides"].values())
    result = evaluate_case(*paths, tmp_path / "complete", tight_roi=True)
    assert result["padding_xyz"] == [24, 24, 24]
    assert result["feasible"] and result["planned_sides"] == ["L", "R"]
    assert all(r["candidate_count"] > 0 for r in result["sides"].values())
    for side in "LR":
        for key in ("status", "iterations", "last_angle_change_deg", "width_inscribed_inner_mm"):
            assert result["sides"][side][key] == raw["sides"][side][key]


def test_anatomical_guard_rejects_outward_posterior_axis_on_either_side():
    frame = pedicle.VertebraFrame(np.zeros(3), np.array([0., -20., 0.]),
                                   np.array([1., 0., 0.]), np.array([0., -1., 0.]),
                                   np.array([0., 0., 1.]), (-12., 12.), (-7., 7.), 10)
    for sign in (-1, 1):
        center = np.array([sign*10., 4., 0.])
        axis = np.array([sign*.6, -.8, 0.])
        assert pedicle._posterior_arch_seed(frame, center, axis, sign)
        assert not pedicle._axis_reaches_body(frame, center, axis, sign, 40.)
        # The posterior arch tangent can drift past the percentile-based edge.
        outside = np.array([sign*12.2, 3., 0.])
        drifting = np.array([sign*.4, -.7, np.sqrt(.35)])
        assert not pedicle._posterior_arch_seed(frame, outside, drifting, sign)
        assert not pedicle._axis_reaches_body(frame, outside, drifting, sign, 32.)
        assert pedicle._axis_reaches_body(frame, [sign*14., 1., 0.], frame.ap, sign, 25.)


def test_numerical_convergence_without_anterior_bone_is_not_ok():
    mask, ct = vertebra_phantom()
    with patch.object(pedicle, "_march", return_value=0.):
        result = pedicle.localize_pedicles(mask, ct)
    assert result.status == "no_pedicle_found"
    for side in result.sides.values():
        assert side.last_angle_change_deg < .2
        assert side.status == side.exit_reason == "anatomical_plausibility_failed"
        assert side.entry_std is None and side.junction_profile is None
        assert not np.isfinite(side.width_inscribed_outer)
