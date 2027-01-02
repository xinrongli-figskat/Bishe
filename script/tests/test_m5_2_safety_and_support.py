from __future__ import annotations

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
import SimpleITK as sitk

from planning import feature_pipeline
from planning.anatomy import pedicle
from planning.coords import Volume
from planning.providers import TrajectoryOptimizerGenerator
from tests import phantoms


@pytest.fixture(scope="module")
def phantom():
    bone, ct = phantoms.vertebra_phantom()
    located = pedicle.localize_pedicles(bone, ct)
    assert located.status == "ok"
    assert not any(s.oblique_support for s in located.sides.values())
    return bone, Volume.from_sitk(ct), located


def _partial(phantom, keep, *, drop_junction=False):
    bone, vol, original = phantom
    # Force the failure before F4 preparation. Retain the failed side's old
    # geometry deliberately to check that status gates it unconditionally.
    sides = {}
    for key, s in original.sides.items():
        if s.side_lps == keep:
            sides[key] = replace(s, junction_profile=None) if drop_junction else s
        else:
            sides[key] = replace(s, status="axis_not_converged", exit_reason="iteration_limit")
    partial = replace(original, status="partial", sides=sides)
    with patch.object(feature_pipeline, "localize_pedicles", return_value=partial):
        return feature_pipeline.prepare_anatomy(vol, bone)


@pytest.mark.parametrize("keep,good,bad", [("left", "L", "R"), ("right", "R", "L")])
def test_unilateral_safety_before_feature_extraction(phantom, keep, good, bad):
    anatomy = _partial(phantom, keep)
    assert anatomy.regions.unilateral_side == keep
    assert set(anatomy.regions.facets) == {keep}
    assert "safety_unilateral_junction_" + keep in anatomy.flags
    body = anatomy.body_region
    assert "body_junction_unavailable" in body.flags
    assert list(body.junction_points) == [keep] and body.plane_origin is None
    assert not sitk.GetArrayViewFromImage(body.mask).any()
    point = body.junction_points[keep]
    assert anatomy.regions.posterior_limit == pytest.approx(
        anatomy.regions.grid.world_to_cindex(point)[0, 1])
    generator = TrajectoryOptimizerGenerator()
    candidates = generator.propose(anatomy, "L4", good)
    assert candidates and all(c.side == good and not c.safety.missing for c in candidates)
    assert all(c.safety.status != "red" for c in candidates)
    assert generator.propose(anatomy, "L4", bad) == []
    assert generator.propose(anatomy.pedicles, "L4", bad) == []


def test_unavailable_junction_cannot_create_a_plane(phantom):
    anatomy = _partial(phantom, "right", drop_junction=True)
    assert anatomy.regions is None and not anatomy.body_region.junction_points
    assert "safety_unilateral_junction_unavailable" in anatomy.flags
    assert TrajectoryOptimizerGenerator().propose(anatomy, "L4", "R") == []


def test_reject_invalid_misaligned_or_cut_support(phantom):
    anatomy = _partial(phantom, "left")
    bone, ped, body = anatomy.bone_mask, anatomy.pedicles, anatomy.body_region
    point = np.asarray(body.junction_points["left"])
    invalid = [point + 3*ped.frame.lr, np.full(3, np.nan), ped.frame.canal_center]
    for p in invalid:
        assert pedicle.safety_regions(bone, ped, replace(body, junction_points={"left": p})) is None
    shifted = sitk.Image(bone)
    shifted.SetOrigin(tuple(np.array(bone.GetOrigin()) + 1))
    assert pedicle.safety_regions(shifted, ped, body) is None
    assert pedicle.safety_regions(bone, ped, replace(body, flags=body.flags +
                                                    ["bone_touches_image_boundary"])) is None
    gap = sitk.Image(bone)
    gap[bone.TransformPhysicalPointToIndex(tuple(point))] = 0
    assert pedicle.safety_regions(gap, ped, body) is None
    wrong = replace(ped.frame, ap=ped.frame.si)
    assert pedicle.safety_regions(bone, replace(ped, frame=wrong), body) is None
    with patch.object(pedicle, "_axis_reaches_body", return_value=False):
        assert pedicle.safety_regions(bone, ped, body) is None


def test_only_complete_oblique_sections_may_seed(phantom):
    bone, _, located = phantom
    center = phantoms.ISTHMUS[1]
    d = pedicle._oblique_support_axis(bone, center, located.frame, .5)
    assert d is not None and np.linalg.norm(d) == pytest.approx(1.)
    assert d @ located.frame.ap > 0
    assert pedicle._oblique_support_axis(bone*0, center, located.frame, .5) is None
    # A fully occupied slab has no measurable contour in any direction.
    assert pedicle._oblique_support_axis(bone*0 + 1, center, located.frame, .5) is None


def test_abrupt_transverse_jump_recovers_without_extra_iterations(phantom):
    bone, vol, _ = phantom
    sweep = pedicle._sweep

    def with_branch(frame, sign, seed_u, seed_w, restrict, limit):
        s, areas, centers, comps = sweep(frame, sign, seed_u, seed_w, restrict, limit)
        if restrict:
            # A branch merging at a single AP position perturbs the centroid.
            j = np.flatnonzero((s > 0) & (s < 4))[0]
            centers[j] += 5*frame.axes[:, 0]
        return s, areas, centers, comps

    with patch.object(pedicle, "_sweep", with_branch):
        first = pedicle.localize_pedicles(bone, vol.to_sitk())
        repeat = pedicle.localize_pedicles(bone, vol.to_sitk())
        short = pedicle.localize_pedicles(bone, vol.to_sitk(), max_iter=1)
        with patch.object(pedicle, "_axis_reaches_body", return_value=False):
            guarded = pedicle.localize_pedicles(bone, vol.to_sitk())
    for k, side in first.sides.items():
        assert side.oblique_support and side.status == "ok"
        assert side.iterations <= 25 and side.last_angle_change_deg < .2
        assert side.iterations == repeat.sides[k].iterations
        np.testing.assert_allclose(side.axis, repeat.sides[k].axis, atol=1e-9)
        sign = 1 if side.side_lps == "left" else -1
        assert pedicle._angle_deg(side.axis, phantoms.pedicle_direction(sign)) < 2.
        assert short.sides[k].iterations == 1 and short.sides[k].status == "axis_not_converged"
        assert guarded.sides[k].exit_reason == "anatomical_plausibility_failed"
        assert guarded.sides[k].entry_std is None
