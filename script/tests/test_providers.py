from __future__ import annotations

import subprocess
import sys
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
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
    TrajectoryOptimizerGenerator,
)


def test_provider_protocols_are_runtime_checkable():
    assert isinstance(PassthroughMaskProvider(), SegmentationProvider)
    assert isinstance(PedicleAnatomyLandmarkProvider(), LandmarkProvider)
    assert isinstance(ExistingPoseRegistrationAdapter(), RegistrationAdapter)
    assert isinstance(TrajectoryOptimizerGenerator(), TrajectoryGenerator)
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


@lru_cache(maxsize=1)
def _prepared_phantom():
    from planning.coords import Volume
    from planning.feature_pipeline import prepare_anatomy
    from tests.phantoms import vertebra_phantom

    mask, ct = vertebra_phantom()
    return prepare_anatomy(Volume.from_sitk(ct), mask)


def test_generator_bilateral_phantoms_feed_construct_optimizer_directly():
    from implant_lib import ScrewSpec
    from planning.construct import ScrewCandidate, optimize_construct
    from tests.phantoms import vertebra_phantom

    # Independent localization on a caudally translated copy for the second level.
    mask, ct = vertebra_phantom()
    for image in (mask, ct):
        image.SetOrigin(tuple(np.array(image.GetOrigin()) - [0., 0., 45.]))
    lower = PedicleAnatomyLandmarkProvider().localize(ct, mask)
    spec = ScrewSpec(3., 2., 35., 1.5, 5., tulip_offset_mm=-4.)
    generator = TrajectoryOptimizerGenerator()
    pools = {}
    for level, anatomy in (("L4", _prepared_phantom()), ("L5", lower)):
        for side in ("L", "R"):
            pool = generator.propose(anatomy, level, side, top_k=3, spec=spec)
            assert len(pool) == 3
            assert len({tuple(np.r_[c.plan.entry, c.plan.axis]) for c in pool}) == 3
            for candidate in pool:
                assert isinstance(candidate, ScrewCandidate)
                candidate.validate()
                plan = candidate.plan
                assert (candidate.level, candidate.side) == (plan.level, plan.side) == (level, side)
                assert candidate.spec == spec
                assert (plan.outer_diameter, plan.inner_diameter, plan.length) == (3., 2., 35.)
                np.testing.assert_allclose(candidate.resolved_tulip_center_lps(),
                                           plan.entry - 4. * plan.axis)
                assert candidate.safety.status == "green" and candidate.safety.gr_grade == "A"
                assert not candidate.safety.missing and not candidate.safety.violations
                assert candidate.safety.pedicle_fill_ratio == candidate.scores["f8_fill_ratio"]
                assert candidate.scores["min_clearance_mm"] > 0
                assert np.isfinite(list(candidate.scores.values())).all()
            pools[level, side] = pool

    result = optimize_construct("PHANTOM", ["L4", "L5"], pools)
    assert result.evaluated_count == 3**4 and result.best_report.feasible
    assert len(result.best_plan.screws) == 4
    assert [(r.side, r.levels) for r in result.best_plan.rods] == [
        ("L", ["L4", "L5"]), ("R", ["L4", "L5"])]


def test_generator_default_grid_and_optional_mechanical_scores():
    from planning.biomechanics import estimate_pullout_force_varghese_surrogate

    scored = []

    def foam_reference(plan):
        scored.append(plan)
        # Fixed test foam inputs only. No patient HU or density is inferred.
        return estimate_pullout_force_varghese_surrogate(80., 100., 0.)

    pool = TrajectoryOptimizerGenerator().propose(
        _prepared_phantom(), "L4", "R", mechanical_scorer=foam_reference)
    assert len(pool) == len(scored) == 5
    margins = [c.scores["min_clearance_mm"] for c in pool]
    assert margins == sorted(margins, reverse=True)
    for candidate, plan in zip(pool, scored):
        assert candidate.plan is plan
        assert (plan.outer_diameter, plan.length) == (3., 35.)
        assert candidate.scores["estimated_pullout_force_n"] == 286.
        assert "optimizer_risk" not in candidate.scores


def test_generator_ranks_optimizer_scores_and_never_pads_a_short_pool():
    from planning.trajectory_optimizer import OptimizeConfig

    class TestRisk:
        def predict_proba(self, row):
            assert np.isfinite(row["f1_entry_hu"])
            return row["f7_insert_len_mm"] / 100.

    anatomy = _prepared_phantom()
    config = OptimizeConfig(entry_range_mm=0., angle_range_deg=0., refine_top_k=0,
                            lengths_mm=(35., 30.), diameters_mm=(3., 5.5))
    generator = TrajectoryOptimizerGenerator()
    options = dict(config=config, risk_model=TestRisk())
    pool = generator.propose(anatomy, "L4", "L", **options)
    assert [c.plan.length for c in pool] == [30., 35.]
    np.testing.assert_allclose([c.scores["optimizer_risk"] for c in pool], [0.3, 0.35])
    assert all(c.spec is None and c.plan.outer_diameter == 3. for c in pool)
    np.testing.assert_array_equal(pool[0].resolved_tulip_center_lps(), pool[0].plan.entry)
    repeated = generator.propose(anatomy, "L4", "L", top_k=1, **options)
    assert [c.to_dict() for c in repeated] == [pool[0].to_dict()]
    assert generator.propose(anatomy, "L4", "L", config=replace(config, lengths_mm=(90.,))) == []
    assert "estimated_pullout_force_n" not in pool[0].scores


def test_generator_keeps_example_risk_separate_from_mechanical_scores():
    from planning import trajectory_optimizer as opt

    model = opt.LassoRiskModel.from_json(Path(opt.__file__).with_name("lasso_model.example.json"))
    config = opt.OptimizeConfig(entry_range_mm=0., angle_range_deg=0., refine_top_k=0,
                                lengths_mm=(35.,), diameters_mm=(3.,))
    generator = TrajectoryOptimizerGenerator()
    anatomy = _prepared_phantom()
    candidate, = generator.propose(anatomy, "L4", "L", config=config, risk_model=model)
    expected = opt.optimize_trajectory(anatomy, candidate.plan, model, config)
    assert expected.is_placeholder
    assert candidate.scores["placeholder_risk"] == expected.empirical.risk
    assert "mechanical_score" not in candidate.scores and "optimizer_risk" not in candidate.scores
    with TestCase().assertRaisesRegex(ValueError, "prepare_anatomy"):
        generator.propose(anatomy.pedicles, "L4", "L", config=config, risk_model=model)


def test_generator_refuses_nonconverged_or_unavailable_geometry():
    anatomy = _prepared_phantom()
    generator = TrajectoryOptimizerGenerator()
    # Even if the previous iterate retained a plausible axis and entry, refuse it.
    sides = {k: replace(s, status="axis_not_converged") if s.side_lps == "left" else s
             for k, s in anatomy.pedicles.sides.items()}
    partial = replace(anatomy.pedicles, status="partial", sides=sides)
    for data in (partial, replace(anatomy, pedicles=partial), replace(anatomy, phi_canal=None)):
        assert generator.propose(data, "L4", "L") == []
    assert generator.propose(replace(anatomy, pedicles=partial), "L4", "R", top_k=1)


def test_generator_validates_slot_and_top_k():
    generator = TrajectoryOptimizerGenerator()
    for level, side, count in (("", "L", 1), ("L4", "X", 1), ("L4", "L", 0),
                               ("L4", "L", True), ("L4", "L", 2.5)):
        with TestCase().assertRaises(ValueError):
            generator.propose(None, level, side, count)


def test_generator_import_in_fresh_process_has_no_ui_or_rendering():
    probe = """
import sys
from planning.providers import TrajectoryGenerator, TrajectoryOptimizerGenerator
assert isinstance(TrajectoryOptimizerGenerator(), TrajectoryGenerator)
blocked = {"PyQt5", "pyvista", "pyvistaqt", "vtk", "vtkmodules", "scipy", "matplotlib"}
loaded = blocked.intersection(name.partition(".")[0] for name in sys.modules)
assert not loaded, sorted(loaded)
"""
    result = subprocess.run([sys.executable, "-B", "-c", probe],
                            cwd=Path(__file__).resolve().parents[1],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
