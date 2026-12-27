from __future__ import annotations

from dataclasses import fields, replace
import math
from unittest import TestCase

from implant_lib import ScrewSpec, VtkPedicleScrewSource
from screwDesigner.screwSource import VtkPedicleScrewSource as LegacySource


_SPEC = ScrewSpec(6.0, 4.0, 45.0, 2.5, 8.0)
_ZERO = (0.0, 0.0, 0.0, 0.0)
_LEGACY = (180.0, -5.0, 7.0, 18.0)


def _transform(source):
    return (source.PedicleRotateX, source.PedicleTranslateX,
            source.PedicleTranslateY, source.PedicleTranslateZ)


def test_spec_accepts_valid_dimensions_and_signed_offset():
    _SPEC.validate()
    assert _SPEC.tulip_offset_mm == 0.0
    replace(_SPEC, inner_diameter_mm=0.0, head_height_mm=0.0, tulip_offset_mm=-1.5).validate()


def test_spec_rejects_nonfinite_fields():
    for field in fields(_SPEC):
        for value in (math.nan, math.inf, -math.inf):
            with TestCase().assertRaises(ValueError):
                replace(_SPEC, **{field.name: value}).validate()


def test_spec_rejects_invalid_dimensions():
    for name, values in (
        ("outer_diameter_mm", (-1.0, 0.0, 4.0)),
        ("inner_diameter_mm", (-1.0, 6.0, 7.0)),
        ("length_mm", (0.0, -1.0)),
        ("pitch_mm", (0.0, -1.0)),
        ("head_height_mm", (-1.0,)),
    ):
        for value in values:
            with TestCase().assertRaises(ValueError):
                replace(_SPEC, **{name: value}).validate()


def test_default_mesh_has_no_zero_area_triangles():
    mesh = VtkPedicleScrewSource().RequestData()
    assert mesh.n_cells > 0 and mesh.is_all_triangles
    areas = mesh.compute_cell_sizes(length=False, volume=False).cell_data["Area"]
    assert (areas == 0.0).sum() == 0


def test_update_length_rebuilds_mesh():
    source = VtkPedicleScrewSource()
    source.update("Length", 45.0)
    assert source.Length == 45.0
    first = source.mesh
    assert first.n_points > 0 and first.n_cells > 0
    source.update("Length", 55.0)
    assert source.mesh is not first
    assert source.mesh.n_points > first.n_points


def test_update_rejects_unknown_names_and_protected_attributes():
    source = VtkPedicleScrewSource()
    for name in ("NotAParam", "mesh", "RequestData", "__class__", None):
        with TestCase().assertRaises(ValueError):
            source.update(name, 1.0)
    assert source.mesh is None
    assert not hasattr(source, "NotAParam")


def test_new_source_defaults_and_legacy_opt_in():
    assert _transform(VtkPedicleScrewSource()) == _ZERO
    assert _transform(VtkPedicleScrewSource(legacy_defaults=False)) == _ZERO
    assert _transform(VtkPedicleScrewSource(legacy_defaults=True)) == _LEGACY


def test_designer_compatibility_defaults_and_mesh():
    source = LegacySource()
    assert isinstance(source, VtkPedicleScrewSource)
    assert _transform(source) == _LEGACY
    assert _transform(LegacySource(legacy_defaults=False)) == _ZERO
    source.Length = 45.0
    mesh = source.RequestData()
    assert mesh is source.mesh and mesh.n_points > 0


def test_from_spec_maps_parameters_without_eager_mesh():
    spec = replace(_SPEC, inner_diameter_mm=1., pitch_mm=1.)
    source = VtkPedicleScrewSource.from_spec(spec, subdivision=20, guide_height=70.)
    assert source.mesh is None and _transform(source) == _ZERO
    assert (source.TopR, source.BottomR, source.Length) == (3., 0.5, 45.)
    assert (source.Subdivision, source.GuideHeight, source.V) == (20, 70., .05)
    assert (source.Ascending, source.Chamfering) == (.2, .2)
    assert source.RequestData().n_points > 0


def test_from_spec_rejects_unsupported_geometry():
    for change in (dict(length_mm=16.), dict(inner_diameter_mm=0.), dict(pitch_mm=0.)):
        with TestCase().assertRaises(ValueError):
            VtkPedicleScrewSource.from_spec(replace(_SPEC, **change))
    for options in (dict(subdivision=2), dict(subdivision=True), dict(subdivision=3.5),
                    dict(guide_height=0.), dict(guide_height=math.nan)):
        with TestCase().assertRaises(ValueError):
            VtkPedicleScrewSource.from_spec(_SPEC, **options)


def test_update_rejects_invalid_values_and_preserves_mesh():
    source = VtkPedicleScrewSource()
    mesh = source.RequestData()
    for key, bad in (("Length", 16.), ("Length", True), ("TopR", 1.), ("BottomR", 0.),
                     ("BottomR", 4.), ("V", 0.), ("D", -1.), ("GuideHeight", 0.),
                     ("Ascending", math.inf), ("Subdivision", 2), ("Subdivision", 3.5),
                     ("PedicleRotateX", math.nan), ("D", "2"), ("V", 1j)):
        before = getattr(source, key)
        with TestCase().assertRaises(ValueError):
            source.update(key, bad)
        assert getattr(source, key) == before and source.mesh is mesh
