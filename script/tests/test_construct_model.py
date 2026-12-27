from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest import TestCase

import numpy as np

from implant_lib import ScrewSpec
from planning.anatomy.safety import SafetyFeedback
from planning.construct import ConstructPlan, OsteotomySpec, RodPlan, ScrewCandidate
from planning.plan import Plan


def _screw(level="L4", side="L"):
    entry = [12 if side == "L" else -12, 20, 30 if level == "L4" else 0]
    plan = Plan(entry, [0, -2, 0], 40, 6, 4, level=level, side=side)
    spec = ScrewSpec(6, 4, 40, 2.5, 8, tulip_offset_mm=-5)
    return ScrewCandidate(level, side, plan, spec)


def _rod(side="L"):
    x = 12 if side == "L" else -12
    return RodPlan(side, ["L4", "L5"], np.array([[x, 25, 30], [x, 25, 0]], dtype=float))


def test_bilateral_construct_exports_detached_json():
    screws = [_screw(level, side) for side in ("L", "R") for level in ("L4", "L5")]
    screws[0].safety = SafetyFeedback("red", "E", np.nan, None, 2.0,
                                      violations=["wall"], missing=["facet"])
    screws[0].scores["fill_ratio"] = np.float32(0.75)
    rods = [_rod("L"), _rod("R")]
    rods[0].tulip_offsets_mm["L4"] = np.float64(0.25)
    cut = OsteotomySpec("L4", "PSO", 15.0, np.array([0, 12, 30]))
    construct = ConstructPlan(
        "PHANTOM", screws, rods, [cut], metrics={"score": np.float32(0.5)},
        metadata={"version": np.int64(1), "flags": [np.bool_(True)], "basis": np.eye(3)},
    )
    construct.validate()
    data = construct.to_dict()
    assert json.loads(json.dumps(data, allow_nan=False)) == data
    assert data["screws"] == [screw.to_dict() for screw in screws]
    assert data["rods"] == [rod.to_dict() for rod in rods]
    assert data["osteotomies"] == [cut.to_dict()]
    assert data["rods"][0]["control_points_lps"] == [[12, 25, 30], [12, 25, 0]]
    assert data["metadata"]["basis"] == np.eye(3).tolist()
    first = data["screws"][0]
    assert first["plan"]["axis"] == [0, -1, 0]
    assert first["spec"]["tulip_offset_mm"] == -5
    assert first["scores"] == {"fill_ratio": 0.75}
    assert first["safety"]["max_breach_mm"] is None
    assert first["safety"]["missing"] == ["facet"]
    assert first["safety"]["violations"] == ["wall"]
    first["safety"]["missing"].clear()
    assert screws[0].safety.missing == ["facet"]


def test_tulip_uses_signed_axis_offset_or_explicit_center():
    screw = _screw()
    np.testing.assert_allclose(screw.resolved_tulip_center_lps(), [12, 25, 30])
    assert screw.tulip_center_lps is None
    assert replace(screw, spec=None).resolved_tulip_center_lps() is None
    explicit = replace(screw, tulip_center_lps=np.array([13, 24, 31]))
    np.testing.assert_array_equal(explicit.resolved_tulip_center_lps(), [13, 24, 31])
    assert explicit.to_dict()["tulip_center_lps"] == [13, 24, 31]


def test_construct_rejects_duplicate_screw_on_same_side():
    with TestCase().assertRaisesRegex(ValueError, "duplicate.*L4 L"):
        ConstructPlan("PHANTOM", [_screw(), _screw()]).validate()


def test_construct_rejects_unknown_or_opposite_side_rod_level():
    for screws in ([_screw()], [_screw(), _screw("L5", "R")]):
        with TestCase().assertRaisesRegex(ValueError, "missing.*L5 L"):
            ConstructPlan("PHANTOM", screws, [_rod()]).validate()


def test_candidate_and_rod_reject_bad_labels_and_conflicting_pose():
    for item in (_screw(side="left"), _rod("X"), _screw(level=" "),
                 replace(_screw(), side="R"), replace(_screw(), level="L5")):
        with TestCase().assertRaises(ValueError):
            item.validate()
    ScrewCandidate("L4", "L", Plan([0, 0, 0], [0, 1, 0], 40, 6)).validate()


def test_construct_validates_nested_screw_spec():
    screw = _screw()
    screw.spec.pitch_mm = 0
    with TestCase().assertRaisesRegex(ValueError, "pitch_mm"):
        ConstructPlan("PHANTOM", [screw]).validate()


def test_osteotomy_contract_rejects_unknown_kind_and_nonfinite_angle():
    for kind in ("PSO", "SPO", "VCR", "NONE"):
        OsteotomySpec("L4", kind).validate()
    for cut in (OsteotomySpec("L4", "OTHER"), OsteotomySpec("L4", "SPO", np.inf)):
        with TestCase().assertRaises(ValueError):
            ConstructPlan("PHANTOM", [_screw()], osteotomies=[cut]).validate()


def test_nonfinite_coordinates_rejected_before_export():
    bad_entry = _screw()
    bad_entry.plan.entry[2] = np.nan
    bad_axis = _screw()
    bad_axis.plan.axis[0] = np.inf
    bad_rod = _rod()
    bad_rod.control_points_lps[1, 1] = -np.inf
    bad_point = np.array([0, 0, np.nan])
    for item in (bad_entry, bad_axis, bad_rod, replace(_screw(), tulip_center_lps=bad_point),
                 OsteotomySpec("L4", "PSO", apex_lps=bad_point)):
        with TestCase().assertRaisesRegex(ValueError, "finite"):
            item.to_dict()


def test_rod_rejects_invalid_control_polygon_and_diameter():
    for shape in ((3,), (1, 3), (2, 2), (2, 3, 1)):
        with TestCase().assertRaisesRegex(ValueError, "control_points_lps"):
            replace(_rod(), control_points_lps=np.zeros(shape)).validate()
    for diameter in (0, -1, np.nan):
        with TestCase().assertRaisesRegex(ValueError, "diameter_mm"):
            replace(_rod(), diameter_mm=diameter).validate()


def test_construct_import_is_headless_in_fresh_interpreter():
    probe = """
import sys
import planning.construct
blocked = {"PyQt5", "pyvista", "pyvistaqt", "vtk", "vtkmodules", "SimpleITK", "scipy", "matplotlib"}
loaded = blocked.intersection(name.partition(".")[0] for name in sys.modules)
assert not loaded, sorted(loaded)
"""
    result = subprocess.run([sys.executable, "-B", "-c", probe],
                            cwd=Path(__file__).resolve().parents[1],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
