"""Stage 1.7.1: stopping at the iteration limit must not certify an axis."""
from unittest.mock import patch
import numpy as np
from planning.anatomy import pedicle
from planning.trajectory import rot_z
from tests import phantoms


def test_search_window_reasons():
    s = np.arange(-4., 5.)
    assert pedicle._isthmus_index(s, s*s, (-1., 1.)) == (None, "insufficient_sections")
    assert pedicle._isthmus_index(s, s+10, (-3., 3.)) == (None, "minimum_at_window_edge")
    assert pedicle._isthmus_index(s, s*s, (-3., 3.))[0] is not None


def test_isthmus_unique_minimum():
    s = np.arange(-3., 4.)
    areas = np.array([9., 1., 4., 2., 8., 9., 10.])
    assert pedicle._isthmus_index(s, areas, (-3., 3.)) == (2, None)


def test_isthmus_tie_prefers_center():
    s = np.arange(-3., 4.)
    for eps, atol in ((0., 1e-9), (1e-10, 1e-9), (0.25, 0.25)):
        areas = np.array([9., 1., 3., 2., 2. + eps, 6., 9.])
        assert pedicle._isthmus_index(s, areas, (-3., 3.), area_atol_mm2=atol) == (3, None)
        assert pedicle._isthmus_index(s, areas, (-3., 3.), prefer_offset_mm=None) == (2, None)


def test_isthmus_equidistant_tie_prefers_first():
    s = np.arange(-4., 5.)
    areas = np.array([9., 1., 1., 6., 7., 6., 1., 1., 9.])
    assert pedicle._isthmus_index(s, areas, (-4., 4.)) == (2, None)


def test_reverse_damping_decays_and_resets():
    mask, _ = phantoms.vertebra_phantom(1.)
    seeds = {name: dict(center=phantoms.ISTHMUS[sign], axis=phantoms.pedicle_direction(sign))
             for name, sign in (("left", 1), ("right", -1))}
    turns = (4, -4, 4, -4, 4, 4, -4)
    weights = (1., .5, .25, .125, .125, 1., .5)
    events = []

    def refit(*args):
        step = events[-1]
        return rot_z(turns[step["iteration"] - 1]) @ step["axis"]

    with patch.object(pedicle, "_axis_from_centroids", side_effect=refit), \
            patch.object(pedicle, "_two_cycle", wraps=pedicle._two_cycle) as history:
        pedicle.localize_pedicles(mask, diagnostic_initial=seeds, trace=events.append, max_iter=len(turns))
    steps = [e for e in events if e["reason"] == "candidate"]
    assert len(steps) == history.call_count == 2 * len(turns)
    for step, call in zip(steps, history.call_args_list):
        i = step["iteration"] - 1
        d = np.array(step["axis"])
        p = seeds[step["side"]]["center"] if i == 0 else call.args[0][-2][0]
        center, axis = call.args[0][-1]
        expected = d + weights[i] * (rot_z(turns[i]) @ d - d)
        np.testing.assert_allclose(axis, expected / np.linalg.norm(expected))
        np.testing.assert_allclose(center, p + weights[i] * (step["center"] - p))


def test_iteration_25_convergence_or_exhaustion():
    # Run the real locator; control only its stop signal for each side.
    mask, ct = phantoms.vertebra_phantom()
    angles = [1.] * 24 + [0.19] + [1., 2.] * 12 + [0.2]
    with patch.object(pedicle, "_angle_deg", side_effect=angles) as measured:
        result = pedicle.localize_pedicles(mask, ct, max_iter=25, tol_deg=0.2)
    assert measured.call_count == 50
    ok, failed = result.sides["+u"], result.sides["-u"]
    assert result.status == "partial"
    assert ok.status == "ok" and ok.iterations == 25 and ok.last_angle_change_deg == 0.19
    assert np.isfinite(ok.width_inscribed_outer) and ok.junction_profile is not None
    assert failed.status == "axis_not_converged" and failed.iterations == 25
    assert failed.last_angle_change_deg == 0.2 and failed.exit_reason == "iteration_limit"
    assert np.isnan(failed.width_inscribed_outer) and failed.junction_profile is None
