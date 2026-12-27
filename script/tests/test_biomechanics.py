from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO

from planning.biomechanics import (
    estimate_long_term_stability,
    estimate_pullout_force,
    estimate_pullout_force_varghese_surrogate,
)


def test_mechanical_estimates_leave_stdout_empty():
    with redirect_stdout(StringIO()) as stdout:
        surrogate = estimate_pullout_force_varghese_surrogate(
            density_kg_m3=160.0, insertion_depth_percent=100.0,
        )
        force = estimate_pullout_force(
            embedded_length_ratio=0.9, embedded_mean_hu=120.0,
            hu_weighted_contact_score=0.6, cortical_support_ratio=0.3,
            safety_distance_score=0.8,
        )
        stability = estimate_long_term_stability(
            pullout_force_index=force["pullout_force_index"], mechanical_score=0.6,
            embedded_length_ratio=0.9, cortical_support_ratio=0.3, safety_distance_score=0.8,
        )

    assert stdout.getvalue() == ""
    assert surrogate["estimated_pullout_force_n"] > 0
    assert force["surrogate_pullout_force_n"] > 0
    assert stability["long_term_stability_score"] > 0
