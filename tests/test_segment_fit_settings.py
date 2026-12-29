# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
The segment fit's settings keep their default values and reach the fit, the
key under which a curve's events are stored keeps its fields, and a segment
with too little positive extension is refused.

What is checked:
(a) The defaults of the seven fit settings: the chain model, the rupture
    algorithm and the algorithms' own settings.
(b) The settings chosen are the ones the fit receives.
(c) The fields of the parameters that key a curve's stored events; adding or
    removing one changes every key, so every curve's events are computed
    again.
(d) The fit's starting guesses (l_p 2 nm, l_c 120 nm) and the loading-ramp
    fraction (0.5) keep their values.
(e) A segment with fewer than 5 points of positive extension is not fitted but
    keeps its rupture force, and the next segment still finds its isoforce
    crossing against that force.
"""
import dataclasses
from types import SimpleNamespace

import numpy as np

from smfs_catalog import roi_events
from smfs_catalog.roi_events import CurveEvents, ROI, Rupture, Segment, fit_segments

# The seven fit fields, with the defaults fit_segments uses.
FIT_FIELDS = {
    "chain_model": "wlc",
    "rupture_algorithm": "low_pass_max",
    "walk_back_fit_widths": 3,
    "walk_back_noise_multiple": 5.0,
    "muggeo_fit_window_multiplier": 3,
    "muggeo_tolerance": 1e-3,
    "muggeo_restarts": True,
}
# The pinned keys of dataclasses.asdict(EventParams) (the event-map cache key).
EVENT_PARAMS_KEYS = {
    "analysis_revision", "anchor_nm", "cutoff_hz", "trim_pts", "var_window_ms",
    "thresh_retr", "window_pts", "d1_threshold", "inner_threshold", "post_mask_nm",
    "onset_thr", "onset_hysteresis", "detector", "prominence", "distance_pts", "chain_model",
    "rupture_algorithm", "walk_back_fit_widths", "walk_back_noise_multiple",
    "muggeo_fit_window_multiplier", "muggeo_tolerance", "muggeo_restarts",
    "invols_offset_pts", "invols_window_pts",
}


# ── what the fit is given, and its default values ────────────────────────────

def test_fit_settings_keep_their_default_values():
    settings = roi_events.FitSettings()
    assert {name: getattr(settings, name) for name in FIT_FIELDS} == FIT_FIELDS


def test_event_params_fit_settings_matches_its_fields():
    from smfs_catalog.analysis_params import AnalysisParams
    from smfs_catalog.roi_pipeline import event_params_from
    ep = dataclasses.replace(
        event_params_from(AnalysisParams()), rupture_algorithm="muggeo_segmented",
        walk_back_fit_widths=7, walk_back_noise_multiple=2.5,
        muggeo_fit_window_multiplier=4, muggeo_tolerance=1e-2, muggeo_restarts=False)
    fs = ep.fit_settings()
    assert isinstance(fs, roi_events.FitSettings)
    assert dataclasses.asdict(fs) == {f: getattr(ep, f) for f in FIT_FIELDS}
    assert fs.rupture_algorithm == "muggeo_segmented" and fs.muggeo_restarts is False
    assert fs.walk_back_fit_widths == 7 and fs.muggeo_fit_window_multiplier == 4


def test_asdict_event_params_keys_are_unchanged():
    from smfs_catalog.analysis_params import AnalysisParams
    from smfs_catalog.roi_pipeline import event_params_from
    assert set(dataclasses.asdict(event_params_from(AnalysisParams()))) == EVENT_PARAMS_KEYS


def test_guess_and_ramp_values_are_module_constants_that_keep_their_values():
    # The names are the coder's to choose (any case); the values are not.
    lowered = {n.lower(): v for n, v in vars(roi_events).items()}
    assert lowered.get("guess_l_p") == 2.0
    assert lowered.get("guess_l_c") == 120.0
    assert roi_events.RAMP_SLOPE_FORCE_FRAC == 0.5


# ── the fewer-than-5-points guard (pinned behaviour) ─────────────────────────

N = 60


def _guard_case():
    """Two segments.  Segment 1 climbs to a force peak but sits at NEGATIVE
    extension (piezo = defl - 1), so fewer than 5 points have positive
    extension.  Segment 2 is a normal ramp that climbs past segment 1's force."""
    defl = np.zeros(N)
    defl[0:21] = np.linspace(0.0, 10.0, 21)      # segment 1 ramp, peak 10 at idx 20
    defl[25:46] = np.linspace(0.0, 14.0, 21)     # segment 2 ramp, peak 14 at idx 45
    piezo = np.arange(N, dtype=float)
    piezo[0:21] = defl[0:21] - 1.0               # extension = -1 throughout
    piezo[25:46] = defl[25:46] + 5.0 + np.arange(21) * 0.1   # extension > 0
    curve = SimpleNamespace(defl_retr=defl, piezo_retr=piezo,
                            spring_constant=1.0, sample_rate_hz=1000.0)
    ruptures = [Rupture(idx=20, piezo_nm=0.0, d1_height=1.0),
                Rupture(idx=45, piezo_nm=0.0, d1_height=1.0)]
    segments = [Segment(left_idx=0, right_idx=22, left_piezo_nm=0.0, right_piezo_nm=0.0),
                Segment(left_idx=25, right_idx=47, left_piezo_nm=0.0, right_piezo_nm=0.0)]
    events = CurveEvents(detector="test", rois=[ROI(
        onset_idx=0, return_idx=N - 1, onset_piezo_nm=0.0, return_piezo_nm=0.0,
        ruptures=ruptures, segments=segments)])
    return curve, events


def _run_fit(curve, events) -> None:
    """The one place this file calls fit_segments."""
    fit_segments(curve, events, roi_events.SegmentCalibration(
        0.0, 1.0, 0.0, low_retr=curve.defl_retr))


def test_fewer_than_five_positive_points_is_refused_and_the_next_segment_sees_its_force():
    curve, events = _guard_case()
    _run_fit(curve, events)
    seg1, seg2 = events.rois[0].segments
    rup1, rup2 = events.rois[0].ruptures
    assert seg1.fit_status == "no_fit"
    assert seg1.fit_detail == "insufficient positive extension"
    assert seg1.l_p_nm is None and seg1.x_max_nm is None
    # The refused segment still has its rupture force (located before the guard).
    assert rup1.force_pN == 10.0 and rup1.force_idx == 20
    # prev_rup = rup on this guard: segment 2 finds its isoforce crossing against
    # segment 1's force (10 pN).  With prev_rup reset to None this would be None.
    assert seg2.isoforce_x_nm is not None
    assert rup2.force_pN == 14.0
