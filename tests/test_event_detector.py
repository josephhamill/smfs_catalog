# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
The event detector finds the events and ruptures its settings ask for, and the
settings keep their default values.

What is checked:
(a) The detector settings' defaults: the d1 threshold detector, outer
    threshold 0.2, no separate inner threshold, prominence 0.1, minimum peak
    distance 25 points.
(b) The outer-event search finds the event inside the samples searched, finds
    nothing when the event starts outside them, and cuts a range that runs
    past the curve to the curve.
(c) An inner threshold splits the event at an inner rupture; without one, the
    outer threshold is used.
(d) The find-peaks detector is used when chosen, and its minimum peak distance
    keeps only the stronger of two close peaks.
(e) Outer events handed in are used instead of searching again, with the same
    result.

`sigs` is anything with .d1 .low .piezo; `band` is (lo, hi), the samples searched.
"""
from types import SimpleNamespace

import numpy as np

from smfs_catalog import roi_events
from smfs_catalog.roi_events import build_curve_events, find_outer_events

DEFAULTS = {"detector": "d1_threshold", "outer_threshold": 0.2,
            "inner_threshold": None, "prominence": 0.1, "distance_pts": 25}


def _sigs():
    piezo = np.arange(120, dtype=float)
    d1 = np.zeros(120, dtype=float)
    low = np.zeros(120, dtype=float)
    # One event: onset boundary at 39, loaded 40..90, inner rupture at 60,
    # terminal rupture at 90.
    low[40:91] = -1.0
    d1[60:62] = 0.35
    d1[90:93] = 0.8
    return SimpleNamespace(d1=d1, low=low, piezo=piezo)


def _peak_sigs():
    """Same event, but each rupture is a true local peak inside its window
    (find_peaks does not report a flat plateau touching the window edge)."""
    sigs = _sigs()
    sigs.d1[:] = 0.0
    sigs.d1[59:62] = [0.25, 0.35, 0.25]
    sigs.d1[89:92] = [0.4, 0.8, 0.4]
    return sigs


def _settings(**kw):
    base = dict(onset_thr=-0.2, outer_threshold=0.5)
    base.update(kw)
    return roi_events.DetectorSettings(**base)


# -- the settings' default values ----------------------------------------------

def test_detector_settings_have_these_defaults():
    settings = roi_events.DetectorSettings(-0.2)
    assert {name: getattr(settings, name) for name in DEFAULTS} == DEFAULTS


# -- what the detector finds --------------------------------------------------

def test_find_outer_events_takes_sigs_and_band():
    boundaries = find_outer_events(_sigs(), (10, 110), -0.2, 0.5)
    assert [(b.onset_idx, b.terminal_idx) for b in boundaries] == [(39, 90)]


def test_find_outer_events_band_limits_the_search():
    # The event's onset (39) lies outside a band starting at 50: no return, so no event.
    assert find_outer_events(_sigs(), (50, 110), -0.2, 0.5) == []


def test_find_outer_events_clamps_band_to_the_signal():
    boundaries = find_outer_events(_sigs(), (-5, 10_000), -0.2, 0.5)
    assert [(b.onset_idx, b.terminal_idx) for b in boundaries] == [(39, 90)]


def test_build_curve_events_inner_threshold_splits_the_event():
    events = build_curve_events(_sigs(), (10, 110), _settings(inner_threshold=0.2))
    assert events.n_rois == 1
    assert [r.idx for r in events.rois[0].ruptures] == [60, 90]
    assert events.detector == "d1_threshold"


def test_build_curve_events_inner_defaults_to_outer():
    events = build_curve_events(_sigs(), (10, 110), _settings())
    assert [r.idx for r in events.rois[0].ruptures] == [90]


def test_build_curve_events_find_peaks_detector_is_honoured():
    events = build_curve_events(
        _peak_sigs(), (10, 110),
        _settings(detector="find_peaks", inner_threshold=0.2,
                  prominence=0.1, distance_pts=5))
    assert events.detector == "find_peaks"
    assert [r.idx for r in events.rois[0].ruptures] == [60, 90]


def test_build_curve_events_distance_pts_reaches_find_peaks():
    # Peaks at about 60 and 90 are 30 apart: a 40-point minimum distance
    # keeps only the stronger one.
    events = build_curve_events(
        _peak_sigs(), (10, 110),
        _settings(detector="find_peaks", inner_threshold=0.2,
                  prominence=0.1, distance_pts=40))
    assert [r.idx for r in events.rois[0].ruptures] == [90]


def test_build_curve_events_uses_given_outer_events_instead_of_searching():
    sigs = _sigs()
    assert build_curve_events(sigs, (10, 110), _settings(), outer_events=[]).n_rois == 0
    found = find_outer_events(sigs, (10, 110), -0.2, 0.5)
    again = build_curve_events(sigs, (10, 110), _settings(), outer_events=found)
    searched = build_curve_events(sigs, (10, 110), _settings())
    assert roi_events.events_to_payload(again) == roi_events.events_to_payload(searched)
