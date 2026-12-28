# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
Noise that crosses the onset threshold inside a dip could end the onset search
too early, or a hysteresis of 0 could move an onset from where it was.

What is checked:
(a) A dip that rises into the hysteresis band above the threshold and falls
    back below the threshold does not end the search; the onset is the
    threshold crossing of the final climb. Without hysteresis the same signal
    gives the early stop.
(b) On a slow climb through the hysteresis band, the onset is the crossing of
    the threshold, not of the top of the band, and its piezo value is the
    piezo value at that index.
(c) A level still inside the hysteresis band when the search reaches the mask
    gives no onset; without hysteresis the same signal gives the first
    threshold crossing.
(d) A hysteresis of 0 gives exactly the onsets the search gave before
    hysteresis existed, on 2 000 random signals, including ranges that lie
    outside the curve.
(e) The hysteresis is an analysis parameter: 0 by default, never below 0, and
    otherwise kept as set, whatever the onset threshold: the band's top may go
    above 0 nm, and changing the threshold leaves the hysteresis alone.
(f) The hysteresis reaches the stage parameters (and so the cache key of the
    ROI stage) and the event parameters; the detector settings default to 0.
(g) The event search and the event builder use the hysteresis and find the
    onset farther left on a signal with a noise crossing.
(h) The pipeline's event builder uses the hysteresis of the event parameters.
(i) The ROI stage hands the hysteresis of its parameters to the event search.

`sigs` is anything with .d1 .low .piezo; `band` is (lo, hi), the samples searched.
"""
import dataclasses
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from smfs_catalog import roi_pipeline
from smfs_catalog.analysis_params import AnalysisParams
from smfs_catalog.curve_analysis import _fresh_roi, pipeline_params_from
from smfs_catalog.roi_detection import find_onset
from smfs_catalog.roi_events import (
    DetectorSettings, build_curve_events, find_outer_events,
)
from smfs_catalog.roi_pipeline import event_params_from


def _find_onset_reference(level, piezo, rupture_idx, post_snapoff_mask_idx,
                          threshold_nm):
    """The onset search as it was before hysteresis existed."""
    n = len(level)
    if rupture_idx < 0 or rupture_idx >= n or n != len(piezo):
        return -1, float('nan')

    lo = max(0, post_snapoff_mask_idx)
    state_below = False

    for i in range(rupture_idx, lo - 1, -1):
        v = float(level[i])
        if not state_below:
            if v < threshold_nm:
                state_below = True
        else:
            if v >= threshold_nm:
                return i, float(piezo[i])

    return -1, float('nan')


def _noisy_dip_level():
    level = np.zeros(100)
    level[30:80] = -1.0
    level[60:63] = -0.15      # noise inside the dip, in the hysteresis band
    return level


def _sigs():
    piezo = np.arange(120, dtype=float)
    d1 = np.zeros(120, dtype=float)
    low = np.zeros(120, dtype=float)
    # One event: loaded 40..90, noise crossing at 70..71, terminal rupture
    # at 90.
    low[40:91] = -1.0
    low[70:72] = -0.15
    d1[90:93] = 0.8
    return SimpleNamespace(d1=d1, low=low, piezo=piezo)


# (a)

def test_dip_that_falls_back_below_the_threshold_does_not_end_the_search():
    level, piezo = _noisy_dip_level(), np.arange(100.)
    got = find_onset(level, piezo, 85, 0, -0.2, hysteresis_nm=0.1)
    assert got.onset_idx == 29


def test_without_hysteresis_the_noise_ends_the_search_early():
    level, piezo = _noisy_dip_level(), np.arange(100.)
    got = find_onset(level, piezo, 85, 0, -0.2, hysteresis_nm=0.0)
    assert got.onset_idx == 62


# (b)

def test_slow_climb_gives_the_threshold_crossing_not_the_band_top():
    level, piezo = np.zeros(100), np.arange(100.) * 2.0
    level[26:80] = -1.0
    level[25], level[24], level[23], level[22] = -0.18, -0.15, -0.12, -0.05
    got = find_onset(level, piezo, 85, 0, -0.2, hysteresis_nm=0.1)
    assert got.onset_idx == 25
    assert got.onset_piezo_nm == piezo[25]


# (c)

def test_level_still_in_the_hysteresis_band_at_the_mask_gives_no_onset():
    level, piezo = np.zeros(100), np.arange(100.)
    level[30:80] = -1.0
    level[10:30] = -0.15
    got = find_onset(level, piezo, 85, 10, -0.2, hysteresis_nm=0.1)
    assert got.onset_idx == -1
    assert math.isnan(got.onset_piezo_nm)


def test_same_signal_without_hysteresis_gives_the_first_threshold_crossing():
    level, piezo = np.zeros(100), np.arange(100.)
    level[30:80] = -1.0
    level[10:30] = -0.15
    got = find_onset(level, piezo, 85, 10, -0.2, hysteresis_nm=0.0)
    assert got.onset_idx == 29


# (d)

def test_hysteresis_zero_equals_the_search_before_hysteresis_existed():
    rng = np.random.default_rng(159)
    for _ in range(2000):
        n = int(rng.integers(50, 401))
        noise = float(rng.uniform(0.0, 0.2))
        level = rng.normal(0.0, noise, n)
        for _ in range(int(rng.integers(1, 4))):
            a = int(rng.integers(0, n))
            b = min(n, a + int(rng.integers(3, 80)))
            level[a:b] -= float(rng.uniform(0.05, 1.5))
        piezo = np.arange(n, dtype=float) * float(rng.uniform(0.5, 2.0))
        kind = rng.integers(0, 3)
        if kind == 0:
            thr = -float(rng.uniform(0.01, 0.5))
        elif kind == 1:
            thr = 0.0
        else:
            thr = float(rng.uniform(0.01, 0.3))
        rupture = int(rng.choice([-1, n, n + int(rng.integers(0, 5)),
                                  int(rng.integers(0, n))]))
        mask = int(rng.choice([-int(rng.integers(1, 20)), 0,
                               int(rng.integers(0, n)),
                               n + int(rng.integers(0, 5))]))
        want_idx, want_z = _find_onset_reference(level, piezo, rupture, mask, thr)
        got = find_onset(level, piezo, rupture, mask, thr, hysteresis_nm=0.0)
        assert got.onset_idx == want_idx
        if math.isnan(want_z):
            assert math.isnan(got.onset_piezo_nm)
        else:
            assert got.onset_piezo_nm == want_z


# (e)

def test_hysteresis_defaults_to_zero():
    assert AnalysisParams().roi_onset_hysteresis_nm == 0.0


def test_mapping_without_the_key_gives_zero():
    assert AnalysisParams.from_mapping({}).roi_onset_hysteresis_nm == 0.0


def test_negative_hysteresis_is_limited_to_zero():
    p = AnalysisParams.from_mapping({"roi_onset_hysteresis_nm": -0.3})
    assert p.roi_onset_hysteresis_nm == 0.0


def test_hysteresis_above_the_threshold_magnitude_is_kept():
    p = AnalysisParams.from_mapping(
        {"roi_onset_threshold_nm": -0.2, "roi_onset_hysteresis_nm": 0.5})
    assert p.roi_onset_hysteresis_nm == pytest.approx(0.5)


def test_hysteresis_below_the_threshold_magnitude_is_kept():
    p = AnalysisParams.from_mapping(
        {"roi_onset_threshold_nm": -0.2, "roi_onset_hysteresis_nm": 0.1})
    assert p.roi_onset_hysteresis_nm == pytest.approx(0.1)


@pytest.mark.parametrize("thr", [0.0, 0.3])
def test_hysteresis_is_kept_when_the_threshold_is_not_negative(thr):
    p = AnalysisParams.from_mapping(
        {"roi_onset_threshold_nm": thr, "roi_onset_hysteresis_nm": 0.1})
    assert p.roi_onset_hysteresis_nm == pytest.approx(0.1)


def test_raising_the_threshold_leaves_the_hysteresis_alone():
    p = AnalysisParams.from_mapping(
        {"roi_onset_threshold_nm": -0.2, "roi_onset_hysteresis_nm": 0.1})
    q = p.with_update("roi_onset_threshold_nm", 0.0)
    assert q.roi_onset_hysteresis_nm == pytest.approx(0.1)


# (f)

def _with_hysteresis(w):
    return AnalysisParams.from_mapping(
        {"roi_onset_threshold_nm": -0.2, "roi_onset_hysteresis_nm": w})


def test_stage_parameters_carry_the_hysteresis():
    pp = pipeline_params_from(_with_hysteresis(0.1))
    assert json.loads(pp.params_roi)["roi_onset_hysteresis_nm"] == pytest.approx(0.1)
    assert pp.roi_onset_hysteresis == pytest.approx(0.1)


def test_the_hysteresis_changes_the_roi_cache_key():
    a = pipeline_params_from(_with_hysteresis(0.0))
    b = pipeline_params_from(_with_hysteresis(0.1))
    assert a.params_roi != b.params_roi


def test_event_parameters_carry_the_hysteresis():
    assert event_params_from(AnalysisParams()).onset_hysteresis == 0.0
    ep = event_params_from(_with_hysteresis(0.1))
    assert ep.onset_hysteresis == pytest.approx(0.1)


def test_detector_settings_default_to_no_hysteresis():
    assert DetectorSettings(-0.2).onset_hysteresis == 0.0


# (g)

def test_find_outer_events_uses_the_hysteresis():
    sigs = _sigs()
    events = find_outer_events(sigs, (10, 110), -0.2, 0.5, onset_hysteresis=0.1)
    assert [e.onset_idx for e in events] == [39]


def test_build_curve_events_uses_the_hysteresis():
    sigs = _sigs()
    wide = build_curve_events(sigs, (10, 110), DetectorSettings(
        onset_thr=-0.2, outer_threshold=0.5, onset_hysteresis=0.1))
    none = build_curve_events(sigs, (10, 110), DetectorSettings(
        onset_thr=-0.2, outer_threshold=0.5, onset_hysteresis=0.0))
    assert wide.rois[0].onset_idx == 39
    assert none.rois[0].onset_idx == 71


# (h)

def test_pipeline_event_builder_uses_the_event_parameters_hysteresis():
    sigs = _sigs()
    base = dataclasses.replace(
        event_params_from(AnalysisParams()),
        d1_threshold=0.5, inner_threshold=0.5)
    wide = dataclasses.replace(base, onset_hysteresis=0.1)
    none = dataclasses.replace(base, onset_hysteresis=0.0)
    assert roi_pipeline._built_events(
        sigs, (10, 110), wide, None).rois[0].onset_idx == 39
    assert roi_pipeline._built_events(
        sigs, (10, 110), none, None).rois[0].onset_idx == 71


# (i)

def test_roi_stage_hands_the_hysteresis_to_the_event_search(monkeypatch):
    seen = []

    def rec(sigs, band, onset_thr, outer_threshold, onset_hysteresis=0.0):
        seen.append(onset_hysteresis)
        return []

    monkeypatch.setattr("smfs_catalog.roi_events.find_outer_events", rec)
    curve = SimpleNamespace(piezo_retr=np.linspace(0., 500., 500))
    dc = SimpleNamespace(low_retr=np.zeros(500))
    p = pipeline_params_from(
        AnalysisParams.from_mapping({"roi_onset_hysteresis_nm": 0.1}))
    _fresh_roi(curve, p, 0.0, 10, dc)
    assert seen == [pytest.approx(0.1)]
