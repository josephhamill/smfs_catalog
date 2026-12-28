# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
The hysteresis band could be hidden, drawn at the wrong place, allowed to reach
above 0 nm, saved under the wrong person, or ignored by the computation.

These tests open the ROI window on a temporary catalog and change the
hysteresis and the onset threshold through the box, through the line, and
through the queue owner.

What is checked:
(a) the "Onset hysteresis:" box sits right after the "Onset threshold:" box, shows
    the profile's width, has minimum 0, maximum equal to minus the threshold,
    3 decimals and a tooltip;
(b) a committed width reaches the owner's profile and the parameter set in
    force;
(c) the box's maximum follows the threshold: raising the threshold toward 0
    lowers the width to the new limit and saves both values; a threshold at
    or above 0 gives maximum 0, width 0 and a hidden band; lowering the
    threshold leaves the width; the same through a drag of the line;
(d) the band spans the threshold to the threshold plus the width, is hidden at
    width 0, has the onset colour, cannot be moved, and follows the line while
    it is dragged, before any commit, its top stopping at 0 nm;
(e) loading a profile, or a change of queue owner, shows that owner's own
    width, box maximum and band, moves the threshold line with the band even
    when no redraw follows, and a new owner's profile is seeded with the
    width;
(f) the computation's parameter set carries the width, limited by the
    window's own threshold, so its band never reaches above 0 nm.
"""
import json
import math
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest                                                   # noqa: E402
import pyqtgraph as pg                                          # noqa: E402

import tmpdirs                                                  # noqa: E402

from PyQt6.QtWidgets import QApplication, QLabel               # noqa: E402
app = QApplication.instance() or QApplication(sys.argv)

from smfs_catalog import db as _db                              # noqa: E402
from smfs_catalog import display_roi                            # noqa: E402
from smfs_catalog import style                                  # noqa: E402
from smfs_catalog.display_roi import ROIWindow                  # noqa: E402
from smfs_catalog.widgets import LabeledControl                 # noqa: E402

KEY = "roi_onset_hysteresis_nm"
THR = "roi_onset_threshold_nm"


class Env:
    """A temporary catalog with one file per person and a window on it."""

    def __init__(self, profiles):
        tmp = tmpdirs.mkdtemp(prefix="roi_onset_hysteresis_")
        self.db = os.path.join(tmp, "test.sqlite")
        _db.initialise(self.db)
        self.files = {}
        conn = _db.get_connection(self.db)
        with conn:
            for who in list(profiles) + ["newbie"]:
                path = _db.normalize_path(f"/tank/testdata/{who}/Image0001.ibw")
                self.files[who] = path
                conn.execute(
                    "INSERT INTO files (path, filename, first_seen, last_seen,"
                    " experimentalist) VALUES (?, ?, datetime('now'),"
                    " datetime('now'), ?)",
                    (path, os.path.basename(path), who))
        conn.close()
        for who, prof in profiles.items():
            _db.set_experimentalist_profile(who, json.dumps(prof), self.db)
        self.first = next(iter(profiles))
        self.use(self.first)
        self.win = ROIWindow(self.db)
        self.win._sync_profile_owner(None)

    def use(self, who):
        _db.clear_analysis_queue(self.db)
        _db.enqueue_files([_db.get_file_id(self.files[who], self.db)], self.db)

    def switch(self, who):
        self.use(who)
        self.win._sync_profile_owner(None)

    def profile(self, who):
        return _db.get_experimentalist_profile(who, self.db)

    def in_force(self, key):
        return getattr(_db.load_analysis_params(self.db), key)

    def type_hysteresis(self, value):
        self.win._spin_onset_hysteresis.setValue(value)
        self.win._commit_onset_hysteresis()

    def type_threshold(self, value):
        self.win._spin_onset.setValue(value)
        self.win._commit_onset()

    def drag_line(self, value):
        self.win._thresh_line_onset.setValue(value)
        self.win._on_onset_line_moved()


@pytest.fixture
def env():
    return Env({"adam": {THR: -0.4, KEY: 0.15},
                "amy": {THR: -0.2, KEY: 0.05}})


def approx(x):
    return pytest.approx(x, abs=1e-9)


def region(env):
    return env.win._hysteresis_band.getRegion()


def band_colour(env):
    c = env.win._hysteresis_band.brush.color()
    return (c.red(), c.green(), c.blue(), c.alpha())


# (a) the box -----------------------------------------------------------------

def test_box_follows_threshold_box_under_its_caption(env):
    win = env.win
    flow = win._spin_onset.parentWidget().parentWidget().layout()
    widgets = [flow.itemAt(i).widget() for i in range(flow.count())]
    onset = win._spin_onset.parentWidget()
    i = widgets.index(onset)
    nxt = widgets[i + 1]
    assert isinstance(nxt, LabeledControl)
    assert win._spin_onset_hysteresis.parentWidget() is nxt
    captions = [lab.text() for lab in nxt.findChildren(QLabel)]
    assert captions == ["Onset hysteresis:"]


def test_box_shows_profile_width_and_limits(env):
    box = env.win._spin_onset_hysteresis
    assert box.value() == approx(0.15)
    assert env.win._onset_hysteresis_nm == approx(0.15)
    assert box.minimum() == 0.0
    assert box.maximum() == approx(0.4)
    assert box.decimals() == 3
    assert box.toolTip().strip() != ""


def test_default_width_is_zero_for_a_profile_without_it():
    e = Env({"adam": {THR: -0.3}})
    assert e.win._onset_hysteresis_nm == 0.0
    assert e.win._spin_onset_hysteresis.value() == 0.0
    assert e.win._spin_onset_hysteresis.maximum() == approx(0.3)


# (b) committing a width -------------------------------------------------------

def test_committed_width_reaches_profile_and_parameter_set(env):
    env.type_hysteresis(0.25)
    assert env.win._onset_hysteresis_nm == approx(0.25)
    assert env.profile("adam")[KEY] == approx(0.25)
    assert env.in_force(KEY) == approx(0.25)
    assert env.profile("amy")[KEY] == approx(0.05)


def test_committed_width_above_the_limit_is_limited(env):
    env.win._spin_onset_hysteresis.setValue(0.4)
    env.win._onset_threshold_nm = -0.1   # the box's own limit is stale here
    env.win._commit_onset_hysteresis()
    assert env.win._onset_hysteresis_nm == approx(0.1)
    assert env.profile("adam")[KEY] == approx(0.1)


# (c) the maximum follows the threshold ---------------------------------------

def test_raising_threshold_lowers_width_and_saves_both(env):
    env.type_threshold(-0.1)
    win = env.win
    assert win._spin_onset_hysteresis.maximum() == approx(0.1)
    assert win._onset_hysteresis_nm == approx(0.1)
    assert win._spin_onset_hysteresis.value() == approx(0.1)
    p = env.profile("adam")
    assert p[THR] == approx(-0.1)
    assert p[KEY] == approx(0.1)
    assert env.in_force(KEY) == approx(0.1)


def test_threshold_at_or_above_zero_gives_zero_width_and_hidden_band(env):
    for value in (0.0, 0.2):
        e = Env({"adam": {THR: -0.4, KEY: 0.15}})
        e.type_threshold(value)
        win = e.win
        assert win._spin_onset_hysteresis.maximum() == 0.0
        assert win._spin_onset_hysteresis.value() == 0.0
        assert win._onset_hysteresis_nm == 0.0
        assert e.profile("adam")[KEY] == 0.0
        assert not win._hysteresis_band.isVisible()


def test_lowering_threshold_raises_maximum_and_keeps_width(env):
    env.type_threshold(-0.9)
    win = env.win
    assert win._spin_onset_hysteresis.maximum() == approx(0.9)
    assert win._onset_hysteresis_nm == approx(0.15)
    assert win._spin_onset_hysteresis.value() == approx(0.15)
    assert env.profile("adam")[KEY] == approx(0.15)


def test_drag_to_higher_threshold_lowers_width(env):
    env.drag_line(-0.05)
    win = env.win
    assert win._onset_threshold_nm == approx(-0.05)
    assert win._spin_onset_hysteresis.maximum() == approx(0.05)
    assert win._onset_hysteresis_nm == approx(0.05)
    assert win._spin_onset_hysteresis.value() == approx(0.05)
    p = env.profile("adam")
    assert p[THR] == approx(-0.05)
    assert p[KEY] == approx(0.05)


def test_drag_to_lower_threshold_keeps_width(env):
    env.drag_line(-0.8)
    win = env.win
    assert win._spin_onset_hysteresis.maximum() == approx(0.8)
    assert win._onset_hysteresis_nm == approx(0.15)
    assert env.profile("adam")[KEY] == approx(0.15)


# (d) the band -----------------------------------------------------------------

def test_band_spans_threshold_to_threshold_plus_width(env):
    lo, hi = region(env)
    assert lo == approx(-0.4)
    assert hi == approx(-0.25)
    assert env.win._hysteresis_band.isVisible()


def test_band_follows_a_committed_width(env):
    env.type_hysteresis(0.3)
    lo, hi = region(env)
    assert (lo, hi) == (approx(-0.4), approx(-0.1))


def test_band_hidden_at_width_zero(env):
    env.type_hysteresis(0.0)
    assert not env.win._hysteresis_band.isVisible()
    env.type_hysteresis(0.1)
    assert env.win._hysteresis_band.isVisible()


def test_band_is_horizontal_unmovable_and_in_the_raw_plot(env):
    band = env.win._hysteresis_band
    assert isinstance(band, pg.LinearRegionItem)
    assert band.orientation == "horizontal"
    assert not band.movable
    assert band.scene() is env.win._raw_plot.scene()
    assert band in env.win._raw_plot.items


def test_band_has_the_onset_colour(env):
    assert band_colour(env) == style.rgba(style.LM_ONSET, style.A_FILL_HUE)


def test_band_follows_line_during_drag_without_saving(env):
    before = env.profile("adam")
    env.win._thresh_line_onset.setValue(-0.3)
    lo, hi = region(env)
    assert (lo, hi) == (approx(-0.3), approx(-0.15))
    assert env.profile("adam") == before
    assert env.in_force(THR) == approx(-0.4)


def test_band_top_stops_at_zero_near_the_top(env):
    env.win._thresh_line_onset.setValue(-0.05)
    lo, hi = region(env)
    assert lo == approx(-0.05)
    assert hi == approx(0.0)
    assert hi <= 1e-12


def test_band_hidden_when_line_dragged_above_zero(env):
    env.win._thresh_line_onset.setValue(0.1)
    assert not env.win._hysteresis_band.isVisible()
    env.win._thresh_line_onset.setValue(-0.3)
    assert env.win._hysteresis_band.isVisible()


def test_sync_hysteresis_band_takes_a_threshold(env):
    env.win._sync_hysteresis_band(-0.2)
    lo, hi = region(env)
    assert (lo, hi) == (approx(-0.2), approx(-0.05))
    env.win._sync_hysteresis_band()
    lo, hi = region(env)
    assert (lo, hi) == (approx(-0.4), approx(-0.25))


# (e) profiles and owners ------------------------------------------------------

def test_apply_profile_loads_width_maximum_and_band(env):
    win = env.win
    win._apply_profile({THR: -0.6, KEY: 0.35})
    assert win._onset_hysteresis_nm == approx(0.35)
    assert win._spin_onset_hysteresis.value() == approx(0.35)
    assert win._spin_onset_hysteresis.maximum() == approx(0.6)
    lo, hi = region(env)
    assert (lo, hi) == (approx(-0.6), approx(-0.25))


def test_apply_profile_moves_the_line_with_the_band(env):
    # No redraw follows here, as when the next curve fails to load.
    env.win._apply_profile({THR: -0.6, KEY: 0.35})
    assert env.win._thresh_line_onset.value() == approx(-0.6)
    assert region(env)[0] == approx(env.win._thresh_line_onset.value())


def test_apply_profile_limits_width_by_its_own_threshold(env):
    env.win._apply_profile({THR: -0.1, KEY: 0.35})
    assert env.win._spin_onset_hysteresis.maximum() == approx(0.1)
    lo, hi = region(env)
    assert lo == approx(-0.1)
    assert hi <= 1e-12


def test_each_owner_shows_their_own_width_maximum_and_band(env):
    win = env.win
    env.switch("amy")
    assert win._onset_hysteresis_nm == approx(0.05)
    assert win._spin_onset_hysteresis.value() == approx(0.05)
    assert win._spin_onset_hysteresis.maximum() == approx(0.2)
    lo, hi = region(env)
    assert (lo, hi) == (approx(-0.2), approx(-0.15))
    env.switch("adam")
    assert win._onset_hysteresis_nm == approx(0.15)
    assert win._spin_onset_hysteresis.value() == approx(0.15)
    assert win._spin_onset_hysteresis.maximum() == approx(0.4)
    lo, hi = region(env)
    assert (lo, hi) == (approx(-0.4), approx(-0.25))


def test_changing_one_owner_leaves_the_other(env):
    env.type_hysteresis(0.3)
    env.switch("amy")
    env.type_hysteresis(0.1)
    assert env.profile("adam")[KEY] == approx(0.3)
    assert env.profile("amy")[KEY] == approx(0.1)


def test_new_owner_profile_is_seeded_with_the_width(env):
    env.switch("newbie")
    p = env.profile("newbie")
    assert p is not None and KEY in p
    assert p[KEY] == approx(env.win._onset_hysteresis_nm)
    assert p[KEY] == 0.0


def test_save_user_profile_writes_the_width(env):
    env.win._onset_hysteresis_nm = 0.2
    env.win._save_user_profile()
    assert env.profile("adam")[KEY] == approx(0.2)


# (f) the computation ----------------------------------------------------------

class _Stop(Exception):
    pass


def _recorded_hysteresis(env, monkeypatch, thr, width):
    seen = []

    def recorder(committed, *args, **kwargs):
        seen.append(committed)
        raise _Stop

    monkeypatch.setattr(display_roi, "event_params_from", recorder)
    env.win._onset_threshold_nm = thr
    env.win._onset_hysteresis_nm = width
    env.win._recompute_and_draw(object())
    assert len(seen) == 1
    return seen[0]


def test_computation_width_is_limited_by_the_threshold(env, monkeypatch):
    c = _recorded_hysteresis(env, monkeypatch, -0.1, 0.3)
    assert c.roi_onset_hysteresis_nm == approx(0.1)
    assert c.roi_onset_threshold_nm == approx(-0.1)


def test_computation_carries_a_width_inside_the_limit(env, monkeypatch):
    c = _recorded_hysteresis(env, monkeypatch, -0.1, 0.05)
    assert c.roi_onset_hysteresis_nm == approx(0.05)
    assert c.roi_onset_threshold_nm == approx(-0.1)


def test_computation_width_is_zero_for_a_threshold_above_zero(env, monkeypatch):
    c = _recorded_hysteresis(env, monkeypatch, 0.2, 0.3)
    assert c.roi_onset_hysteresis_nm == 0.0
