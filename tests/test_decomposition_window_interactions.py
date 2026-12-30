# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""The decomposition window's controls: moving one changes its analysis
parameter and redraws the curve, and no control caps a value below what its
method can use.

What is checked:
(a) dragging a trim guide line saves the new turnaround trim, redraws the
    curve with fresh landmarks, and announces that the analysis parameters
    changed;
(b) the threshold guide lines stay on screen, and can be moved, when no
    landmark was detected;
(c) the invOLS fit offset, the invOLS fit window and the baseline anchor
    width accept any value from their method's own floor up to the largest
    the box can hold, and the value is saved;
(d) the shaded invOLS region on the Low plot covers the samples the invOLS
    fit uses, each edge half a sample outside them;
(e) converting the region to the two invOLS parameters and back gives the
    parameters that drew it, including a window reaching past the start of the
    approach;
(f) dragging the region, whole or by one edge, gives the offset and window
    that cover the samples under the new edges, capped at the turnaround;
(g) the end of a drag saves both invOLS parameters, redraws the curve and
    announces the change once, a drag that changes nothing writes nothing, and
    redrawing a curve writes and announces nothing.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from smfs_catalog import decomposition_window as dw  # noqa: E402
from smfs_catalog import signal_processing  # noqa: E402


class _Line:
    def __init__(self, value=0.0):
        self._value = value
        self.visible = False

    def value(self):
        return self._value

    def setValue(self, value):
        self._value = value

    def setVisible(self, visible):
        self.visible = visible


class _SpinBox:
    def __init__(self, maximum=9999):
        self._maximum = maximum
        self.value = None

    def maximum(self):
        return self._maximum

    def blockSignals(self, _blocked):
        pass

    def setValue(self, value):
        self.value = value


class _Signal:
    def __init__(self):
        self.count = 0

    def emit(self):
        self.count += 1


def test_trim_line_drag_recomputes_landmarks(monkeypatch):
    """Moving only the guide must not leave old contact markers on screen."""
    writes = []
    monkeypatch.setattr(
        dw._db, "update_analysis_param",
        lambda key, value, path: writes.append((key, value, path)),
    )

    probe = type("Probe", (), {})()
    probe._n_appr = 100
    probe._trim_pts = 5
    probe._trim_spinbox = _SpinBox(maximum=100)
    probe._trim_left = _Line()
    probe._trim_right = _Line()
    probe._current_curve = object()
    probe._db_path = "catalog.db"
    probe._save_user_profile = lambda: None
    probe.analysis_params_changed = _Signal()
    redrawn = []
    probe.update_curve = redrawn.append

    dw.DecompositionWindow._on_trim_line_moved(probe, _Line(88), left=True)

    assert probe._trim_pts == 12
    assert writes == [("turnaround_trim_pts", 12.0, "catalog.db")]
    assert redrawn == [probe._current_curve]
    assert probe.analysis_params_changed.count == 1


def test_threshold_guides_remain_editable_without_landmarks():
    """Threshold inputs are visible independently of detection success."""
    probe = type("Probe", (), {})()
    probe._thresh_appr_val = 0.25
    probe._thresh_retr_val = 0.75
    probe._thresh_appr = _Line()
    probe._thresh_retr = _Line()

    dw.DecompositionWindow._refresh_threshold_guides(probe)

    assert probe._thresh_appr.value() == dw._to_shown(0.25)
    assert probe._thresh_retr.value() == dw._to_shown(0.75)
    assert probe._thresh_appr.visible
    assert probe._thresh_retr.visible


def test_fit_and_baseline_regions_have_no_fixed_cap(tmp_path):
    """The invOLS region and baseline width take any size their methods can use.

    Each floor is the method's own: an offset of 0, a two-point line, a width
    above 0 nm.  The top is the largest value the box can hold, so a long dwell
    at full sample rate fits.
    """
    from PyQt6.QtWidgets import QApplication
    _app = QApplication.instance() or QApplication([])  # named, so it outlives the window
    db_path = str(tmp_path / "catalog.sqlite")
    dw._db.initialise(db_path)
    win = dw.DecompositionWindow(db_path)
    try:
        cases = [
            (win._invols_offset_spinbox, "invols_offset_pts", 0, 60_000),
            (win._invols_window_spinbox, "invols_window_pts", 2, 60_000),
            (win._anchor_spinbox, "baseline_anchor_nm", 1, 5_000),
        ]
        for box, key, floor, above_old_cap in cases:
            assert box.minimum() == floor, key
            assert box.maximum() == dw._quant.SPIN_INT_MAX, key
            box.setValue(above_old_cap)
            assert box.value() == above_old_cap, key
            assert dw._db.load_analysis_params(db_path)[key] == above_old_cap, key
    finally:
        win.close()


@pytest.mark.parametrize("n_appr, offset, window", [(1000, 50, 200), (300, 0, 2)])
def test_invols_region_covers_the_fitted_samples(n_appr, offset, window):
    """The region's edges sit half a sample outside the samples the fit uses."""
    piezo = np.linspace(0.0, 100.0, n_appr)
    low = 0.5 * piezo + 3.0
    fit = signal_processing.fit_approach_invols(low, piezo, offset, window)

    region = dw._region_from_invols(n_appr, offset, window)

    assert region == (fit.fit_lo_idx - 0.5, fit.fit_hi_idx - 0.5)


@pytest.mark.parametrize("n_appr, offset, window", [
    (1000, 50, 200),
    (1000, 0, 2),
    (100, 50, 200),   # window reaches past the start of the approach: kept
])
def test_invols_region_converts_both_ways(n_appr, offset, window):
    """Parameters to region and back gives the parameters that drew it."""
    left, right = dw._region_from_invols(n_appr, offset, window)

    assert dw._invols_from_region(left, right, n_appr, offset, window) == (offset, window)


_DRAG_SHIFT = [12.3, -7.6, 80.0]


@pytest.mark.parametrize("left, right, offset, window", [
    (749.5 + _DRAG_SHIFT[0], 949.5 + _DRAG_SHIFT[0], 38, 200),    # whole region +12.3
    (749.5 + _DRAG_SHIFT[1], 949.5 + _DRAG_SHIFT[1], 58, 200),    # whole region -7.6
    (749.5 + _DRAG_SHIFT[2], 949.5 + _DRAG_SHIFT[2], 0, 200),     # past the turnaround
    (729.3, 949.5, 50, 220),                                      # left edge moved
    (749.5, 939.1, 60, 190),                                      # right edge moved
    (749.5, 1100.0, 0, 250),                                      # right edge past the turnaround
    (940.2, 941.0, 58, 2),                                        # edges pulled together
])
def test_invols_region_drag_gives_expected_parameters(left, right, offset, window):
    """A drag of the region maps to the offset and window under its new edges."""
    result = dw._invols_from_region(left, right, 1000, 50, 200)

    assert result == (offset, window)
    assert all(type(v) is int for v in result)


class _Region:
    def __init__(self, rgn):
        self._rgn = rgn

    def getRegion(self):
        return self._rgn

    def setRegion(self, rgn):
        self._rgn = rgn

    def blockSignals(self, _blocked):
        return False


def _region_probe(region, n_appr=1000):
    probe = type("Probe", (), {})()
    probe._n_appr = n_appr
    probe._invols_offset_pts = 50
    probe._invols_window_pts = 200
    probe._invols_region = _Region(region)
    probe._invols_offset_spinbox = _SpinBox()
    probe._invols_window_spinbox = _SpinBox()
    probe._current_curve = object()
    probe._db_path = "catalog.db"
    probe._profile_saves = 0

    def save_profile():
        probe._profile_saves += 1

    probe._save_user_profile = save_profile
    probe.analysis_params_changed = _Signal()
    probe.redrawn = []
    probe.update_curve = probe.redrawn.append
    return probe


def _record_writes(monkeypatch):
    writes = []
    monkeypatch.setattr(
        dw._db, "update_analysis_param",
        lambda key, value, path: writes.append((key, value, path)),
    )
    return writes


def test_invols_region_drag_saves_redraws_and_announces_once(monkeypatch):
    """Dropping the region writes both parameters and redraws, announcing once."""
    writes = _record_writes(monkeypatch)
    probe = _region_probe((749.5 + 12.3, 949.5 + 12.3))

    dw.DecompositionWindow._on_invols_region_moved(probe)

    assert sorted(writes) == [
        ("invols_offset_pts", 38.0, "catalog.db"),
        ("invols_window_pts", 200.0, "catalog.db"),
    ]
    assert probe._invols_offset_spinbox.value == 38
    assert probe._invols_window_spinbox.value == 200
    assert probe._invols_offset_pts == 38
    assert probe._invols_window_pts == 200
    assert probe.redrawn == [probe._current_curve]
    assert probe._profile_saves == 1
    assert probe.analysis_params_changed.count == 1


def test_invols_region_drag_that_changes_nothing_writes_nothing(monkeypatch):
    """A nudge that leaves the same samples puts the region back and saves nothing."""
    writes = _record_writes(monkeypatch)
    probe = _region_probe((749.5 + 0.3, 949.5 + 0.3))

    dw.DecompositionWindow._on_invols_region_moved(probe)

    assert writes == []
    assert probe.redrawn == []
    assert probe.analysis_params_changed.count == 0
    assert probe._profile_saves == 0
    assert probe._invols_offset_pts == 50
    assert probe._invols_window_pts == 200
    assert probe._invols_region.getRegion() == (749.5, 949.5)


def test_invols_region_drag_without_approach_does_nothing(monkeypatch):
    """With no approach loaded a region move writes and calls nothing."""
    writes = _record_writes(monkeypatch)
    probe = _region_probe((749.5 + 12.3, 949.5 + 12.3), n_appr=0)

    dw.DecompositionWindow._on_invols_region_moved(probe)

    assert writes == []
    assert probe.redrawn == []
    assert probe.analysis_params_changed.count == 0
    assert probe._profile_saves == 0
    assert probe._invols_offset_pts == 50
    assert probe._invols_window_pts == 200


def test_invols_region_in_the_window_follows_and_sets_the_parameters(tmp_path, monkeypatch):
    """In a real window the region shows the fit, follows the boxes and sets them."""
    from PyQt6.QtWidgets import QApplication
    _app = QApplication.instance() or QApplication([])  # named, so it outlives the window
    from curve_factory import make_curve

    db_path = str(tmp_path / "catalog.sqlite")
    dw._db.initialise(db_path)
    win = dw.DecompositionWindow(db_path)
    try:
        curve = make_curve("one_rupture")
        win.update_curve(curve)
        emitted = []
        win.analysis_params_changed.connect(lambda: emitted.append(1))
        n = win._n_appr

        # The region covers the fitted samples, ending where the drawn fit line does.
        region = win._invols_region
        fit_x = win._invols_fit_line.getData()[0]
        assert region.isVisible()
        assert region.getRegion() == dw._region_from_invols(n, 50, 200)
        assert region.getRegion() == (fit_x[0] - 0.5, fit_x[-1] + 0.5)

        # Typing in the offset box moves the region.
        win._invols_offset_spinbox.setValue(80)
        assert region.getRegion() == (n - 280.5, n - 80.5)
        emitted.clear()

        # Dropping the whole region 10 samples earlier.
        region.setRegion((n - 290.5, n - 90.5))
        assert win._invols_offset_spinbox.value() == 90
        assert win._invols_window_spinbox.value() == 200
        params = dw._db.load_analysis_params(db_path)
        assert params["invols_offset_pts"] == 90
        assert params["invols_window_pts"] == 200
        assert region.getRegion() == (n - 290.5, n - 90.5)
        assert len(emitted) == 1

        # Dragging only the left edge widens the window.
        region.setRegion((n - 300.3, n - 90.5))
        assert win._invols_offset_spinbox.value() == 90
        assert win._invols_window_spinbox.value() == 210
        params = dw._db.load_analysis_params(db_path)
        assert params["invols_offset_pts"] == 90
        assert params["invols_window_pts"] == 210
        assert len(emitted) == 2

        # Redrawing the curve writes nothing and announces nothing.
        writes = _record_writes(monkeypatch)
        emitted.clear()
        win.update_curve(curve)
        assert writes == []
        assert emitted == []
    finally:
        win.close()


def test_baseline_region_runs_from_the_anchor_line_to_the_retract_end(tmp_path):
    """The baseline band spans the anchor region, follows the anchor line
    while it is dragged, and goes when the curve does."""
    from PyQt6.QtWidgets import QApplication
    _app = QApplication.instance() or QApplication([])  # named, so it outlives the window
    from curve_factory import make_curve

    db_path = str(tmp_path / "catalog.sqlite")
    dw._db.initialise(db_path)
    win = dw.DecompositionWindow(db_path)
    try:
        curve = make_curve("one_rupture")
        win.update_curve(curve)
        end = win._n_appr + len(curve.piezo_retr) - 1
        band = win._baseline_region
        assert band.isVisible()
        assert band.getRegion() == (win._anchor_line.value(), end)

        # Mid-drag the line moves; the band's inner edge follows it.
        win._anchor_line.setValue(end - 300)
        assert band.getRegion() == (end - 300, end)

        win._on_nav_curve_cleared()
        assert not band.isVisible()
    finally:
        win.close()


def test_trim_region_covers_the_samples_the_searches_skip(tmp_path):
    """The trim band covers approach samples n - trim .. n - 1 and retract
    samples 0 .. trim - 1 (plotted at n .. n + trim - 1), follows the Trim box,
    and goes when the curve does."""
    from PyQt6.QtWidgets import QApplication
    _app = QApplication.instance() or QApplication([])  # named, so it outlives the window
    from curve_factory import make_curve

    db_path = str(tmp_path / "catalog.sqlite")
    dw._db.initialise(db_path)
    win = dw.DecompositionWindow(db_path)
    try:
        curve = make_curve("one_rupture")
        win.update_curve(curve)
        n = win._n_appr
        band = win._trim_region

        def covered():
            left, right = band.getRegion()
            return [i for i in range(n - 1000, n + 1000) if left < i < right]

        assert band.isVisible()
        trim = win._trim_spinbox.value()
        assert covered() == list(range(n - trim, n + trim))

        win._trim_spinbox.setValue(37)
        assert covered() == list(range(n - 37, n + 37))

        win._on_nav_curve_cleared()
        assert not band.isVisible()
    finally:
        win.close()


def test_only_the_curve_views_invols_boxes_say_the_band_can_be_dragged(tmp_path):
    """The curve view's two invOLS boxes tell Joseph the pink band can be
    dragged; the InvOLS window's two boxes, which have no band, must not say
    so, or they would promise a control that is not there."""
    from PyQt6.QtWidgets import QApplication
    _app = QApplication.instance() or QApplication([])  # named, so it outlives the window
    import invols_gui_synth as g
    from smfs_catalog.invols_window import InvolsWindow

    cat = g.build(tmp_path)
    win = dw.DecompositionWindow(cat.db)
    other = InvolsWindow(cat.paths, cat.db)
    try:
        for box in (win._invols_offset_spinbox, win._invols_window_spinbox):
            assert "drag the shaded band" in box.toolTip()
        controls = g.controls_of(other)
        for box in (controls.offset_spinbox, controls.window_spinbox):
            assert "drag" not in box.toolTip().lower()
            assert "band" not in box.toolTip().lower()
            assert box.toolTip()
    finally:
        other.close()
        win.close()


def test_an_ensemble_invols_leaves_the_bands_drawn_and_names_the_ensemble(tmp_path, monkeypatch):
    """With an ensemble InvOLS applied to the shown curve the pink and grey
    bands must still be drawn where the settings put them and the label must
    name the ensemble and its size; otherwise the curve view would hide the fit
    region, or say the wrong InvOLS is in use, on exactly the curves whose
    value Joseph set by hand."""
    from PyQt6.QtWidgets import QApplication
    _app = QApplication.instance() or QApplication([])  # named, so it outlives the window
    import invols_gui_synth as g
    import invols_synth as synth
    from curve_factory import make_curve
    from smfs_catalog import invols_store as store

    g.pin_code_version(monkeypatch)
    cat = g.build(tmp_path)
    request = store.EnsembleRequest(
        tuple(cat.ids[:3]), tuple(cat.ids[:3]), "all", None,
        store.fit_settings_now(cat.db), "arithmetic")
    store.apply_ensemble(request, cat.db)

    win = dw.DecompositionWindow(cat.db)
    try:
        curve = make_curve("one_rupture")
        curve.path = synth.path_of(1)
        curve.inv_ols_nm_v = g.INSTRUMENT
        win.update_curve(curve)
        n = win._n_appr
        end = n + len(curve.piezo_retr) - 1
        trim = win._trim_spinbox.value()

        pink = win._invols_region
        assert pink.isVisible()
        assert pink.getRegion() == dw._region_from_invols(
            n, win._invols_offset_pts, win._invols_window_pts)
        base = win._baseline_region
        assert base.isVisible()
        assert base.getRegion() == (win._anchor_line.value(), end)
        turn = win._trim_region
        assert turn.isVisible()
        assert turn.getRegion() == (n - trim - 0.5, n + trim - 0.5)

        label = win._invols_label.text()
        assert label.startswith("InvOLS in use ")
        assert "(ensemble of 3 traces)" in label
    finally:
        win.close()
