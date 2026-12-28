"""The raw-curve viewer draws the curve the analysis is on, shows stored
landmarks and errors for that curve only, and never shows a curve that has
left the queue.

What is checked:
(a) a curve is drawn at once, before its analysis finishes, and a result that
    arrives for a curve no longer on screen does not redraw it;
(b) an analysis failure, or an unreadable stored result, for the curve on
    screen is shown; a failure for another curve is not;
(c) a non-event's stored contact and snap-off positions are drawn from the
    catalog without running the analysis again; landmarks, which are piezo
    positions, are not drawn on a time axis;
(d) a stage position of (0, 0) is shown, and a missing one shows "—";
(e) a curve the analysis cannot split into approach and retract, such as a
    stretch-hold curve, is still drawn, as one trace; the time axis
    separates the held points; an axis whose channel the file did not save
    says so instead of drawing an empty plot;
(f) opening a curve from the dashboard pauses the analysis before stepping
    to it;
(g) when the queue is emptied the curve on screen is cleared, also when the
    viewer was closed at the time, and refilling the queue does not bring it
    back; adding files while the curve is still queued leaves it on screen.
"""
from __future__ import annotations

import numpy as np
from types import SimpleNamespace
from PyQt6.QtWidgets import QApplication

from smfs_catalog.curve_loader import ForceCurve
from smfs_catalog import display_roi
from smfs_catalog import curve_analysis
from smfs_catalog import dashboard_window
import fakeworker

from smfs_catalog import rawcurve_window as raw


def _curve(*, xpos=0.0, ypos=0.0):
    return ForceCurve(
        path="curve.ibw",
        piezo_appr=np.array([0.0, 1.0]),
        defl_appr=np.array([0.0, 0.1]),
        piezo_retr=np.array([1.0, 0.0]),
        defl_retr=np.array([0.1, 0.0]),
        spring_constant=10.0,
        xpos=xpos,
        ypos=ypos,
    )


def _window(monkeypatch, *, curve_type="continuous_stretch"):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(
        display_roi,
        "ROIWindow",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("disabled")),
    )
    # The viewer draws a file by the modality the scanner recorded for it.
    # These tests carry no catalog, so the lookup is answered directly.
    monkeypatch.setattr(raw._db, "get_curve_type",
                        lambda *_a, **_k: curve_type)
    win = raw.RawCurveWindow(fakeworker.FakeWorker())
    win._test_app = app
    return win


def test_worker_mode_draws_raw_curve_without_running_analysis(monkeypatch):
    win = _window(monkeypatch)
    monkeypatch.setattr(raw, "load_force_curve", lambda _path: _curve())
    monkeypatch.setattr(win, "_draw_persisted_overlays", lambda _fid: False)
    win._paths = ["curve.ibw"]
    win._current_file_id = 7

    try:
        win._do_draw(0)
        assert win._curve_appr.xData.tolist() == [0.0, 1.0]
        assert win._status_label.text() == "analysis in progress…"
    finally:
        win.close()


def test_late_worker_completion_cannot_redraw_an_old_curve(monkeypatch):
    win = _window(monkeypatch)
    calls = []
    monkeypatch.setattr(
        win,
        "_draw_persisted_overlays",
        lambda file_id, **_kwargs: calls.append(file_id) or True,
    )
    win._current_file_id = 8

    try:
        win._on_worker_file_done(7, "event", False)
        win._on_worker_file_done(8, "non_event", False)
        assert calls == [8]
    finally:
        win.close()


def test_zero_stage_origin_is_displayed_but_missing_coordinates_are_not(monkeypatch):
    win = _window(monkeypatch)
    try:
        win._draw(_curve(xpos=0.0, ypos=0.0))
        assert win._meta_vals["xy"].text() == "(0.00, 0.00) µm"

        win._draw(_curve(xpos=None, ypos=None))
        assert win._meta_vals["xy"].text() == "—"
    finally:
        win.close()


def test_current_worker_failure_is_visible(monkeypatch):
    win = _window(monkeypatch)
    win._current_file_id = 5
    try:
        win._on_worker_file_error(4, "old failure")
        assert "old failure" not in win._status_label.text()
        win._on_worker_file_error(5, "contact fit failed")
        assert "contact fit failed" in win._status_label.text()
    finally:
        win.close()


def test_overlay_read_failure_is_visible(monkeypatch):
    win = _window(monkeypatch)
    win._current_file_id = 5
    monkeypatch.setattr(
        win,
        "_draw_persisted_overlays",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("bad map")),
    )
    try:
        win._on_worker_file_done(5, "event", False)
        assert "ValueError" in win._status_label.text()
        assert "bad map" in win._status_label.text()
    finally:
        win.close()


def test_persisted_non_event_overlays_are_read_without_curve_analysis(monkeypatch):
    win = _window(monkeypatch)
    params = object()
    projected = SimpleNamespace(all_params="all", params_cd="contact")
    monkeypatch.setattr(raw, "cache_version", lambda: "clean-build")
    monkeypatch.setattr(raw._db, "load_analysis_params", lambda _path: params)
    monkeypatch.setattr(curve_analysis, "pipeline_params_from", lambda _p: projected)
    monkeypatch.setattr(raw._db, "get_analysis_result", lambda *_args: 0.0)
    monkeypatch.setattr(raw._db, "ensemble_divisors", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(
        raw._db,
        "get_analysis_results_multi",
        lambda *_args: {
            "contact_piezo_nm": 12.5,
            "snapoff_piezo_nm": 8.0,
        },
    )

    try:
        assert win._draw_persisted_overlays(7, event="non_event")
        assert win._contact_appr_line.value() == 12.5
        assert win._contact_retr_line.value() == 8.0
    finally:
        win.close()


def test_inspection_navigation_pauses_before_stepping(monkeypatch):
    calls = []
    worker = SimpleNamespace(
        set_paused=lambda paused: calls.append(("paused", paused)),
        step_to=lambda file_id: calls.append(("step", file_id)),
    )
    host = SimpleNamespace(
        _db_path="catalog.db",
        _worker=worker,
        _queue_id_to_row={7: 0},
        _on_open_viewer=lambda: calls.append(("open", None)),
    )
    monkeypatch.setattr(dashboard_window._db, "get_file_id", lambda *_args: 7)

    dashboard_window.DashboardWindow._open_raw_viewer(host, "curve.ibw")

    assert calls == [("open", None), ("paused", True), ("step", 7)]


def _trace(**kw):
    from smfs_catalog.curve_loader import RawTrace
    return RawTrace(
        path="held.ibw",
        curve_type=kw.pop("curve_type", "stretch_hold"),
        defl_nm=np.array([0.0, 1.0, 1.0, 0.0]),
        piezo_nm=kw.pop("piezo_nm", np.array([0.0, 5.0, 5.0, 5.0])),
        time_s=kw.pop("time_s", np.array([0.0, 0.1, 0.2, 0.3])),
        spring_constant=10.0,
        **kw,
    )


def test_a_curve_the_ramp_pipeline_refuses_is_still_drawn(monkeypatch, catalog):
    """Not analysable and not viewable are different verdicts. A held
    curve has no approach/retract to split, which is a reason to draw it as one
    series — never a reason to show the user an empty plot."""
    from smfs_catalog.curve_loader import UnusableCurveError, UNUSABLE_NOT_FE
    win = _window(monkeypatch)
    monkeypatch.setattr(win, "_db_path", catalog)
    monkeypatch.setattr(
        raw, "load_force_curve",
        lambda _p: (_ for _ in ()).throw(
            UnusableCurveError("held", UNUSABLE_NOT_FE)),
    )
    monkeypatch.setattr(raw, "load_raw_trace", lambda _p: _trace())
    win._paths = ["held.ibw"]
    try:
        win._do_draw(0)
        assert win._curve_raw.xData.tolist() == [0.0, 5.0, 5.0, 5.0]
        assert win._curve_appr.xData is None or len(win._curve_appr.xData) == 0
        assert "stretch hold" in win._status_label.text()
    finally:
        win.close()


def test_a_held_segment_is_reachable_on_the_time_axis(monkeypatch):
    """The hold is flat in piezo — every sample of it lands on one x value.
    Time is the only axis that separates them, so it has to be offered."""
    win = _window(monkeypatch)
    try:
        win._axis_box.setCurrentIndex(
            [k for _l, k, _x, _y in raw._AXES].index("defl_time"))
        win._draw(_trace())
        assert win._curve_raw.xData.tolist() == [0.0, 0.1, 0.2, 0.3]
        assert win._plot.getAxis("bottom").labelText == "Time"
    finally:
        win.close()


def test_landmarks_are_not_drawn_on_an_axis_they_were_never_measured_against(
        monkeypatch):
    """Contact, snap-off and rupture are piezo positions. Drawing them against
    time would put each one at a moment nothing was recorded at."""
    win = _window(monkeypatch)
    called = []
    try:
        win._drawn = _curve()
        win._current_file_id = 7
        win._axis_box.setCurrentIndex(
            [k for _l, k, _x, _y in raw._AXES].index("piezo_time"))
        monkeypatch.setattr(win, "_draw_contact_markers",
                            lambda *a, **k: called.append(a))
        assert win._draw_persisted_overlays(7) is True
        assert not called
    finally:
        win.close()


def test_a_wave_with_no_channel_for_an_axis_says_so(monkeypatch):
    """A file that saved no position channel can still be viewed against time.
    Offering the axis and drawing nothing would read as an empty curve."""
    win = _window(monkeypatch)
    try:
        win._axis_box.setCurrentIndex(0)   # Defl vs Piezo
        win._draw(_trace(piezo_nm=None))
        assert win._curve_raw.xData is None or len(win._curve_raw.xData) == 0
        assert "no piezo channel" in win._status_label.text()
    finally:
        win.close()


def _plotted(item):
    """Points currently on a trace item.  setData([], []) leaves xData None."""
    return [] if item.xData is None else list(item.xData)


def _drawn_window(monkeypatch, *, file_id=7):
    """A worker-mode viewer with one curve on screen, as after a playhead step."""
    win = _window(monkeypatch)
    monkeypatch.setattr(raw, "load_force_curve", lambda _path: _curve())
    monkeypatch.setattr(win, "_draw_persisted_overlays", lambda *_a, **_k: True)
    win._paths = ["curve.ibw"]
    win._current_file_id = file_id
    win._do_draw(0)
    win._last_displayed_index = 0
    return win


def test_emptying_the_queue_clears_the_displayed_curve(monkeypatch):
    # The worker leaves its playhead on a removed file and emits no
    # playhead_changed, so the discarded curve must be cleared here.
    win = _drawn_window(monkeypatch)
    try:
        assert _plotted(win._curve_appr) == [0.0, 1.0]

        monkeypatch.setattr(win._worker, "queue_ids", lambda: [])
        win._worker.queue_changed.emit()

        assert _plotted(win._curve_appr) == []
        assert _plotted(win._curve_retr) == []
        assert win._meta_vals["filename"].text() == "—"
        assert win._drawn is None
        assert win._current_file_id is None
        assert "queue empty" in win._status_label.text()
    finally:
        win.close()


def test_repopulating_the_queue_does_not_restore_the_old_curve(monkeypatch):
    win = _drawn_window(monkeypatch)
    try:
        monkeypatch.setattr(win._worker, "queue_ids", lambda: [])
        win._worker.queue_changed.emit()

        # A fresh selection: different files, and none of them is the one that
        # was on screen.  Nothing may be drawn until the worker names a curve.
        monkeypatch.setattr(win._worker, "queue_ids", lambda: [11, 12, 13])
        win._worker.queue_changed.emit()

        assert _plotted(win._curve_appr) == []
        assert win._current_file_id is None
        assert "3 files in queue" in win._status_label.text()
    finally:
        win.close()


def test_an_unrelated_queue_change_leaves_the_displayed_curve_alone(monkeypatch):
    win = _drawn_window(monkeypatch)
    try:
        # Enqueueing more files while the shown curve is still queued must not
        # blank the view — the curve on screen is still part of the run.
        monkeypatch.setattr(win._worker, "queue_ids", lambda: [7, 8, 9])
        win._worker.queue_changed.emit()

        assert _plotted(win._curve_appr) == [0.0, 1.0]
        assert win._current_file_id == 7
        assert win._meta_vals["filename"].text() == "curve.ibw"
    finally:
        win.close()


def test_a_queue_emptied_while_hidden_is_caught_up_on_reopen(monkeypatch):
    win = _drawn_window(monkeypatch)
    try:
        win._detach_live_work()          # what close() does: signals stop arriving
        monkeypatch.setattr(win._worker, "queue_ids", lambda: [])
        win._worker.queue_changed.emit() # arrives at no one

        assert _plotted(win._curve_appr) == [0.0, 1.0]

        win._attach_live_work()
        assert _plotted(win._curve_appr) == []
        assert win._current_file_id is None
    finally:
        win.close()
